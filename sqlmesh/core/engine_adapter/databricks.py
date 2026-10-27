from __future__ import annotations

import logging
import typing as t
from functools import partial

from sqlglot import exp

from sqlmesh.core.dialect import to_schema
from sqlmesh.core.engine_adapter.mixins import GrantsFromInfoSchemaMixin
from sqlmesh.core.engine_adapter.shared import (
    CatalogSupport,
    DataObject,
    DataObjectType,
    InsertOverwriteStrategy,
    SourceQuery,
)
from sqlmesh.core.engine_adapter.spark import SparkEngineAdapter
from sqlmesh.core.node import IntervalUnit
from sqlmesh.core.schema_diff import NestedSupport
from sqlmesh.engines.spark.db_api.spark_session import connection, SparkSessionConnection
from sqlmesh.utils import get_source_columns_to_types
from sqlmesh.utils.errors import SQLMeshError, MissingDefaultCatalogError

if t.TYPE_CHECKING:
    import pandas as pd

    from sqlmesh.core._typing import SchemaName, TableName, SessionProperties
    from sqlmesh.core.engine_adapter._typing import DF, PySparkSession, Query, QueryOrDF

logger = logging.getLogger(__name__)

KEY_FOR_REFRESH_POLICY = "REFRESH_POLICY"


def _query_tags(
    query_tags: t.Optional[t.Union[exp.Expr, str, int, float, bool]],
) -> t.Optional[t.Dict[str, t.Optional[str]]]:
    if not query_tags:
        return None

    if not isinstance(query_tags, exp.Map):
        raise SQLMeshError("Invalid value for `session_properties.query_tags`. Must be a map.")

    keys = query_tags.args.get("keys")
    values = query_tags.args.get("values")
    if not isinstance(keys, exp.Array) or not isinstance(values, exp.Array):
        raise SQLMeshError(
            "Invalid value for `session_properties.query_tags`. Must be a map with array "
            "keys and array values."
        )

    tags: t.Dict[str, t.Optional[str]] = {}
    for key, value in zip(keys.expressions, values.expressions):
        if not isinstance(key, exp.Literal) or not key.is_string:
            raise SQLMeshError(
                "Invalid key in `session_properties.query_tags`. Keys must be string literals."
            )

        if isinstance(value, exp.Null):
            tags[key.this] = None
        elif isinstance(value, exp.Literal) and value.is_string:
            tags[key.this] = value.this
        else:
            raise SQLMeshError(
                "Invalid value in `session_properties.query_tags`. Values must be string "
                "literals or NULL."
            )

    return tags


class DatabricksEngineAdapter(SparkEngineAdapter, GrantsFromInfoSchemaMixin):
    DIALECT = "databricks"
    INSERT_OVERWRITE_STRATEGY = InsertOverwriteStrategy.REPLACE_WHERE
    SUPPORTS_CLONING = True
    SUPPORTS_MATERIALIZED_VIEWS = True
    SUPPORTS_MATERIALIZED_VIEW_SCHEMA = True
    SUPPORTS_GRANTS = True
    USE_CATALOG_IN_GRANTS = True
    # Spark has this set to false for compatibility when mixing with Trino but that isn't a concern with Databricks
    QUOTE_IDENTIFIERS_IN_VIEWS = True
    SCHEMA_DIFFER_KWARGS = {
        "support_positional_add": True,
        "nested_support": NestedSupport.ALL,
        "array_element_selector": "element",
        "parameterized_type_defaults": {
            exp.DataType.build("DECIMAL", dialect=DIALECT).this: [(10, 0), (0,)],
        },
    }

    def __init__(self, *args: t.Any, **kwargs: t.Any) -> None:
        super().__init__(*args, **kwargs)
        self._set_spark_engine_adapter_if_needed()

    @classmethod
    def can_access_spark_session(cls, disable_spark_session: bool) -> bool:
        from sqlmesh import RuntimeEnv

        if disable_spark_session:
            return False

        return RuntimeEnv.get().is_databricks

    @classmethod
    def can_access_databricks_connect(cls, disable_databricks_connect: bool) -> bool:
        if disable_databricks_connect:
            return False

        try:
            from databricks.connect import DatabricksSession  # noqa

            return True
        except ImportError:
            return False

    @property
    def _use_spark_session(self) -> bool:
        if self.can_access_spark_session(bool(self._extra_config.get("disable_spark_session"))):
            return True

        if self.can_access_databricks_connect(
            bool(self._extra_config.get("disable_databricks_connect"))
        ):
            if self._extra_config.get("databricks_connect_use_serverless"):
                return True

            if {
                "databricks_connect_cluster_id",
                "databricks_connect_server_hostname",
                "databricks_connect_access_token",
            }.issubset(self._extra_config):
                return True

        return False

    @property
    def is_spark_session_connection(self) -> bool:
        return isinstance(self.connection, SparkSessionConnection)

    @property
    def _is_databricks_sql_connector_connection(self) -> bool:
        return not self.is_spark_session_connection and not self._connection_pool.get_attribute(
            "use_spark_engine_adapter"
        )

    def _set_spark_engine_adapter_if_needed(self) -> None:
        self._spark_engine_adapter = None

        if not self._use_spark_session or self.is_spark_session_connection:
            return

        from databricks.connect import DatabricksSession

        connect_kwargs = dict(
            host=self._extra_config["databricks_connect_server_hostname"],
            token=self._extra_config.get("databricks_connect_access_token"),
        )
        if "databricks_connect_use_serverless" in self._extra_config:
            connect_kwargs["serverless"] = True
        else:
            connect_kwargs["cluster_id"] = self._extra_config["databricks_connect_cluster_id"]

        catalog = self._extra_config.get("catalog")
        spark = (
            DatabricksSession.builder.remote(**connect_kwargs).userAgent("sqlmesh").getOrCreate()
        )
        self._spark_engine_adapter = SparkEngineAdapter(
            partial(connection, spark=spark, catalog=catalog),
            default_catalog=catalog,
            execute_log_level=self._execute_log_level,
            multithreaded=self._multithreaded,
            sql_gen_kwargs=self._sql_gen_kwargs,
            register_comments=self._register_comments,
            pre_ping=self._pre_ping,
            pretty_sql=self._pretty_sql,
        )

    @property
    def cursor(self) -> t.Any:
        if (
            self._connection_pool.get_attribute("use_spark_engine_adapter")
            and not self.is_spark_session_connection
        ):
            return self._spark_engine_adapter.cursor  # type: ignore
        return super().cursor

    @property
    def spark(self) -> PySparkSession:
        if not self._use_spark_session:
            raise SQLMeshError(
                "SparkSession is not available. "
                "Either run from a Databricks Notebook or "
                "install `databricks-connect` and configure it to connect to your Databricks cluster."
            )
        if self.is_spark_session_connection:
            return self.connection.spark
        return self._spark_engine_adapter.spark  # type: ignore

    @property
    def catalog_support(self) -> CatalogSupport:
        return CatalogSupport.FULL_SUPPORT

    @staticmethod
    def _grant_object_kind(table_type: DataObjectType) -> str:
        if table_type == DataObjectType.VIEW:
            return "VIEW"
        if table_type == DataObjectType.MATERIALIZED_VIEW:
            return "MATERIALIZED VIEW"
        return "TABLE"

    def _get_grant_expression(self, table: exp.Table) -> exp.Expr:
        # We only care about explicitly granted privileges and not inherited ones
        # if this is removed you would see grants inherited from the catalog get returned
        expression = super()._get_grant_expression(table)
        expression.args["where"].set(
            "this",
            exp.and_(
                expression.args["where"].this,
                exp.column("inherited_from").eq(exp.Literal.string("NONE")),
                wrap=False,
            ),
        )
        return expression

    def _begin_session(self, properties: SessionProperties) -> t.Any:
        """Begin a new session."""
        # Align the different possible connectors to a single catalog
        self.set_current_catalog(self.default_catalog)  # type: ignore
        self._connection_pool.set_attribute("query_tags", _query_tags(properties.get("query_tags")))

    def _end_session(self) -> None:
        self._connection_pool.set_attribute("query_tags", None)
        self._connection_pool.set_attribute("use_spark_engine_adapter", False)

    def create_view(
        self,
        view_name: TableName,
        query_or_df: QueryOrDF,
        target_columns_to_types: t.Optional[t.Dict[str, exp.DataType]] = None,
        replace: bool = True,
        materialized: bool = False,
        materialized_properties: t.Optional[t.Dict[str, t.Any]] = None,
        table_description: t.Optional[str] = None,
        column_descriptions: t.Optional[t.Dict[str, str]] = None,
        view_properties: t.Optional[t.Dict[str, exp.Expr]] = None,
        source_columns: t.Optional[t.List[str]] = None,
        **create_kwargs: t.Any,
    ) -> None:
        """Create a view with a query or dataframe.

        THIS METHOD IS A SLIGHTLY MODIFIED COPY OF EngineAdapter.create_view().
            - Supports creating MVs with a REFRESH POLICY

        If a dataframe is passed in, it will be converted into a literal values statement.
        This should only be done if the dataframe is very small!

        Args:
            view_name: The view name.
            query_or_df: A query or dataframe.
            target_columns_to_types: Columns to use in the view statement.
            replace: Whether or not to replace an existing view defaults to True.
            materialized: Whether to create a a materialized view. Only used for engines that support this feature.
            materialized_properties: Optional materialized view properties to add to the view.
            table_description: Optional table description from MODEL DDL.
            column_descriptions: Optional column descriptions from model query.
            view_properties: Optional view properties to add to the view.
            create_kwargs: Additional kwargs to pass into the Create expression
        """
        import pandas as pd

        if materialized_properties and not materialized:
            raise SQLMeshError("Materialized properties are only supported for materialized views")

        query_or_df = self._native_df_to_pandas_df(query_or_df)

        if isinstance(query_or_df, pd.DataFrame):
            values: t.List[t.Tuple[t.Any, ...]] = list(
                query_or_df.itertuples(index=False, name=None)
            )
            target_columns_to_types, source_columns = self._columns_to_types(
                query_or_df, target_columns_to_types, source_columns
            )
            if not target_columns_to_types:
                raise SQLMeshError("columns_to_types must be provided for dataframes")
            source_columns_to_types = get_source_columns_to_types(
                target_columns_to_types, source_columns
            )
            query_or_df = self._values_to_sql(
                values,
                source_columns_to_types,
                batch_start=0,
                batch_end=len(values),
            )

        source_queries, target_columns_to_types = self._get_source_queries_and_columns_to_types(
            query_or_df,
            target_columns_to_types,
            batch_size=0,
            target_table=view_name,
            source_columns=source_columns,
        )
        if len(source_queries) != 1:
            raise SQLMeshError("Only one source query is supported for creating views")

        schema: t.Union[exp.Table, exp.Schema] = exp.to_table(view_name)
        if target_columns_to_types:
            schema = self._build_schema_exp(
                exp.to_table(view_name),
                target_columns_to_types,
                column_descriptions,
                is_view=True,
                materialized=materialized,
            )

        properties = create_kwargs.pop("properties", None)
        if not properties:
            properties = exp.Properties(expressions=[])

        # DBx fix for enabling the REFRESH POLICY clause.
        # It is inferred from the model's physical properties if this refresh policy should be used.
        refresh_policy = None
        if view_properties and materialized:
            refresh_policy = self._pop_refresh_policy_from_properties(self.dialect, view_properties)

        if view_properties:
            table_type = self._pop_creatable_type_from_properties(view_properties)
            if table_type:
                properties.append("expressions", table_type)

        if materialized and self.SUPPORTS_MATERIALIZED_VIEWS:
            properties.append("expressions", exp.MaterializedProperty())

            if not self.SUPPORTS_MATERIALIZED_VIEW_SCHEMA and isinstance(schema, exp.Schema):
                schema = schema.this

        if not self.SUPPORTS_VIEW_SCHEMA and isinstance(schema, exp.Schema):
            schema = schema.this

        if materialized_properties:
            partitioned_by = materialized_properties.pop("partitioned_by", None)
            clustered_by = materialized_properties.pop("clustered_by", None)
            if (
                partitioned_by
                and (
                    partitioned_by_prop := self._build_partitioned_by_exp(
                        partitioned_by, **materialized_properties
                    )
                )
                is not None
            ):
                materialized_properties["catalog_name"] = exp.to_table(view_name).catalog
                properties.append("expressions", partitioned_by_prop)
            if (
                clustered_by
                and (
                    clustered_by_prop := self._build_clustered_by_exp(
                        clustered_by, **materialized_properties
                    )
                )
                is not None
            ):
                properties.append("expressions", clustered_by_prop)

        create_view_properties = self._build_view_properties_exp(
            view_properties,
            (
                table_description
                if self.COMMENT_CREATION_VIEW.supports_schema_def and self.comments_enabled
                else None
            ),
            physical_cluster=create_kwargs.pop("physical_cluster", None),
        )
        if create_view_properties:
            for view_property in create_view_properties.expressions:
                # Small hack to make sure SECURE goes at the beginning before materialized as required by Snowflake
                if isinstance(view_property, exp.SecureProperty):
                    properties.set("expressions", view_property, index=0, overwrite=False)
                else:
                    properties.append("expressions", view_property)

        if properties.expressions:
            create_kwargs["properties"] = properties

        if replace:
            self.drop_data_object_on_type_mismatch(
                self.get_data_object(view_name),
                DataObjectType.VIEW if not materialized else DataObjectType.MATERIALIZED_VIEW,
            )

        with source_queries[0] as query:
            # DBx fix for enabling the REFRESH POLICY clause.
            # If this refresh policy is to be used, it needs to be included in the CREATE statement.
            if refresh_policy:
                refresh_policy_clause = f"REFRESH POLICY {refresh_policy} "

                # Composing the create query, initially without the REFRESH POLICY clause
                # and then adding it to the CREATE MATERIALIZED VIEW statement right before the SELECT query.
                # This is necessary because the REFRESH POLICY clause is unknown to SQLGlot.
                # As part of rewriting the query we also need to deal with quoting of identifiers
                # since EngineAdapter.execute() only handles this for SQLGlot expressions.

                create_expr = exp.Create(
                    this=schema,
                    kind="VIEW",
                    replace=replace,
                    expression=query,
                    **create_kwargs,
                )

                # The following is needed to transpile other physical properties (like TBLPROPERTIES) correctly.
                # It's a copy of a fragment in EngineAdapter.execute() that will be bypassed below
                # by passing a SQL string instead of a SQLGlot expression.
                if isinstance(create_expr, exp.Expr):
                    self._check_identifier_length(query)
                    create_sql = self._to_sql(create_expr, quote=self.QUOTE_IDENTIFIERS_IN_VIEWS)
                else:
                    create_sql = t.cast(str, create_sql)

                query_sql = self._to_sql(query, quote=self.QUOTE_IDENTIFIERS_IN_VIEWS)

                idx = create_sql.find("AS " + query_sql)
                if idx == -1:
                    raise SQLMeshError(
                        f"""Unable to inject REFRESH POLICY into CREATE MATERIALIZED VIEW statement.\n
                        Could not find query SQL in generated CREATE statement: {create_sql}"""
                    )

                new_create_sql = create_sql[:idx] + refresh_policy_clause + create_sql[idx:]

                self._execute_create_materialized_view(new_create_sql)
            else:
                create_expr = exp.Create(
                    this=schema,
                    kind="VIEW",
                    replace=replace,
                    expression=query,
                    **create_kwargs,
                )
                if materialized:
                    self._execute_create_materialized_view(
                        create_expr,
                        quote_identifiers=self.QUOTE_IDENTIFIERS_IN_VIEWS,
                    )
                else:
                    self.execute(create_expr, quote_identifiers=self.QUOTE_IDENTIFIERS_IN_VIEWS)

        self._clear_data_object_cache(view_name)

        # Register table comment with commands if the engine doesn't support doing it in CREATE
        if (
            table_description
            and self.COMMENT_CREATION_VIEW.is_comment_command_only
            and self.comments_enabled
        ):
            self._create_table_comment(view_name, table_description, "VIEW")
        # Register column comments with commands if the engine doesn't support doing it in
        # CREATE or we couldn't do it in the CREATE schema definition because we don't have
        # columns_to_types
        if (
            column_descriptions
            and (
                self.COMMENT_CREATION_VIEW.is_comment_command_only
                or (
                    self.COMMENT_CREATION_VIEW.is_in_schema_def_and_commands
                    and not target_columns_to_types
                )
            )
            and self.comments_enabled
        ):
            self._create_column_comments(view_name, column_descriptions, "VIEW", materialized)

    @staticmethod
    def _pop_refresh_policy_from_properties(
        dialect: str,
        properties: t.Dict[str, exp.Expr],
    ) -> t.Optional[str]:
        for key in list(properties.keys()):
            upper_key = key.upper()
            if upper_key == KEY_FOR_REFRESH_POLICY:
                value = properties.pop(key).name
                if value is None:
                    raise ValueError(
                        f"Value {value} for property '{upper_key}' should not be None."
                    )
                return value.upper()
        return None

    def _execute_create_materialized_view(
        self,
        expression: t.Union[str, exp.Create],
        **execute_kwargs: t.Any,
    ) -> None:
        try:
            self.execute(expression, **execute_kwargs)
        finally:
            self._close_active_cursor()

    def _execute(self, sql: str, track_rows_processed: bool = False, **kwargs: t.Any) -> None:
        query_tags = self._connection_pool.get_attribute("query_tags")
        if (
            query_tags
            and "query_tags" not in kwargs
            and self._is_databricks_sql_connector_connection
        ):
            kwargs["query_tags"] = query_tags

        return super()._execute(sql, track_rows_processed, **kwargs)

    def _close_active_cursor(self) -> None:
        if self._is_databricks_sql_connector_connection:
            logger.info("Closing Databricks cursor after creating materialized view")
            self._connection_pool.close_cursor()

    def _df_to_source_queries(
        self,
        df: DF,
        target_columns_to_types: t.Dict[str, exp.DataType],
        batch_size: int,
        target_table: TableName,
        source_columns: t.Optional[t.List[str]] = None,
    ) -> t.List[SourceQuery]:
        if not self._use_spark_session:
            return super(SparkEngineAdapter, self)._df_to_source_queries(
                df, target_columns_to_types, batch_size, target_table, source_columns=source_columns
            )
        pyspark_df = self._ensure_pyspark_df(
            df, target_columns_to_types, source_columns=source_columns
        )

        def query_factory() -> Query:
            temp_table = self._get_temp_table(target_table or "spark", table_only=True)
            pyspark_df.createOrReplaceTempView(temp_table.sql(dialect=self.dialect))
            self._connection_pool.set_attribute("use_spark_engine_adapter", True)
            return exp.select(*self._select_columns(target_columns_to_types)).from_(temp_table)

        return [SourceQuery(query_factory=query_factory)]

    def _fetch_native_df(
        self, query: t.Union[exp.Expr, str], quote_identifiers: bool = False
    ) -> DF:
        """Fetches a DataFrame that can be either Pandas or PySpark from the cursor"""
        if self.is_spark_session_connection:
            return super()._fetch_native_df(query, quote_identifiers=quote_identifiers)
        if self._spark_engine_adapter:
            return self._spark_engine_adapter._fetch_native_df(  # type: ignore
                query, quote_identifiers=quote_identifiers
            )
        self.execute(query)
        return self.cursor.fetchall_arrow().to_pandas()

    def fetchdf(
        self, query: t.Union[exp.Expr, str], quote_identifiers: bool = False
    ) -> pd.DataFrame:
        """
        Returns a Pandas DataFrame from a query or expression.
        """
        import pandas as pd

        df = self._fetch_native_df(query, quote_identifiers=quote_identifiers)
        if not isinstance(df, pd.DataFrame):
            return df.toPandas()
        return df

    def get_current_catalog(self) -> t.Optional[str]:
        pyspark_catalog = None
        sql_connector_catalog = None
        if self._spark_engine_adapter:
            from py4j.protocol import Py4JError
            from pyspark.errors.exceptions.connect import SparkConnectGrpcException

            try:
                # Note: Spark 3.4+ Only API
                pyspark_catalog = self._spark_engine_adapter.get_current_catalog()
            except (Py4JError, SparkConnectGrpcException):
                pass
        elif self.is_spark_session_connection:
            pyspark_catalog = self.connection.spark.catalog.currentCatalog()
        if not self.is_spark_session_connection:
            result = self.fetchone(exp.select(self.CURRENT_CATALOG_EXPRESSION))
            sql_connector_catalog = result[0] if result else None
        if self._spark_engine_adapter and pyspark_catalog != sql_connector_catalog:
            logger.warning(
                f"Current catalog mismatch between Databricks SQL Connector and Databricks-Connect: `{sql_connector_catalog}` != `{pyspark_catalog}`. Set `catalog` connection property to make them the same."
            )
        return pyspark_catalog or sql_connector_catalog

    def set_current_catalog(self, catalog_name: str) -> None:
        def _set_spark_session_current_catalog(spark: PySparkSession) -> None:
            from py4j.protocol import Py4JError
            from pyspark.errors.exceptions.connect import SparkConnectGrpcException

            try:
                # Note: Spark 3.4+ Only API
                spark.catalog.setCurrentCatalog(catalog_name)
            except (Py4JError, SparkConnectGrpcException):
                pass

        # Since Databricks splits commands across the Dataframe API and the SQL Connector
        # (depending if databricks-connect is installed and a Dataframe is used) we need to ensure both
        # are set to the same catalog since they maintain their default catalog separately
        self.execute(exp.Use(this=exp.to_identifier(catalog_name), kind="CATALOG"))
        if self.is_spark_session_connection:
            _set_spark_session_current_catalog(self.connection.spark)

        if self._spark_engine_adapter:
            _set_spark_session_current_catalog(self._spark_engine_adapter.spark)

    def _get_data_objects(
        self, schema_name: SchemaName, object_names: t.Optional[t.Set[str]] = None
    ) -> t.List[DataObject]:
        """
        Returns all the data objects that exist in the given schema and catalog.
        """
        schema = to_schema(schema_name)
        catalog_name = schema.catalog or self.get_current_catalog()
        query = (
            exp.select(
                exp.column("table_name").as_("name"),
                exp.column("table_schema").as_("schema"),
                exp.column("table_catalog").as_("catalog"),
                exp.case(exp.column("table_type"))
                .when(exp.Literal.string("VIEW"), exp.Literal.string("view"))
                .when(
                    exp.Literal.string("MATERIALIZED_VIEW"), exp.Literal.string("materialized_view")
                )
                .else_(exp.Literal.string("table"))
                .as_("type"),
            )
            .from_(
                # always query `system` information_schema
                exp.table_("tables", "information_schema", "system")
            )
            .where(exp.column("table_catalog").eq(catalog_name))
            .where(exp.column("table_schema").eq(schema.db))
        )

        if object_names:
            query = query.where(exp.column("table_name").isin(*object_names))

        df = self.fetchdf(query)
        return [
            DataObject(
                catalog=row.catalog,  # type: ignore
                schema=row.schema,  # type: ignore
                name=row.name,  # type: ignore
                type=DataObjectType.from_str(row.type),  # type: ignore
            )
            for row in df.itertuples()
        ]

    def clone_table(
        self,
        target_table_name: TableName,
        source_table_name: TableName,
        replace: bool = False,
        exists: bool = True,
        clone_kwargs: t.Optional[t.Dict[str, t.Any]] = None,
        **kwargs: t.Any,
    ) -> None:
        clone_kwargs = clone_kwargs or {}
        clone_kwargs["shallow"] = True
        super().clone_table(
            target_table_name,
            source_table_name,
            replace=replace,
            clone_kwargs=clone_kwargs,
            **kwargs,
        )

    def wap_supported(self, table_name: TableName) -> bool:
        return False

    def close(self) -> t.Any:
        """Closes all open connections and releases all allocated resources."""
        super().close()
        if self._spark_engine_adapter:
            self._spark_engine_adapter.close()

    @property
    def default_catalog(self) -> t.Optional[str]:
        try:
            return super().default_catalog
        except MissingDefaultCatalogError as e:
            raise MissingDefaultCatalogError(
                "Could not determine default catalog. Define the connection property `catalog` since it can't be inferred from your connection. See SQLMesh Databricks documentation for details"
            ) from e

    def _build_table_properties_exp(
        self,
        catalog_name: t.Optional[str] = None,
        table_format: t.Optional[str] = None,
        storage_format: t.Optional[str] = None,
        partitioned_by: t.Optional[t.List[exp.Expr]] = None,
        partition_interval_unit: t.Optional[IntervalUnit] = None,
        clustered_by: t.Optional[t.List[exp.Expr]] = None,
        table_properties: t.Optional[t.Dict[str, exp.Expr]] = None,
        target_columns_to_types: t.Optional[t.Dict[str, exp.DataType]] = None,
        table_description: t.Optional[str] = None,
        table_kind: t.Optional[str] = None,
        **kwargs: t.Any,
    ) -> t.Optional[exp.Properties]:
        properties = super()._build_table_properties_exp(
            catalog_name=catalog_name,
            table_format=table_format,
            storage_format=storage_format,
            partitioned_by=partitioned_by,
            partition_interval_unit=partition_interval_unit,
            clustered_by=clustered_by,
            table_properties=table_properties,
            target_columns_to_types=target_columns_to_types,
            table_description=table_description,
            table_kind=table_kind,
        )
        if clustered_by:
            expressions = properties.expressions if properties else []
            expressions.append(self._build_clustered_by_exp(clustered_by))
            properties = exp.Properties(expressions=expressions)
        return properties

    def _build_clustered_by_exp(
        self,
        clustered_by: t.List[exp.Expr],
        **kwargs: t.Any,
    ) -> exp.Cluster:
        # Databricks expects wrapped CLUSTER BY expressions for tables and materialized views.
        return exp.Cluster(expressions=[exp.Tuple(expressions=[c.copy() for c in clustered_by])])

    def _build_column_defs(
        self,
        target_columns_to_types: t.Dict[str, exp.DataType],
        column_descriptions: t.Optional[t.Dict[str, str]] = None,
        is_view: bool = False,
        materialized: bool = False,
    ) -> t.List[exp.ColumnDef]:
        # Databricks requires column types to be specified when adding column comments
        # in CREATE MATERIALIZED VIEW statements. Override is_view to False to force
        # column types to be included when comments are present.
        if is_view and materialized and column_descriptions:
            is_view = False

        return super()._build_column_defs(
            target_columns_to_types, column_descriptions, is_view, materialized
        )

    def _get_effective_table_kind(self, table_kind: str, materialized_view: bool) -> str:
        if table_kind == "VIEW" and materialized_view:
            return "MATERIALIZED VIEW"
        return table_kind

    def _get_alter_table_kind_statement(self, table_kind: str) -> str:
        return f"ALTER {table_kind}"

    def columns(
        self, table_name: TableName, include_pseudo_columns: bool = False
    ) -> t.Dict[str, exp.DataType]:
        table = exp.to_table(table_name)

        column_catalog = table.catalog or self.get_current_catalog()
        query = (
            exp.select("columns.column_name", "columns.full_data_type")
            .from_("system.information_schema.columns")
            .where(
                exp.and_(
                    exp.column("table_name").eq(table.name),
                    exp.column("table_schema").eq(table.db),
                    exp.column("table_catalog").eq(column_catalog),
                )
            )
            .order_by("ordinal_position ASC")
        )

        self.execute(query.sql(dialect=self.dialect))
        result = self.cursor.fetchall()

        return {row[0]: exp.DataType.build(row[1], dialect=self.dialect) for row in result}
