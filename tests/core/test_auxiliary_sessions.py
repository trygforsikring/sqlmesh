from contextlib import contextmanager
from threading import Barrier, get_ident

import pytest
import pyarrow as pa
from sqlglot import exp, parse_one

from sqlmesh.core.audit import StandaloneAudit
from sqlmesh.core.config import Config, DuckDBConnectionConfig, GatewayConfig
from sqlmesh.core.engine_adapter import DatabricksEngineAdapter
from sqlmesh.core.engine_adapter.shared import DataObject, DataObjectType
from sqlmesh.core.model import FullKind, SqlModel, create_external_model
from sqlmesh.core.schema_loader import create_external_models_file
from sqlmesh.core.snapshot import SnapshotChangeCategory, SnapshotEvaluator
from sqlmesh.core.test.definition import SqlModelTest
from sqlmesh.core.test.discovery import ModelTestMetadata
from sqlmesh.core.test.runner import run_tests
from sqlmesh.utils import UniqueKeyDict
from sqlmesh.utils.errors import SQLMeshError
from sqlmesh.utils import yaml


def _model(name, project, query="SELECT 1 AS a"):
    return SqlModel(
        name=f"test_schema.{name}",
        project=project,
        dialect="databricks",
        kind=FullKind(),
        query=parse_one(query),
        session_properties={
            "query_tags": exp.Map(
                keys=exp.Array(expressions=[exp.Literal.string("project")]),
                values=exp.Array(expressions=[exp.Literal.string(project)]),
            )
        },
        audits=[("not_null", {"columns": exp.to_column("a")})],
    )


@pytest.fixture
def tagged_adapter(mocker, make_mocked_engine_adapter):
    adapter = make_mocked_engine_adapter(
        DatabricksEngineAdapter, default_catalog="test_catalog", multithreaded=True
    )
    mocker.patch.object(adapter, "set_current_catalog")
    mocker.patch.object(adapter, "with_settings", return_value=adapter)
    # Check cleanup in the executing thread, including when its query fails.
    session = adapter.session

    @contextmanager
    def checked_session(properties):
        try:
            with session(properties):
                yield
        finally:
            assert adapter._connection_pool.get_attribute("query_tags") is None

    mocker.patch.object(adapter, "session", side_effect=checked_session)
    return adapter


@pytest.mark.parametrize("fail", [False, True])
def test_audit_uses_model_session(tagged_adapter, make_snapshot, mocker, fail):
    model = _model("model", "finance")
    snapshot = make_snapshot(model)
    snapshot.categorize_as(SnapshotChangeCategory.BREAKING)
    adapter = tagged_adapter
    adapter.cursor.fetchone.return_value = (0,)
    render = SqlModel.render_audit_query

    def checked_render(self, *args, **kwargs):
        assert adapter._connection_pool.get_attribute("query_tags") == {"project": "finance"}
        return render(self, *args, **kwargs)

    mocker.patch.object(SqlModel, "render_audit_query", checked_render)
    if fail:
        adapter.cursor.execute.side_effect = SQLMeshError("audit failed")
        with pytest.raises(SQLMeshError, match="audit failed"):
            SnapshotEvaluator(adapter).audit(snapshot, snapshots={})
    else:
        SnapshotEvaluator(adapter).audit(snapshot, snapshots={})
    assert adapter.cursor.execute.call_args.kwargs["query_tags"] == {"project": "finance"}


def test_standalone_audit_keeps_connection_tags(tagged_adapter, make_snapshot):
    audit = StandaloneAudit(name="check", query=parse_one("SELECT 1 WHERE FALSE"))
    snapshot = make_snapshot(audit, version="1")
    tagged_adapter.cursor.fetchone.return_value = (0,)
    SnapshotEvaluator(tagged_adapter).audit(snapshot, snapshots={})
    tagged_adapter.session.assert_not_called()
    assert "query_tags" not in tagged_adapter.cursor.execute.call_args.kwargs


def test_audit_preserves_mr_and_task_tags(tagged_adapter, make_snapshot):
    model = _model("model", "finance")
    tags = model.session_properties["query_tags"]
    for key, value in [("mr", "42"), ("task", "7")]:
        tags.args["keys"].append("expressions", exp.Literal.string(key))
        tags.args["values"].append("expressions", exp.Literal.string(value))
    snapshot = make_snapshot(model)
    snapshot.categorize_as(SnapshotChangeCategory.BREAKING)
    tagged_adapter.cursor.fetchone.return_value = (0,)
    SnapshotEvaluator(tagged_adapter).audit(snapshot, snapshots={})
    assert tagged_adapter.cursor.execute.call_args.kwargs["query_tags"] == {
        "project": "finance",
        "mr": "42",
        "task": "7",
    }


@pytest.mark.parametrize("fail", [False, True])
def test_external_discovery_uses_requesting_model_session(tagged_adapter, tmp_path, mocker, fail):
    adapter = tagged_adapter
    models = UniqueKeyDict("models")
    models["a"] = _model("a", "finance", "SELECT * FROM external_a")
    models["b"] = _model("b", "risk", "SELECT * FROM external_b")
    barrier = Barrier(2)
    parent_thread = get_ident()

    def columns(table, **kwargs):
        assert get_ident() != parent_thread
        barrier.wait(timeout=10)
        project = "finance" if "external_a" in table else "risk"
        assert adapter._connection_pool.get_attribute("query_tags") == {"project": project}
        adapter.execute("SELECT 1")
        if fail:
            raise SQLMeshError("discovery failed")
        return {"a": exp.DataType.build("INT")}

    mocker.patch.object(adapter, "columns", side_effect=columns)
    state = mocker.Mock()
    state.nodes_exist.return_value = set()
    create_external_models_file(
        tmp_path / "external_models.yaml",
        models,
        adapter,
        state,
        "databricks",
        max_workers=2,
    )
    assert sorted(
        call.kwargs["query_tags"]["project"] for call in adapter.cursor.execute.call_args_list
    ) == ["finance", "risk"]


@pytest.mark.parametrize("fail", [False, True])
def test_table_discovery_batches_by_project(tagged_adapter, make_snapshot, mocker, fail):
    adapter = tagged_adapter
    snapshots = [
        make_snapshot(_model(name, project))
        for name, project in [("a", "finance"), ("b", "finance"), ("c", "risk")]
    ]
    barrier = Barrier(2)
    parent_thread = get_ident()

    def objects(schema, names, **kwargs):
        assert get_ident() != parent_thread
        barrier.wait(timeout=10)
        project = "risk" if names == {"c"} else "finance"
        assert names == ({"c"} if project == "risk" else {"a", "b"})
        assert adapter._connection_pool.get_attribute("query_tags") == {"project": project}
        assert kwargs["safe_to_cache"] is True
        adapter.execute("SELECT 1")
        if fail:
            raise SQLMeshError("discovery failed")
        return [
            DataObject(schema=schema.db, name=name, type=DataObjectType.TABLE) for name in names
        ]

    mocker.patch.object(adapter, "get_data_objects", side_effect=objects)
    evaluator = SnapshotEvaluator(adapter, ddl_concurrent_tasks=2)
    if fail:
        with pytest.raises(SQLMeshError, match="discovery failed"):
            evaluator._get_data_objects(snapshots, lambda s: exp.to_table(s.name))
    else:
        result = evaluator._get_data_objects(snapshots, lambda s: exp.to_table(s.name))
        assert set(result) == {s.snapshot_id for s in snapshots}
    assert adapter.get_data_objects.call_count == 2


@pytest.mark.parametrize("fail", [False, True])
def test_model_tests_tag_setup_execution_and_cleanup(tagged_adapter, tmp_path, mocker, fail):
    adapter = tagged_adapter
    models = UniqueKeyDict("models")
    metadata = []
    projects = {"a": "finance", "b": "risk"}
    for name, project in projects.items():
        model = _model(name, project)
        models[model.fqn] = model
        metadata.append(
            ModelTestMetadata(
                path=tmp_path / f"{name}.yaml",
                test_name=name,
                body={
                    "model": model.fqn,
                    "outputs": {"query": {"rows": [{"a": 1}]}},
                },
            )
        )
    mocker.patch(
        "sqlmesh.core.test.runner.create_testing_engine_adapters",
        return_value={m: adapter for m in metadata},
    )
    barrier = Barrier(2)
    parent_thread = get_ident()

    def execute_phase(test, phase):
        assert get_ident() != parent_thread
        assert adapter._connection_pool.get_attribute("query_tags") == {
            "project": projects[test.test_name]
        }
        adapter.execute(f"SELECT '{phase}'")

    def setup(test):
        barrier.wait(timeout=10)
        execute_phase(test, "setup")

    def run(test):
        execute_phase(test, "test")
        if fail:
            raise SQLMeshError("test failed")

    mocker.patch.object(SqlModelTest, "setUp", setup)
    mocker.patch.object(SqlModelTest, "runTest", run)
    mocker.patch.object(SqlModelTest, "tearDown", lambda test: execute_phase(test, "cleanup"))
    config = Config(
        gateways=GatewayConfig(test_connection=DuckDBConnectionConfig(concurrent_tasks=2))
    )
    result = run_tests(metadata, models, config, selected_gateway="", dialect="databricks")
    assert result.testsRun == 2
    assert len(result.errors) == (2 if fail else 0)
    calls = adapter.cursor.execute.call_args_list
    assert len(calls) == 6
    for project in ("finance", "risk"):
        assert [
            call.args[0] for call in calls if call.kwargs["query_tags"]["project"] == project
        ] == ["SELECT 'setup'", "SELECT 'test'", "SELECT 'cleanup'"]


def test_registered_external_discovery_preserves_columns(
    make_mocked_engine_adapter, tmp_path, mocker
):
    adapter = make_mocked_engine_adapter(DatabricksEngineAdapter, default_catalog="test_catalog")
    adapter.cursor.fetchall.return_value = [("id", "BIGINT"), ("items", "ARRAY<STRING>")]
    external = create_external_model(
        name="raw9.stribog.source",
        dialect="databricks",
        defaults={"session_properties": {"query_tags": {"project": "tosca"}}},
    )
    state = mocker.Mock()
    state.nodes_exist.return_value = set()
    output = tmp_path / "external_models.yaml"
    create_external_models_file(output, {external.fqn: external}, adapter, state, "databricks")
    calls = adapter.cursor.execute.call_args_list
    assert calls[0].args[0] == "USE CATALOG `test_catalog`"
    assert "query_tags" not in calls[0].kwargs
    assert "system.information_schema.columns" in calls[1].args[0]
    assert calls[1].kwargs["query_tags"] == {"project": "tosca"}
    assert yaml.load(output)[0]["columns"] == {"id": "BIGINT", "items": "ARRAY<STRING>"}
    assert adapter._connection_pool.get_attribute("query_tags") is None


def test_external_without_project_properties_is_not_given_a_false_owner(
    make_mocked_engine_adapter, tmp_path, mocker
):
    adapter = make_mocked_engine_adapter(DatabricksEngineAdapter, default_catalog="test_catalog")
    adapter.cursor.fetchall.return_value = [("id", "BIGINT")]
    external = create_external_model(name="raw9.stribog.source", dialect="databricks")
    consumer = _model("consumer", "tosca", "SELECT id FROM raw9.stribog.source")
    state = mocker.Mock()
    state.nodes_exist.return_value = set()
    models = {external.fqn: external, consumer.fqn: consumer}
    create_external_models_file(
        tmp_path / "external_models.yaml",
        models,
        adapter,
        state,
        "databricks",
        all_models=models,
    )
    calls = adapter.cursor.execute.call_args_list
    assert len(calls) == 1
    assert "system.information_schema.columns" in calls[0].args[0]
    assert "query_tags" not in calls[0].kwargs


def test_real_test_lifecycle_receives_project_tags(make_mocked_engine_adapter, tmp_path, mocker):
    adapter = make_mocked_engine_adapter(DatabricksEngineAdapter, default_catalog="test_catalog")
    adapter.cursor.fetchall_arrow.return_value = pa.table({"id": [1]})
    model = _model("model", "tosca", "SELECT id FROM external_source")
    metadata = ModelTestMetadata(
        path=tmp_path / "test.yaml",
        test_name="model",
        body={
            "model": model.fqn,
            "inputs": {"external_source": {"rows": [{"id": 1}], "columns": {"id": "INT"}}},
            "outputs": {"query": {"rows": [{"id": 1}]}},
        },
    )
    mocker.patch(
        "sqlmesh.core.test.runner.create_testing_engine_adapters",
        return_value={metadata: adapter},
    )
    config = Config(gateways=GatewayConfig(test_connection=DuckDBConnectionConfig()))
    result = run_tests([metadata], {model.fqn: model}, config, "", dialect="databricks")
    assert result.wasSuccessful(), result.errors
    sql = [call.args[0] for call in adapter.cursor.execute.call_args_list]
    assert any(statement.startswith("CREATE SCHEMA") for statement in sql)
    assert any(statement.startswith("CREATE OR REPLACE VIEW") for statement in sql)
    assert any(statement.startswith("DROP SCHEMA") for statement in sql)
    for call in adapter.cursor.execute.call_args_list:
        if not call.args[0].startswith("USE CATALOG"):
            assert call.kwargs["query_tags"] == {"project": "tosca"}


def test_real_table_discovery_keeps_cached_results(make_mocked_engine_adapter, make_snapshot):
    adapter = make_mocked_engine_adapter(
        DatabricksEngineAdapter, default_catalog="test_catalog", patch_get_data_objects=False
    )
    adapter.cursor.fetchall_arrow.return_value = pa.table(
        {
            "name": ["a", "b"],
            "schema": ["test_schema", "test_schema"],
            "catalog": ["test_catalog", "test_catalog"],
            "type": ["TABLE", "TABLE"],
        }
    )
    snapshots = [make_snapshot(_model(name, "tosca")) for name in ("a", "b")]
    evaluator = SnapshotEvaluator(adapter)

    def table(snapshot):
        return exp.table_(snapshot.model.view_name, db="test_schema", catalog="test_catalog")

    first = evaluator._get_data_objects(snapshots, table)
    assert set(first) == {snapshot.snapshot_id for snapshot in snapshots}
    assert evaluator._get_data_objects(snapshots, table) == first
    metadata_calls = [
        call
        for call in adapter.cursor.execute.call_args_list
        if "information_schema" in call.args[0]
    ]
    assert len(metadata_calls) == 1
    assert metadata_calls[0].kwargs["query_tags"] == {"project": "tosca"}
