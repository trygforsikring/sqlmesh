from __future__ import annotations

import logging
import typing as t
from collections import Counter
from pathlib import Path

from sqlglot import exp
from sqlglot.helper import seq_get
from sqlglot.optimizer.simplify import gen
from sqlglot.schema import MappingSchema

from sqlmesh.core import constants as c
from sqlmesh.core import dialect as d
from sqlmesh.core.model.definition import (
    ExternalModel,
    Model,
    QueryFacts,
    SqlModel,
    _Model,
    extract_columns_to_types,
)
from sqlmesh.utils.cache import FileCache
from sqlmesh.utils.hashing import crc32
from sqlmesh.utils.process import PoolExecutor, create_process_pool_executor

from dataclasses import dataclass

logger = logging.getLogger(__name__)

if t.TYPE_CHECKING:
    from sqlmesh.core._typing import RendererViolations
    from sqlmesh.core.snapshot import SnapshotId

    T = t.TypeVar("T")


class ModelCache:
    """File-based cache implementation for model definitions.

    Args:
        path: The path to the cache folder.
    """

    def __init__(self, path: Path):
        self.path = path
        self._file_cache: FileCache[t.List[Model]] = FileCache(
            path,
            prefix="model_definition",
        )

    def get_or_load(
        self, name: str, entry_id: str = "", *, loader: t.Callable[[], t.List[Model]]
    ) -> t.List[Model]:
        """Returns an existing cached model definition or loads and caches a new one.
        Args:
            name: The name of the entry.
            entry_id: The unique entry identifier. Used for cache invalidation.
            loader: Used to load a new model definition when no cached instance was found.
        Returns:
            The model definition.
        """
        cache_entry = self._file_cache.get(name, entry_id)
        if isinstance(cache_entry, list) and isinstance(seq_get(cache_entry, 0), _Model):
            return cache_entry

        models = loader()
        if isinstance(models, list) and isinstance(seq_get(models, 0), (SqlModel, ExternalModel)):
            # make sure we preload full_depends_on
            for model in models:
                model.full_depends_on

            self._file_cache.put(name, entry_id, value=models)
        return models

    def put(self, models: t.List[Model], name: str, entry_id: str = "") -> bool:
        if models and isinstance(seq_get(models, 0), (SqlModel, ExternalModel)):
            # make sure we preload full_depends_on
            for model in models:
                model.full_depends_on

            self._file_cache.put(name, entry_id, value=models)
            return True

        return False

    def get(self, name: str, entry_id: str = "") -> t.List[Model]:
        return self._file_cache.get(name, entry_id) or []


@dataclass
class OptimizedQueryCacheEntry:
    optimized_rendered_query: t.Optional[exp.Query]
    renderer_violations: t.Optional[RendererViolations]


@dataclass
class OptimizedQueryMetadataEntry:
    # dtype SQL strings rather than exp.DataType, so the sidecar is tiny and
    # robust to sqlglot serialization changes. None = "not derivable".
    columns_to_types: t.Optional[t.Dict[str, str]]
    query_facts: t.Optional[QueryFacts] = None
    renderer_violations: t.Optional[RendererViolations] = None
    column_descriptions: t.Optional[t.Dict[str, str]] = None


class OptimizedQueryCache:
    """File-based cache implementation for optimized model queries.

    Args:
        path: The path to the cache folder.
    """

    def __init__(self, path: Path):
        self.path = path
        self._file_cache: FileCache[OptimizedQueryCacheEntry] = FileCache(
            path, prefix="optimized_query"
        )
        self._metadata_cache: FileCache[OptimizedQueryMetadataEntry] = FileCache(
            path, prefix="optimized_query_meta"
        )

    def with_optimized_query(self, model: Model, name: t.Optional[str] = None) -> bool:
        """Adds an optimized query to the model's in-memory cache.

        Returns ``True`` if the optimized query was already cached (or was
        already attached to the model's renderer), and ``False`` if a new
        cache entry was created or the model is not a SQL model.

        Args:
            model: The model to add the optimized query to.
            name: The cache entry name of the model.
        """
        if not isinstance(model, SqlModel):
            return False

        renderer = model._query_renderer
        name = OptimizedQueryCache._entry_name(model) if name is None else name
        if renderer._optimized_cache is not None or renderer._optimized_cache_loader is not None:
            if not model.has_cached_query_metadata:
                metadata = self._load_metadata(name, model)
                if metadata is not None:
                    model.set_cached_query_metadata(
                        metadata.query_facts,
                        metadata.renderer_violations,
                        metadata.columns_to_types,
                        metadata.column_descriptions,
                    )
            return True

        exists = self._file_cache.exists(name)
        if not exists:
            metadata = self._put(name, model)
            model.set_cached_query_metadata(
                metadata.query_facts,
                metadata.renderer_violations,
                metadata.columns_to_types,
                metadata.column_descriptions,
            )
        else:
            metadata = self._load_metadata(name, model)
            if metadata is not None:
                model.set_cached_query_metadata(
                    metadata.query_facts,
                    metadata.renderer_violations,
                    metadata.columns_to_types,
                    metadata.column_descriptions,
                )

        renderer.set_optimized_cache_loader(lambda: self._file_cache.get(name))
        return exists

    @t.overload
    def put(self, model: SqlModel) -> str: ...

    @t.overload
    def put(self, model: Model) -> t.Optional[str]: ...

    def put(self, model: Model) -> t.Optional[str]:
        if not isinstance(model, SqlModel):
            return None

        name = OptimizedQueryCache._entry_name(model)

        if self._file_cache.exists(name):
            return name

        self._put(name, model)
        return name

    def _put(self, name: str, model: SqlModel) -> OptimizedQueryMetadataEntry:
        optimized_query = model.render_query()
        renderer_violations = model.violated_rules_for_query

        new_entry = OptimizedQueryCacheEntry(
            optimized_rendered_query=optimized_query,
            renderer_violations=renderer_violations,
        )
        self._file_cache.put(name, value=new_entry)
        return self._put_metadata(name, model, optimized_query, renderer_violations)

    def _put_metadata(
        self,
        name: str,
        model: SqlModel,
        query: t.Optional[exp.Query],
        renderer_violations: t.Optional[RendererViolations] = None,
    ) -> OptimizedQueryMetadataEntry:
        metadata = OptimizedQueryCache._metadata_from_query(model, query, renderer_violations)
        self._metadata_cache.put(
            name,
            value=metadata,
        )
        return metadata

    @staticmethod
    def _query_facts(model: SqlModel, query: t.Optional[exp.Query]) -> QueryFacts:
        if query is None:
            return {"rendered": False, "projection_count": 0, "lint_violations": {}}

        names = [select.output_name for select in query.selects]
        counts = Counter(name for name in names if name and name != "*")
        unnamed = next((select for select in query.selects if not select.output_name), None)
        duplicate = next((name for name, count in counts.items() if count > 1), None)
        lint_violations: t.Dict[str, str] = {}
        if unnamed is not None:
            lint_violations["noambiguousprojections"] = (
                f"Outer projection '{unnamed.sql(dialect=model.dialect)}' must have inferrable names or explicit aliases."
            )
        elif duplicate is not None:
            lint_violations["noambiguousprojections"] = (
                f"Found duplicate outer select name '{duplicate}'"
            )

        return {
            "rendered": True,
            "projection_count": len(query.selects),
            "depends_on_self": model.fqn
            in d.find_tables(
                query,
                default_catalog=model.default_catalog,
                dialect=model.dialect,
            ),
            "lint_violations": lint_violations,
        }

    @staticmethod
    def _metadata_from_query(
        model: SqlModel,
        query: t.Optional[exp.Query],
        renderer_violations: t.Optional[RendererViolations] = None,
    ) -> OptimizedQueryMetadataEntry:
        columns = extract_columns_to_types(query) if query is not None else None
        return OptimizedQueryMetadataEntry(
            columns_to_types=(
                {k: v.sql(dialect=model.dialect) for k, v in columns.items()}
                if columns is not None
                else None
            ),
            query_facts=OptimizedQueryCache._query_facts(model, query),
            renderer_violations=renderer_violations,
            column_descriptions=OptimizedQueryCache._column_descriptions_from_query(query),
        )

    def _load_metadata(self, name: str, model: SqlModel) -> t.Optional[OptimizedQueryMetadataEntry]:
        metadata = self._metadata_cache.get(name)
        if metadata is not None:
            return metadata

        entry = self._file_cache.get(name)
        if entry is None:
            return None

        return self._put_metadata(
            name,
            model,
            entry.optimized_rendered_query,
            entry.renderer_violations,
        )

    @staticmethod
    def _entry_name(model: SqlModel) -> str:
        hash_data = _mapping_schema_hash_data(model.mapping_schema)
        hash_data.append(gen(model.query, comments=True))
        hash_data.append(str([gen(d) for d in model.macro_definitions]))
        hash_data.append(str([(k, v) for k, v in model.sorted_python_env]))
        hash_data.extend(model.jinja_macros.data_hash_values)
        return f"{model.name}_{crc32(hash_data)}"

    @staticmethod
    def _column_descriptions_from_query(
        query: t.Optional[exp.Query],
    ) -> t.Optional[t.Dict[str, str]]:
        if query is None:
            return None
        return {
            select.alias_or_name: select.comments[-1].strip()
            for select in query.selects
            if select.comments
        }


def optimized_query_cache_pool(optimized_query_cache: OptimizedQueryCache) -> PoolExecutor:
    return create_process_pool_executor(
        initializer=_init_optimized_query_cache,
        initargs=(optimized_query_cache,),
        max_workers=c.MAX_FORK_WORKERS,
    )


_optimized_query_cache: t.Optional[OptimizedQueryCache] = None


def _init_optimized_query_cache(optimized_query_cache: OptimizedQueryCache) -> None:
    global _optimized_query_cache
    _optimized_query_cache = optimized_query_cache


def load_optimized_query(
    model_snapshot_id: t.Tuple[Model, SnapshotId],
) -> t.Tuple[
    SnapshotId,
    t.Optional[str],
    t.Optional[OptimizedQueryMetadataEntry],
]:
    assert _optimized_query_cache
    model, snapshot_id = model_snapshot_id

    entry_name = None
    metadata = None

    if isinstance(model, SqlModel):
        try:
            entry_name = _optimized_query_cache.put(model)
            metadata = _optimized_query_cache._load_metadata(entry_name, model)
        except:
            # this can happen if there is a query rendering error.
            # for example, the model query references some python library or function that was available
            # at the time the model was created but has since been removed locally
            logger.exception(f"Failed to cache optimized query for model '{model.name}'")

    return snapshot_id, entry_name, metadata


def load_optimized_query_and_mapping(
    model: Model, mapping: t.Dict
) -> t.Tuple[
    str,
    t.Optional[str],
    str,
    str,
    t.Dict,
    t.Optional[OptimizedQueryMetadataEntry],
]:
    assert _optimized_query_cache

    schema = MappingSchema(normalize=False)
    for parent, columns_to_types in mapping.items():
        schema.add_table(parent, columns_to_types, dialect=model.dialect)
    model.update_schema(schema)

    if isinstance(model, SqlModel):
        entry_name = _optimized_query_cache._entry_name(model)
        _optimized_query_cache.with_optimized_query(model, entry_name)
        metadata = _optimized_query_cache._load_metadata(entry_name, model)
    else:
        entry_name = None
        metadata = None

    return (
        model.fqn,
        entry_name,
        model.data_hash,
        model.metadata_hash,
        model.mapping_schema,
        metadata,
    )


def _mapping_schema_hash_data(schema: t.Dict[str, t.Any]) -> t.List[str]:
    keys = sorted(schema) if all(isinstance(v, dict) for v in schema.values()) else schema

    data = []
    for k in keys:
        data.append(k)
        if isinstance(schema[k], dict):
            data.extend(_mapping_schema_hash_data(schema[k]))
        else:
            data.append(str(schema[k]))

    return data
