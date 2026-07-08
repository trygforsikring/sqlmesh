"""Tests for lazy hydration and release of the optimized query cache."""

import typing as t

import pytest
from sqlglot import exp

from sqlmesh.core import dialect as d
from sqlmesh.core.model import load_sql_based_model
from sqlmesh.core.model.cache import OptimizedQueryCache
from sqlmesh.core.model.definition import SqlModel
from sqlmesh.core.model.schema import update_model_schemas
from sqlmesh.utils import UniqueKeyDict
from sqlmesh.utils.dag import DAG


def _make_model(
    name: str = "db.test_model", query: str = "SELECT a, b FROM db.upstream"
) -> SqlModel:
    model = load_sql_based_model(
        d.parse(f"MODEL (name {name}, dialect duckdb); {query}"),
        default_catalog="catalog",
    )
    assert isinstance(model, SqlModel)
    return model


def _fresh_copy(model: SqlModel) -> SqlModel:
    """A copy with a brand-new renderer, simulating a separate load of the same model."""
    return t.cast(SqlModel, model.copy())


@pytest.fixture
def cache(tmp_path) -> OptimizedQueryCache:
    return OptimizedQueryCache(tmp_path)


def test_cache_miss_computes_pins_and_arms_loader(cache: OptimizedQueryCache) -> None:
    model = _make_model()

    hit = cache.with_optimized_query(model)

    assert not hit
    renderer = model._query_renderer
    # Miss path computes and pins the freshly optimized query...
    assert renderer._optimized_cache is not None
    # ...writes the entry to disk...
    assert cache._file_cache.exists(cache._entry_name(model))
    # ...and arms the loader against it, so cold-cache runs can release too.
    assert renderer._optimized_cache_loader is not None

    # Release now works even on a cold cache: drop, then re-hydrate on demand.
    pinned_sql = renderer._optimized_cache.sql()
    renderer.release_optimized_cache()
    assert renderer._optimized_cache is None
    rendered = model.render_query()
    assert rendered is not None and rendered.sql() == pinned_sql


def test_cache_hit_arms_loader_without_hydrating(cache: OptimizedQueryCache) -> None:
    seed = _make_model()
    cache.with_optimized_query(seed)  # populate the file cache

    model = _fresh_copy(seed)
    renderer = model._query_renderer
    assert renderer._optimized_cache is None

    hit = cache.with_optimized_query(model)

    assert hit
    # Nothing deserialized yet - only the loader is armed.
    assert renderer._optimized_cache is None
    assert renderer._optimized_cache_loader is not None


def test_render_hydrates_lazily_and_keeps_loader_armed(cache: OptimizedQueryCache) -> None:
    seed = _make_model()
    cache.with_optimized_query(seed)

    model = _fresh_copy(seed)
    cache.with_optimized_query(model)
    renderer = model._query_renderer

    query = model.render_query()

    assert isinstance(query, exp.Query)
    assert renderer._optimized_cache is not None
    # The loader stays armed after a successful hydration so release is always safe.
    assert renderer._optimized_cache_loader is not None


def test_release_drops_ast_and_rehydrates_on_next_render(cache: OptimizedQueryCache) -> None:
    seed = _make_model()
    cache.with_optimized_query(seed)

    model = _fresh_copy(seed)
    cache.with_optimized_query(model)
    renderer = model._query_renderer

    first = model.render_query()
    renderer.release_optimized_cache()
    assert renderer._optimized_cache is None
    assert renderer._optimized_cache_loader is not None

    second = model.render_query()

    assert renderer._optimized_cache is not None
    assert isinstance(second, exp.Query)
    # Same semantic query before and after the release round-trip.
    assert first.sql() == second.sql()


def test_release_clears_violations_and_rehydration_restores_them(
    cache: OptimizedQueryCache, tmp_path
) -> None:
    # A star select over an unknown table produces the InvalidSelectStarExpansion violation.
    seed = _make_model(query="SELECT * FROM db.unknown_upstream")
    cache.with_optimized_query(seed)
    assert seed.violated_rules_for_query  # sanity: the entry carries violations

    model = _fresh_copy(seed)
    cache.with_optimized_query(model)
    renderer = model._query_renderer

    model.render_query()
    assert renderer._violated_rules

    renderer.release_optimized_cache()
    assert renderer._violated_rules == {}

    # The public accessor renders first, so violations self-heal.
    assert model.violated_rules_for_query


def test_update_schema_disarms_stale_loader(cache: OptimizedQueryCache) -> None:
    seed = _make_model()
    cache.with_optimized_query(seed)

    model = _fresh_copy(seed)
    cache.with_optimized_query(model)
    renderer = model._query_renderer
    assert renderer._optimized_cache_loader is not None

    # The entry name embeds the mapping schema hash, so a schema change makes it stale.
    model.set_mapping_schema({"db": {"upstream": {"a": "int", "b": "text"}}})

    assert renderer._optimized_cache_loader is None
    assert renderer._optimized_cache is None


def test_corrupt_entry_disarms_loader_and_falls_back_to_render(
    cache: OptimizedQueryCache,
) -> None:
    seed = _make_model()
    cache.with_optimized_query(seed)

    model = _fresh_copy(seed)
    cache.with_optimized_query(model)
    renderer = model._query_renderer
    # Simulate a stale/corrupt entry: the loader returns None.
    renderer.set_optimized_cache_loader(lambda: None)

    query = model.render_query()

    # Fell back to a full render...
    assert isinstance(query, exp.Query)
    # ...and disarmed the loader so it is not retried on every render.
    assert renderer._optimized_cache_loader is None


def test_with_optimized_query_skips_already_hydrated_renderer(
    cache: OptimizedQueryCache,
) -> None:
    # Simulates the multi-project double-attach: snapshot path hydrates, schema path re-attaches.
    model = _make_model()
    cache.with_optimized_query(model)  # miss: computes and pins
    renderer = model._query_renderer
    pinned = renderer._optimized_cache
    assert pinned is not None

    hit = cache.with_optimized_query(model)

    assert hit
    # Same object: no second deserialization/attach happened.
    assert renderer._optimized_cache is pinned


def test_update_model_schemas_releases_after_deriving_columns(tmp_path) -> None:
    def build() -> t.Tuple[UniqueKeyDict[str, t.Any], DAG[str]]:
        parent = _make_model("db.parent", "SELECT 1 AS a, 'x' AS b")
        child = _make_model("db.child", "SELECT * FROM db.parent")
        models: UniqueKeyDict[str, t.Any] = UniqueKeyDict("models")
        models[parent.fqn] = parent
        models[child.fqn] = child
        dag: DAG[str] = DAG()
        for model in models.values():
            dag.add(model.fqn, model.depends_on)
        return models, dag

    # Warm the file cache: a cold miss computes-and-pins (upstream parity),
    # so the lazy/release behavior under test only applies from the second load on.
    warm_models, warm_dag = build()
    update_model_schemas(warm_dag, warm_models, tmp_path)

    models, dag = build()
    parent, child = models.values()
    update_model_schemas(dag, models, tmp_path)

    for model in (parent, child):
        renderer = model._query_renderer
        # Column types were derived and memoized...
        assert model.columns_to_types
        # ...but the big AST was released, with a loader armed for later renders.
        assert renderer._optimized_cache is None, model.fqn
        assert renderer._optimized_cache_loader is not None, model.fqn

    # The star select was expanded via the parent's schema, proving derivation worked.
    assert set(child.columns_to_types) == {"a", "b"}

    # And a post-release render still works (e.g. validate_definition, linting).
    rendered = child.render_query()
    assert isinstance(rendered, exp.Query)


def test_second_load_uses_lazy_path_end_to_end(tmp_path) -> None:
    """First load populates the cache (miss path); a second load of the same
    models must go fully lazy: loaders armed, columns derived, ASTs released."""

    def build() -> t.Tuple[UniqueKeyDict[str, t.Any], DAG[str]]:
        parent = _make_model("db.parent", "SELECT 1 AS a, 'x' AS b")
        child = _make_model("db.child", "SELECT * FROM db.parent")
        models: UniqueKeyDict[str, t.Any] = UniqueKeyDict("models")
        models[parent.fqn] = parent
        models[child.fqn] = child
        dag: DAG[str] = DAG()
        for model in models.values():
            dag.add(model.fqn, model.depends_on)
        return models, dag

    models1, dag1 = build()
    update_model_schemas(dag1, models1, tmp_path)

    models2, dag2 = build()
    update_model_schemas(dag2, models2, tmp_path)

    for model in models2.values():
        renderer = model._query_renderer
        assert model.columns_to_types
        assert renderer._optimized_cache is None
        assert renderer._optimized_cache_loader is not None
