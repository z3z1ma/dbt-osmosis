"""DuckDB comparison is ASCII-insensitive; YAML spelling and ownership are not."""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from dbt.contracts.graph.nodes import ColumnInfo
from dbt_common.contracts.metadata import ColumnMetadata
from ruamel.yaml import YAML

from dbt_osmosis.core.introspection import (
    _column_comparison_key,
    _find_column_by_name,
    normalize_column_name,
)
from dbt_osmosis.core.sync_operations import _column_dict_from_manifest, _sync_doc_section
from dbt_osmosis.core.transforms import (
    _incoming_column_for_sync,
    inject_missing_columns,
    remove_columns_not_in_database,
    sort_columns_as_in_database,
    synchronize_data_types,
)

FIXTURE = Path(__file__).parent / "fixtures" / "duckdb_column_case"
NAMES = ["id", "QuotedName", "[id]", "`id`", '"id"', "ÄID", "äID"]
VARIANTS = ["ID", "QUOTEDNAME", "[ID]", "`ID`", '"ID"', "Äid", "äid"]
TYPES = ["INTEGER", "BIGINT", "SMALLINT", "INTEGER", "VARCHAR", "INTEGER", "VARCHAR"]


def _context(*, upper=False, lower=False, adapter="duckdb"):
    return SimpleNamespace(
        project=SimpleNamespace(
            runtime_cfg=SimpleNamespace(credentials=SimpleNamespace(type=adapter))
        ),
        settings=SimpleNamespace(
            output_to_upper=upper,
            output_to_lower=lower,
            skip_add_columns=False,
            skip_add_source_columns=False,
            skip_add_data_types=False,
            skip_merge_meta=False,
            scaffold_empty_configs=False,
            prefer_yaml_values=False,
            use_unrendered_descriptions=True,
        ),
        fusion_compat=False,
        placeholders=set(),
    )


def _setting(*args, fallback=None, **kwargs):
    return fallback


def _incoming():
    return {
        name: ColumnMetadata(name=name, type=data_type, index=i)
        for i, (name, data_type) in enumerate(zip(NAMES, TYPES))
    }


@pytest.mark.parametrize("name,variant", list(zip(NAMES, VARIANTS)))
@pytest.mark.parametrize("case_insensitive", [False, True])
def test_duckdb_comparison_preserves_spelling_and_literal_characters(
    name, variant, case_insensitive
):
    assert normalize_column_name(name, "duckdb") == name
    assert normalize_column_name(variant, "duckdb") == variant
    assert _column_comparison_key(name, "duckdb", case_insensitive=case_insensitive) == (
        _column_comparison_key(variant, "duckdb", case_insensitive=case_insensitive)
    )
    assert _column_comparison_key("ÄID", "duckdb") != _column_comparison_key("äID", "duckdb")
    assert len({_column_comparison_key(n, "duckdb") for n in NAMES}) == len(NAMES)


@pytest.mark.parametrize("adapter", ["postgres", "snowflake", "bigquery", "trino"])
def test_other_adapter_comparison_is_unchanged(adapter):
    # Already-normalized names must not be normalized a second time (notably Snowflake).
    assert _column_comparison_key("Mixed", adapter) == "Mixed"
    assert _column_comparison_key("ÄID", adapter, case_insensitive=True) == "äid"
    assert _find_column_by_name({"id": "INTEGER"}, "ID", adapter) is None


@pytest.mark.parametrize(
    "columns,name,expected",
    [
        ({"id": "INTEGER"}, "ID", "INTEGER"),
        ({"id": "INTEGER", "ID": "VARCHAR"}, "id", "INTEGER"),
        ({"id": "INTEGER", "ID": "VARCHAR"}, "ID", "VARCHAR"),
        ({"id": "INTEGER", "ID": "VARCHAR"}, "Id", None),
        ({"ÄID": "INTEGER", "äID": "VARCHAR"}, "Äid", "INTEGER"),
        ({"äID": "VARCHAR"}, "Äid", None),
        ({"[id]": "SMALLINT"}, "ID", None),
        ({}, "ID", None),
    ],
)
def test_exact_unique_and_ambiguous_type_donors(columns, name, expected):
    # Ambiguous maps are constructed adversarial inputs, not physical DuckDB evidence.
    context = _context()
    assert _find_column_by_name(columns, name, "duckdb") == expected
    incoming = {
        key: ColumnMetadata(name=key, type=value, index=i)
        for i, (key, value) in enumerate(columns.items())
    }
    for case_insensitive in [False, True]:
        selected = _incoming_column_for_sync(
            context,
            name,
            incoming,
            {key.lower(): value for key, value in incoming.items()},
            case_insensitive,
        )
        assert (selected.type if selected else None) == expected
    result = _column_dict_from_manifest(
        context, name, ColumnInfo(name=name, data_type="STALE"), columns
    )
    assert result["name"] == name
    assert result["data_type"] == (expected if expected is not None else "STALE")


@pytest.mark.parametrize("upper,lower", [(False, False), (True, False), (False, True)])
def test_document_transforms_compare_without_rewriting_existing_names(upper, lower):
    context = _context(upper=upper, lower=lower)
    node = SimpleNamespace(
        unique_id="model.case_fixture.accounts",
        resource_type="model",
        columns={
            name: ColumnInfo(name=name, description="Doc " + name, data_type="STALE")
            for name in reversed(VARIANTS)
        },
    )
    incoming = _incoming()
    incoming["NewName"] = ColumnMetadata(name="NewName", type="INTEGER", index=7)
    with (
        patch("dbt_osmosis.core.introspection.resolve_setting", side_effect=_setting),
        patch("dbt_osmosis.core.introspection.get_columns", return_value=incoming),
    ):
        inject_missing_columns(context, node)
        new_name = "NEWNAME" if upper else "newname" if lower else "NewName"
        assert set(node.columns) == {*VARIANTS, new_name}
        node.columns["absent"] = ColumnInfo(name="absent", description="Remove only this")
        remove_columns_not_in_database(context, node)
        sort_columns_as_in_database(context, node)
        synchronize_data_types(context, node)
    assert list(node.columns) == [*VARIANTS, new_name]
    for name, data_type in zip(VARIANTS, TYPES):
        assert node.columns[name].name == name
        assert node.columns[name].description == "Doc " + name
        assert node.columns[name].data_type == (data_type.lower() if lower else data_type)


def test_preexisting_equivalent_yaml_entries_keep_separate_metadata():
    context = _context()
    columns = [
        {
            "name": "ID",
            "description": "{{ doc('upper') }}",
            "quote": True,
            "data_type": "STALE",
            "meta": {"sentinel": "upper"},
        },
        {
            "name": "id",
            "description": "{{ doc('lower') }}",
            "quote": False,
            "data_type": "STALE",
            "meta": {"sentinel": "lower"},
        },
    ]
    section = {"name": "accounts", "columns": columns}
    node = SimpleNamespace(
        unique_id="model.case_fixture.accounts",
        description="",
        columns={c["name"]: ColumnInfo.from_dict(c) for c in columns},
    )
    with (
        patch("dbt_osmosis.core.introspection.resolve_setting", side_effect=_setting),
        patch(
            "dbt_osmosis.core.sync_operations._catalog_column_types", return_value={"id": "INTEGER"}
        ),
        patch("dbt_osmosis.core.introspection.get_columns", return_value={"id": _incoming()["id"]}),
    ):
        inject_missing_columns(context, node)
        remove_columns_not_in_database(context, node)
        sort_columns_as_in_database(context, node)
        _sync_doc_section(context, node, section)
    assert section["columns"] == [{**c, "data_type": "INTEGER"} for c in columns]


@pytest.mark.parametrize("scenario", ["default", "source-only-upper"])
def test_case_comparison_through_cli(tmp_path, scenario):
    yaml = YAML()
    project = tmp_path / "project"
    shutil.copytree(FIXTURE / "project", project)
    profile = yaml.load((project / "profiles.yml").read_text())
    profile["case_fixture"]["outputs"]["local"]["path"] = str(project / "fixture.duckdb")
    yaml.dump(profile, project / "profiles.yml")
    schema = project / "models" / "schema.yml"
    data = yaml.load(schema.read_text())
    exposure = {
        "name": "unrelated_dashboard",
        "type": "dashboard",
        "maturity": "low",
        "owner": {"name": "Fixture Owner"},
        "depends_on": ["ref('accounts')"],
        "description": "Leave unrelated YAML alone",
    }
    data["exposures"] = [exposure]
    for resource in [data["models"][0], data["sources"][0]["tables"][0]]:
        for column, variant in zip(resource["columns"], VARIANTS):
            column["name"] = variant
            if scenario == "source-only-upper" and variant in {"Äid", "äid"}:
                # Explicit output casing can collide Unicode names; preserve the existing override.
                column["meta"]["dbt-osmosis-options"] = {"output-to-upper": False}
        resource["columns"].reverse()
        if scenario == "source-only-upper":
            resource["meta"]["dbt-osmosis-options"] = {"output-to-upper": True}
    yaml.dump(data, schema)
    raw = (FIXTURE / "catalog.json").read_bytes()
    catalog = tmp_path / "catalog.json"
    if scenario == "source-only-upper":
        derived = json.loads(raw)
        derived["nodes"] = {}  # Derived isolation input, not a new producer.
        catalog.write_text(json.dumps(derived))
    else:
        catalog.write_bytes(raw)
    before_catalog = catalog.read_bytes()
    args = [
        sys.executable,
        "-m",
        "dbt_osmosis",
        "yaml",
        "document",
        "--project-dir",
        str(project),
        "--profiles-dir",
        str(project),
        "--catalog-path",
        str(catalog),
        "--disable-introspection",
    ]
    env = dict(os.environ, DBT_SEND_ANONYMOUS_USAGE_STATS="false")
    before = {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in project.rglob("*.yml")}
    dry = subprocess.run(
        [*args, "--dry-run"], capture_output=True, text=True, env=env, timeout=180, check=False
    )
    assert dry.returncode == 0, dry.stdout + dry.stderr
    assert before == {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in before}
    previous = None
    for _ in range(2):
        run = subprocess.run(
            args, capture_output=True, text=True, env=env, timeout=180, check=False
        )
        assert run.returncode == 0, run.stdout + run.stderr
        if previous is not None:
            assert schema.read_bytes() == previous
        previous = schema.read_bytes()
        output = yaml.load(previous)
        assert output["exposures"] == [exposure]
        for resource in [output["models"][0], output["sources"][0]["tables"][0]]:
            assert resource["meta"]["future_semantics"] == {"keep": True}
            assert [column["name"] for column in resource["columns"]] == VARIANTS
            for column, name, data_type in zip(resource["columns"], NAMES, TYPES):
                assert column["data_type"] == data_type
                assert column["description"] == "Doc " + name
                assert column["quote"] is (name != "id")
                assert column.get("config", {}).get("meta", column.get("meta"))["sentinel"] == name
        assert not (project / "fixture.duckdb").exists()
        assert catalog.read_bytes() == before_catalog
        assert (FIXTURE / "catalog.json").read_bytes() == raw


def test_remove_all_absent_equivalent_entries_without_repeat_run_churn():
    context = _context()
    node = SimpleNamespace(
        unique_id="model.case_fixture.accounts",
        columns={
            name: ColumnInfo(name=name, description="Doc " + name)
            for name in ["ID", "id", "QUOTEDNAME"]
        },
    )
    incoming = {"QuotedName": _incoming()["QuotedName"]}
    with (
        patch("dbt_osmosis.core.introspection.resolve_setting", side_effect=_setting),
        patch("dbt_osmosis.core.introspection.get_columns", return_value=incoming),
    ):
        remove_columns_not_in_database(context, node)
        assert list(node.columns) == ["QUOTEDNAME"]
        remove_columns_not_in_database(context, node)
        assert list(node.columns) == ["QUOTEDNAME"]


def test_skip_settings_preserve_types_and_prevent_new_columns():
    context = _context()
    context.settings.skip_add_columns = True
    context.settings.skip_add_data_types = True
    column = {"name": "ID", "data_type": "STALE", "description": "Keep docs", "quote": False}
    section = {"name": "accounts", "columns": [column]}
    node = SimpleNamespace(
        unique_id="model.case_fixture.accounts",
        description="",
        columns={"ID": ColumnInfo.from_dict(column)},
    )
    with (
        patch("dbt_osmosis.core.introspection.resolve_setting", side_effect=_setting),
        patch("dbt_osmosis.core.introspection.get_columns", return_value=_incoming()),
        patch(
            "dbt_osmosis.core.sync_operations._catalog_column_types",
            return_value=dict(zip(NAMES, TYPES)),
        ),
    ):
        inject_missing_columns(context, node)
        synchronize_data_types(context, node)
        _sync_doc_section(context, node, section)
    assert section["columns"] == [column]


@pytest.mark.parametrize("pattern,excluded", [(r"^\[id\]$", "[id]"), (r"^\[ID\]$", None)])
def test_raw_ignore_pattern_runs_before_case_comparison(pattern, excluded):
    from dbt_osmosis.core.introspection import _processed_columns

    context = _context()
    context.ignore_patterns = [pattern]
    result = _processed_columns(context, None, _incoming().values(), catalog=True)
    assert list(result) == [name for name in NAMES if name != excluded]
    assert [column.name for column in result.values()] == list(result)
