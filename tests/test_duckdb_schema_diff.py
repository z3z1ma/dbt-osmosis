"""Catalog-backed schema diff compares DuckDB identity without rewriting names."""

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

from dbt_osmosis.core.diff import (
    ChangeSeverity,
    ColumnAdded,
    ColumnRemoved,
    ColumnTypeChanged,
    SchemaDiff,
)

FIXTURE = Path(__file__).parent / "fixtures" / "duckdb_column_case"
NAMES = ["id", "QuotedName", "[id]", "`id`", '"id"', "ÄID", "äID"]
VARIANTS = ["ID", "QUOTEDNAME", "[ID]", "`ID`", '"ID"', "Äid", "äid"]
TYPES = ["INTEGER", "BIGINT", "SMALLINT", "INTEGER", "VARCHAR", "INTEGER", "VARCHAR"]


def _compare(yaml_types, database_types, *, adapter="duckdb", casing=None, renames=False):
    context = SimpleNamespace(
        project=SimpleNamespace(
            runtime_cfg=SimpleNamespace(credentials=SimpleNamespace(type=adapter))
        ),
        settings=SimpleNamespace(
            output_to_upper=casing == "upper", output_to_lower=casing == "lower"
        ),
    )
    node = SimpleNamespace(
        name="accounts",
        columns={
            name: ColumnInfo(name=name, data_type=kind, description=name)
            for name, kind in yaml_types.items()
        },
    )
    database = {
        name: ColumnMetadata(name=name, type=kind, index=i)
        for i, (name, kind) in enumerate(database_types.items())
    }
    with (
        patch("dbt_osmosis.core.introspection.get_columns", return_value=database),
        patch(
            "dbt_osmosis.core.introspection.resolve_setting",
            side_effect=lambda *a, fallback=None, **k: fallback,
        ),
    ):
        result = SchemaDiff(context, detect_column_renames=renames).compare_node(node)
    assert result.yaml_columns is node.columns
    assert result.database_columns is database
    assert [(c.name, c.data_type, c.description) for c in node.columns.values()] == [
        (name, kind, name) for name, kind in yaml_types.items()
    ]
    return result


@pytest.mark.parametrize("casing", [None, "upper", "lower"])
@pytest.mark.parametrize("renames", [False, True])
def test_case_only_names_have_no_drift(casing, renames):
    assert not _compare(
        dict(zip(VARIANTS, TYPES)), dict(zip(NAMES, TYPES)), casing=casing, renames=renames
    ).changes


@pytest.mark.parametrize("casing", [None, "upper", "lower"])
def test_real_changes_keep_physical_identity(casing):
    yaml_types = dict(zip(VARIANTS, TYPES))
    yaml_types.pop("QUOTEDNAME")
    yaml_types["absent_field"] = "BOOLEAN"
    yaml_types["ID"] = "VARCHAR"
    yaml_types["Äid"] = "VARCHAR"
    result = _compare(yaml_types, dict(zip(NAMES, TYPES)), casing=casing)
    assert {(c.column_name, c.data_type) for c in result.changes if isinstance(c, ColumnAdded)} == {
        ("QuotedName", "BIGINT")
    }
    assert {
        (c.column_name, c.data_type) for c in result.changes if isinstance(c, ColumnRemoved)
    } == {("absent_field", "BOOLEAN")}
    assert {
        (c.column_name, c.old_type, c.new_type)
        for c in result.changes
        if isinstance(c, ColumnTypeChanged)
    } == {("id", "VARCHAR", "INTEGER"), ("ÄID", "VARCHAR", "INTEGER")}
    assert len(result.changes) == 4


@pytest.mark.parametrize("casing", [None, "upper", "lower"])
@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize(
    "yaml_types,database_types,added,removed,type_names",
    [
        ({"ID": "VARCHAR", "id": "INTEGER"}, {"id": "INTEGER"}, set(), {"ID"}, set()),
        ({"ID": "VARCHAR", "id": "VARCHAR"}, {"id": "INTEGER"}, set(), {"ID"}, {"id"}),
        ({"Id": "VARCHAR"}, {"ID": "VARCHAR", "id": "INTEGER"}, {"ID", "id"}, {"Id"}, set()),
        ({"ID": "INTEGER"}, {"ID": "VARCHAR", "id": "INTEGER"}, {"id"}, set(), {"ID"}),
        (
            {"ID": "INTEGER", "id": "VARCHAR"},
            {"ID": "INTEGER", "id": "INTEGER"},
            set(),
            set(),
            {"id"},
        ),
    ],
)
def test_ambiguous_buckets_keep_literal_entries_and_exact_donors(
    casing, reverse, yaml_types, database_types, added, removed, type_names
):
    # Constructed contradictory metadata is not a claim about physical DuckDB columns.
    if reverse:
        yaml_types = dict(reversed(yaml_types.items()))
        database_types = dict(reversed(database_types.items()))
    result = _compare(yaml_types, database_types, casing=casing)
    assert {c.column_name for c in result.changes if isinstance(c, ColumnAdded)} == added
    assert {c.column_name for c in result.changes if isinstance(c, ColumnRemoved)} == removed
    assert {c.column_name for c in result.changes if isinstance(c, ColumnTypeChanged)} == type_names
    assert len(result.changes) == len(added) + len(removed) + len(type_names)


@pytest.mark.parametrize("adapter", ["postgres", "trino", "bigquery"])
def test_other_adapters_retain_default_and_explicit_case_behavior(adapter):
    result = _compare({"ID": "INTEGER"}, {"id": "INTEGER"}, adapter=adapter)
    assert len(result.changes) == 2
    assert not _compare(
        {"ID": "INTEGER"}, {"id": "INTEGER"}, adapter=adapter, casing="upper"
    ).changes


@pytest.mark.parametrize(
    ("declared", "observed", "severity"),
    [
        ("DECIMAL(10, 2)", "DECIMAL(10,0)", ChangeSeverity.MODERATE),
        ("decimal(10,2)", "decimal(11,4)", ChangeSeverity.MODERATE),
        ("numeric(10,2)", "DECIMAL(10,4)", ChangeSeverity.MODERATE),
        ("NUMBER(10, 4)", "dec(12, 3)", ChangeSeverity.MODERATE),
        ("DECIMAL(10,2)", "NUMERIC(12,4)", ChangeSeverity.SAFE),
        ("DECIMAL(10,0)", "DECIMAL(12,2)", ChangeSeverity.SAFE),
        ("DECIMAL(10,2)", "DECIMAL", ChangeSeverity.SAFE),
        ("DECIMAL(10,2)", "VARCHAR(10)", ChangeSeverity.BREAKING),
    ],
)
def test_fixed_point_capacity(declared, observed, severity):
    result = _compare({"Amount": declared}, {"amount": observed})
    (change,) = result.changes
    assert isinstance(change, ColumnTypeChanged)
    assert change.severity is severity
    assert (change.column_name, change.old_type, change.new_type) == ("amount", declared, observed)


@pytest.mark.parametrize(
    ("declared", "observed"),
    [
        ("INTEGER", "INTERVAL"),
        ("POINT", "BIGINT"),
        ("INTEGER", "INTEGER[]"),
        ("INTEGER[]", "INTEGER[3]"),
        ("INTEGER", "STRUCT(id INTEGER)"),
        ("VARCHAR", "MAP(VARCHAR, INTEGER)"),
        ("ARRAY<STRING>", "STRING"),
        ("DATE", "DATETIME"),
        ("BITSTRING", "STRING"),
        ("DECIMAL(10,2)", "DECIMAL(10,2)[]"),
    ],
)
def test_scalar_family_does_not_match_substrings_or_nested_types(declared, observed):
    for before, after in [(declared, observed), (observed, declared)]:
        (change,) = _compare({"Value": before}, {"value": after}).changes
        assert isinstance(change, ColumnTypeChanged)
        assert change.severity is ChangeSeverity.BREAKING
        assert (change.old_type, change.new_type) == (before, after)


@pytest.mark.parametrize(
    ("adapter", "declared", "observed", "severity"),
    [
        ("duckdb", "INT", "INTEGER", ChangeSeverity.SAFE),
        ("duckdb", "INTEGER", "INT", ChangeSeverity.SAFE),
        ("duckdb", "INT8", "INTEGER", ChangeSeverity.MODERATE),
        ("duckdb", "INT4", "BIGINT", ChangeSeverity.SAFE),
        ("duckdb", "INT64", "INTEGER", ChangeSeverity.MODERATE),
        ("postgres", "INT8", "INT4", ChangeSeverity.MODERATE),
        ("duckdb", "DOUBLE PRECISION", "DOUBLE", ChangeSeverity.SAFE),
        ("postgres", "CHARACTER VARYING(10)", "VARCHAR(20)", ChangeSeverity.SAFE),
        ("postgres", "TIMESTAMP(3) WITH TIME ZONE", "TIMESTAMPTZ", ChangeSeverity.SAFE),
        ("bigquery", "INT64", "INTEGER", ChangeSeverity.SAFE),
        ("snowflake", "TIMESTAMP_NTZ(3)", "TIMESTAMP_NTZ(6)", ChangeSeverity.SAFE),
    ],
)
def test_scalar_family_controls(adapter, declared, observed, severity):
    (change,) = _compare({"VALUE": declared}, {"VALUE": observed}, adapter=adapter).changes
    assert isinstance(change, ColumnTypeChanged)
    assert change.severity is severity


def _project(tmp_path, *, casing=None, changes=False):
    yaml = YAML()
    project = tmp_path / "project"
    shutil.copytree(FIXTURE / "project", project)
    profile = yaml.load((project / "profiles.yml").read_text())
    profile["case_fixture"]["outputs"]["local"]["path"] = str(project / "fixture.duckdb")
    yaml.dump(profile, project / "profiles.yml")
    schema = project / "models" / "schema.yml"
    data = yaml.load(schema.read_text())
    for resource in [data["models"][0], data["sources"][0]["tables"][0]]:
        for column, name, kind in zip(resource["columns"], VARIANTS, TYPES):
            column["name"] = name
            column["data_type"] = kind
        if casing:
            resource["meta"]["dbt-osmosis-options"] = {f"output-to-{casing}": True}
        if changes:
            resource["columns"][0]["data_type"] = "VARCHAR"
            resource["columns"][5]["data_type"] = "VARCHAR"
            resource["columns"] = [c for c in resource["columns"] if c["name"] != "QUOTEDNAME"]
            resource["columns"].append({"name": "absent_field", "data_type": "BOOLEAN"})
    data["exposures"] = [
        {
            "name": "unrelated",
            "type": "dashboard",
            "owner": {"name": "Fixture Owner"},
            "depends_on": ["ref('accounts')"],
            "description": "Preserve unrelated YAML",
        }
    ]
    yaml.dump(data, schema)
    return project


def _invoke(project, command, *, renames):
    raw = (FIXTURE / "catalog.json").read_bytes()
    before = {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in project.rglob("*.yml")}
    args = [
        sys.executable,
        "-m",
        "dbt_osmosis",
        *command,
        "--project-dir",
        str(project),
        "--profiles-dir",
        str(project),
        "--catalog-path",
        str(FIXTURE / "catalog.json"),
        "--disable-introspection",
        "--output-format",
        "json",
        "--detect-column-renames" if renames else "--no-detect-column-renames",
    ]
    result = subprocess.run(
        args,
        capture_output=True,
        text=True,
        timeout=180,
        check=False,
        env=dict(os.environ, DBT_SEND_ANONYMOUS_USAGE_STATS="false"),
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert before == {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in before}
    assert not (project / "fixture.duckdb").exists()
    assert (FIXTURE / "catalog.json").read_bytes() == raw
    # Real dbt parsing may prefix JSON stdout with a parsing status message.
    return json.loads(result.stdout[result.stdout.index("{\n") :])


@pytest.mark.parametrize("casing,renames", [(None, True), ("upper", False), ("lower", True)])
def test_case_only_diff_and_migration_through_cli(tmp_path, casing, renames):
    project = _project(tmp_path, casing=casing)
    diff = _invoke(project, ["diff", "schema"], renames=renames)
    assert diff["total_changes"] == 0
    assert diff["nodes"] == []
    plan = _invoke(project, ["migration", "plan"], renames=renames)
    assert plan == {"total_nodes": 0, "plans": {}}


def test_true_drift_and_migration_through_cli(tmp_path):
    project = _project(tmp_path, casing="lower", changes=True)
    diff = _invoke(project, ["diff", "schema"], renames=False)
    assert diff["total_changes"] == 8
    assert {node["name"] for node in diff["nodes"]} == {"accounts", "source_accounts"}
    for node in diff["nodes"]:
        assert node["summary"] == {"column_added": 1, "column_removed": 1, "type_changed": 2}
        descriptions = [change["description"] for change in node["changes"]]
        assert any(
            "'id' type changed from VARCHAR to INTEGER" in description
            for description in descriptions
        )
        assert any(
            "'ÄID' type changed from VARCHAR to INTEGER" in description
            for description in descriptions
        )
    plan = _invoke(project, ["migration", "plan"], renames=False)
    assert plan["total_nodes"] == 2
    for value in plan["plans"].values():
        assert sorted(step["change_type"] for step in value["steps"]) == [
            "column_added",
            "column_removed",
            "type_changed",
            "type_changed",
        ]


def test_nested_type_change_marks_migration_breaking(tmp_path):
    project = _project(tmp_path)
    schema = project / "models" / "schema.yml"
    yaml = YAML()
    data = yaml.load(schema)
    for resource in [data["models"][0], data["sources"][0]["tables"][0]]:
        resource["columns"][0]["data_type"] = "INTEGER[]"
    yaml.dump(data, schema)

    plan = _invoke(project, ["migration", "plan"], renames=False)
    assert plan["total_nodes"] == 2
    for value in plan["plans"].values():
        (step,) = value["steps"]
        assert step["change_type"] == "type_changed"
        assert step["is_breaking"] is True
        assert step["sql"].endswith('ALTER COLUMN "id" TYPE INTEGER;')
        assert step["rollback_sql"].endswith('ALTER COLUMN "id" TYPE INTEGER[];')
