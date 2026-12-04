"""DuckDB migration SQL preserves raw catalog identifier components."""

import copy
import json
import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
from dbt.contracts.graph.manifest import Manifest
from ruamel.yaml import YAML

from dbt_osmosis.core.diff import SchemaDiffResult
from dbt_osmosis.core.migration import MigrationPlanner
from tests.support import create_temp_project_copy, run_dbt_command
from tests.test_migration_physical_identifier import _changes

FIXTURE = Path(__file__).parent / "fixtures" / "duckdb_column_case" / "project"
NAMES = ["id", "field.name", 'q"id', '"id"', "Äid", "äid"]


@pytest.fixture(scope="module")
def literal_producer(tmp_path_factory):
    project = create_temp_project_copy(FIXTURE, tmp_path_factory.mktemp("literal_producer"))
    columns = ", ".join(
        f'{index}::integer as "{name.replace(chr(34), chr(34) * 2)}"'
        for index, name in enumerate(NAMES)
    )
    (project / "models" / "accounts.sql").write_text(
        "{{ config(alias='physical.accounts') }}\nselect " + columns + "\n"
    )
    yaml = YAML()
    schema_path = project / "models" / "schema.yml"
    schema = yaml.load(schema_path.read_text())
    schema["sources"][0]["tables"][0]["identifier"] = "physical.accounts"
    for node in [schema["models"][0], schema["sources"][0]["tables"][0]]:
        node["columns"] = [{"name": name, "data_type": "VARCHAR"} for name in NAMES]
    yaml.dump(schema, schema_path)
    for command in [["run"], ["docs", "generate"]]:
        run_dbt_command(command + ["--project-dir", str(project), "--profiles-dir", str(project)])
    catalog_path = project / "target" / "catalog.json"
    catalog = json.loads(catalog_path.read_text())
    for entry in [*catalog["nodes"].values(), *catalog["sources"].values()]:
        assert entry["metadata"]["name"] == "physical.accounts"
        assert list(entry["columns"]) == NAMES
        assert {c["type"] for c in entry["columns"].values()} == {"INTEGER"}
    manifest = Manifest.from_dict(json.loads((project / "target" / "manifest.json").read_text()))
    return (
        project,
        catalog_path,
        {
            "model": manifest.nodes["model.case_fixture.accounts"],
            "source": manifest.sources["source.case_fixture.local.source_accounts"],
        },
    )


@pytest.mark.parametrize("output_format", ["json", "sql"])
def test_literal_identifiers_through_migration_cli(literal_producer, tmp_path, output_format):
    producer, catalog_path, _ = literal_producer
    consumer = create_temp_project_copy(producer, tmp_path)
    before = {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in consumer.rglob("*.yml")}
    catalog_before = (catalog_path.read_bytes(), catalog_path.stat().st_mtime_ns)
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "dbt_osmosis",
            "migration",
            "plan",
            "--project-dir",
            str(consumer),
            "--profiles-dir",
            str(consumer),
            "--catalog-path",
            str(catalog_path),
            "--disable-introspection",
            "--output-format",
            output_format,
            "--no-detect-column-renames",
        ],
        capture_output=True,
        text=True,
        timeout=180,
        check=False,
        env=dict(os.environ, DBT_SEND_ANONYMOUS_USAGE_STATS="false"),
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert before == {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in before}
    assert catalog_before == (catalog_path.read_bytes(), catalog_path.stat().st_mtime_ns)
    assert not (consumer / "fixture.duckdb").exists()
    expected = {
        f'ALTER TABLE "main"."physical.accounts" ALTER COLUMN "{name.replace(chr(34), chr(34) * 2)}" TYPE INTEGER;'
        for name in NAMES
    }
    if output_format == "json":
        data = json.loads(result.stdout[result.stdout.index("{\n") :])
        assert data["total_nodes"] == 2
        assert {p["node_name"] for p in data["plans"].values()} == {"accounts", "source_accounts"}
        for plan in data["plans"].values():
            assert {step["sql"] for step in plan["steps"]} == expected
            assert {step["rollback_sql"] for step in plan["steps"]} == {
                sql.replace("INTEGER;", "VARCHAR;") for sql in expected
            }
            assert len(plan["steps"]) == len(NAMES)
    else:
        for sql in expected:
            assert result.stdout.count(sql) == 2
            assert result.stdout.count(sql.replace("INTEGER;", "VARCHAR;")) == 2


@pytest.mark.parametrize("resource", ["model", "source"])
@pytest.mark.parametrize(
    "schema,identifier,column,quoted_table,quoted_column",
    [
        ("main", "physical.accounts", "field.name", '"main"."physical.accounts"', '"field.name"'),
        ("sche.ma", 'a"b', 'q"id', '"sche.ma"."a""b"', '"q""id"'),
        ('"schema"', '"table"', '"id"', '"""schema"""."""table"""', '"""id"""'),
        ("main", "ordinary", "id", '"main"."ordinary"', '"id"'),
    ],
)
def test_raw_components_for_all_changes(
    literal_producer, resource, schema, identifier, column, quoted_table, quoted_column
):
    node = copy.deepcopy(literal_producer[2][resource])
    node.schema = schema
    if resource == "source":
        node.identifier = identifier
    else:
        node.alias = identifier
    before = node.to_dict()
    changes = _changes(node)  # Synthetic changes applied to genuinely parsed nodes.
    changes = [
        replace(change, old_name=column, new_name=column + ".new")
        if hasattr(change, "old_name")
        else replace(change, column_name=column)
        for change in changes
    ]
    context = SimpleNamespace(
        project=SimpleNamespace(
            runtime_cfg=SimpleNamespace(
                credentials=SimpleNamespace(type="duckdb", database=node.database)
            )
        )
    )
    plan = MigrationPlanner(context).plan_for_result(
        SchemaDiffResult(node=node, yaml_columns={}, database_columns={}, changes=changes)
    )
    new_column = quoted_column[:-1] + '.new"'
    assert [step.sql for step in plan.steps] == [
        f"ALTER TABLE {quoted_table} RENAME COLUMN {quoted_column} TO {new_column};",
        f"ALTER TABLE {quoted_table} ADD COLUMN {quoted_column} INTEGER;",
        f"ALTER TABLE {quoted_table} ALTER COLUMN {quoted_column} TYPE INTEGER;",
        f"ALTER TABLE {quoted_table} DROP COLUMN {quoted_column};",
    ]
    assert [step.rollback_sql for step in plan.steps] == [
        f"ALTER TABLE {quoted_table} RENAME COLUMN {new_column} TO {quoted_column};",
        f"ALTER TABLE {quoted_table} DROP COLUMN {quoted_column};",
        f"ALTER TABLE {quoted_table} ALTER COLUMN {quoted_column} TYPE VARCHAR;",
        f"-- ROLLBACK: Cannot restore column '{column}' without backup",
    ]
    assert node.to_dict() == before
    assert (plan.node_id, plan.node_name) == (node.unique_id, node.name)


@pytest.mark.parametrize(
    "dialect,expected",
    [
        ("postgres", '"sche"."ma"."q"id"'),
        ("redshift", '"sche"."ma"."q"id"'),
        ("snowflake", '"sche"."ma"."q"id"'),
        ("bigquery", '`sche`.`ma`.`q"id`'),
        ("spark", '`sche`.`ma`.`q"id`'),
        ("databricks", '`sche`.`ma`.`q"id`'),
        ("sqlserver", '[sche].[ma].[q"id]'),
    ],
)
def test_other_dialect_identifier_rendering_is_unchanged(dialect, expected):
    context = SimpleNamespace(
        project=SimpleNamespace(
            runtime_cfg=SimpleNamespace(credentials=SimpleNamespace(type=dialect))
        )
    )
    assert MigrationPlanner(context)._quote_identifier('sche.ma.q"id') == expected
