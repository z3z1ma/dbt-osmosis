"""Migration SQL selects physical names while retaining the existing renderer."""

import copy
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from dbt.contracts.graph.manifest import Manifest
from ruamel.yaml import YAML

from dbt_osmosis.core.diff import (
    ChangeCategory,
    ChangeSeverity,
    ColumnAdded,
    ColumnRemoved,
    ColumnRenamed,
    ColumnTypeChanged,
    SchemaDiffResult,
)
from dbt_osmosis.core.migration import MigrationPlanner
from tests.support import run_dbt_command

FIXTURE = Path(__file__).parent / "fixtures" / "duckdb_column_case"
TYPES = ["INTEGER", "BIGINT", "SMALLINT", "INTEGER", "VARCHAR", "INTEGER", "VARCHAR"]


def _project(path):
    project = path / "project"
    shutil.copytree(FIXTURE / "project", project)
    yaml = YAML()
    schema = project / "models" / "schema.yml"
    data = yaml.load(schema.read_text())
    for node in [data["models"][0], data["sources"][0]["tables"][0]]:
        for column, kind in zip(node["columns"], TYPES):
            column["data_type"] = kind
        node["columns"][0]["data_type"] = "VARCHAR"
    yaml.dump(data, schema)
    return project


@pytest.fixture(scope="module")
def parsed_nodes(tmp_path_factory):
    project = _project(tmp_path_factory.mktemp("migration_nodes"))
    run_dbt_command([
        "parse",
        "--project-dir",
        str(project),
        "--profiles-dir",
        str(project),
    ])
    manifest = Manifest.from_dict(json.loads((project / "target" / "manifest.json").read_text()))
    assert not (project / "fixture.duckdb").exists()
    return {
        "model": manifest.nodes["model.case_fixture.accounts"],
        "source": manifest.sources["source.case_fixture.local.source_accounts"],
    }


def _changes(node):
    # Constructed planner inputs, not claims that a producer emitted these changes.
    common = {"node": node, "description": "", "severity": ChangeSeverity.MODERATE}
    return [
        ColumnRemoved(
            category=ChangeCategory.COLUMN_REMOVED,
            column_name="old_col",
            data_type="INTEGER",
            **common,
        ),
        ColumnTypeChanged(
            category=ChangeCategory.TYPE_CHANGED,
            column_name="id",
            old_type="VARCHAR",
            new_type="INTEGER",
            **common,
        ),
        ColumnAdded(
            category=ChangeCategory.COLUMN_ADDED,
            column_name="new_col",
            data_type="INTEGER",
            **common,
        ),
        ColumnRenamed(
            category=ChangeCategory.COLUMN_RENAMED,
            old_name="old_name",
            new_name="new_name",
            similarity_score=0.95,
            **common,
        ),
    ]


@pytest.mark.parametrize("resource", ["model", "source"])
@pytest.mark.parametrize("custom_name", [False, True])
@pytest.mark.parametrize(
    "dialect,table,quoted_id",
    [
        (None, '"main"."physical_accounts"', '"id"'),
        ("bigquery", "`main`.`physical_accounts`", "`id`"),
        ("sqlserver", "[main].[physical_accounts]", "[id]"),
    ],
)
def test_physical_target_for_all_changes(
    parsed_nodes, resource, custom_name, dialect, table, quoted_id
):
    node = copy.deepcopy(parsed_nodes[resource])
    if not custom_name:
        node.name = "physical_accounts"
    before = node.to_dict()
    context = SimpleNamespace(
        project=SimpleNamespace(
            runtime_cfg=SimpleNamespace(
                credentials=SimpleNamespace(type="duckdb", database=node.database)
            )
        )
    )
    planner = MigrationPlanner(context)
    if dialect:
        planner._dialect = dialect
    plan = planner.plan_for_result(
        SchemaDiffResult(node=node, yaml_columns={}, database_columns={}, changes=_changes(node))
    )
    assert node.to_dict() == before
    assert (plan.node_id, plan.node_name) == (node.unique_id, node.name)
    assert [step.change.category for step in plan.steps] == [
        ChangeCategory.COLUMN_RENAMED,
        ChangeCategory.COLUMN_ADDED,
        ChangeCategory.TYPE_CHANGED,
        ChangeCategory.COLUMN_REMOVED,
    ]
    assert [step.is_breaking for step in plan.steps] == [False, False, False, True]
    for step in plan.steps:
        assert table in step.sql
        assert table in step.description
    for step in plan.steps[:3]:
        assert table in step.rollback_sql
    assert (
        plan.steps[3].rollback_sql == "-- ROLLBACK: Cannot restore column 'old_col' without backup"
    )
    type_clause = (
        "SET DATA TYPE" if dialect == "bigquery" else "" if dialect == "sqlserver" else "TYPE"
    )
    assert plan.steps[2].sql == " ".join(
        p for p in ["ALTER TABLE", table, "ALTER COLUMN", quoted_id, type_clause, "INTEGER;"] if p
    )
    assert plan.steps[2].rollback_sql == plan.steps[2].sql.replace("INTEGER;", "VARCHAR;")
    if dialect == "sqlserver":
        assert plan.steps[0].sql == f"EXEC sp_rename '{table}.old_name', 'new_name', 'COLUMN';"


@pytest.mark.parametrize("output_format", ["json", "sql"])
def test_physical_target_through_migration_cli(tmp_path, output_format):
    project = _project(tmp_path)
    raw_catalog = (FIXTURE / "catalog.json").read_bytes()
    before = {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in project.rglob("*.yml")}
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "dbt_osmosis",
            "migration",
            "plan",
            "--project-dir",
            str(project),
            "--profiles-dir",
            str(project),
            "--catalog-path",
            str(FIXTURE / "catalog.json"),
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
    assert (FIXTURE / "catalog.json").read_bytes() == raw_catalog
    assert not (project / "fixture.duckdb").exists()
    forward = 'ALTER TABLE "main"."physical_accounts" ALTER COLUMN "id" TYPE INTEGER;'
    rollback = 'ALTER TABLE "main"."physical_accounts" ALTER COLUMN "id" TYPE VARCHAR;'
    if output_format == "json":
        data = json.loads(result.stdout[result.stdout.index("{\n") :])
        assert data["total_nodes"] == 2
        assert {plan["node_name"] for plan in data["plans"].values()} == {
            "accounts",
            "source_accounts",
        }
        for plan in data["plans"].values():
            assert len(plan["steps"]) == 1
            step = plan["steps"][0]
            assert step["change_type"] == "type_changed"
            assert step["is_breaking"] is True
            assert step["sql"] == forward
            assert step["rollback_sql"] == rollback
    else:
        assert result.stdout.count(forward) == 2
        assert result.stdout.count(rollback) == 2
        assert 'ALTER TABLE "main"."accounts"' not in result.stdout
        assert 'ALTER TABLE "main"."source_accounts"' not in result.stdout
        assert "Migration Plan for accounts" in result.stdout
        assert "Migration Plan for source_accounts" in result.stdout
