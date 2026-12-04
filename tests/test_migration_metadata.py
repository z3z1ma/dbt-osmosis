"""Migration planning fails closed when column metadata is unavailable."""

import copy
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest
from dbt.contracts.graph.manifest import Manifest
from ruamel.yaml import YAML

from dbt_osmosis.core.diff import SchemaDiff, SchemaDiffResult
from dbt_osmosis.core.exceptions import IntrospectionError
from dbt_osmosis.core.migration import MigrationPlanner
from tests.support import create_temp_project_copy, rewrite_duckdb_profile_paths, run_dbt_command

FIXTURE = Path(__file__).parent / "fixtures" / "duckdb_column_case" / "project"


@pytest.fixture(scope="module")
def metadata_producer(tmp_path_factory):
    project = create_temp_project_copy(FIXTURE, tmp_path_factory.mktemp("metadata_producer"))
    (project / "models" / "accounts.sql").write_text(
        "{{ config(alias='physical_accounts') }}\nselect 1::integer as id\n"
    )
    yaml = YAML()
    profiles_path = project / "profiles.yml"
    profiles = yaml.load(profiles_path.read_text())
    profiles["case_fixture"]["outputs"]["local"]["keep_open"] = False
    yaml.dump(profiles, profiles_path)
    schema_path = project / "models" / "schema.yml"
    schema = yaml.load(schema_path.read_text())
    for node in [schema["models"][0], schema["sources"][0]["tables"][0]]:
        node["columns"] = [
            {"name": "id", "data_type": "VARCHAR"},
            {"name": "obsolete", "data_type": "INTEGER"},
        ]
    yaml.dump(schema, schema_path)
    for command in [["run"], ["docs", "generate"]]:
        run_dbt_command(command + ["--project-dir", str(project), "--profiles-dir", str(project)])
    catalog = json.loads((project / "target" / "catalog.json").read_text())
    assert len(catalog["nodes"]) == len(catalog["sources"]) == 1
    assert all(
        list(entry["columns"]) == ["id"]
        for entry in [*catalog["nodes"].values(), *catalog["sources"].values()]
    )
    return project


def _consumer(producer, tmp_path):
    project = tmp_path / "project"
    shutil.copytree(producer, project)
    rewrite_duckdb_profile_paths(project)
    yaml = YAML()
    profiles_path = project / "profiles.yml"
    profiles = yaml.load(profiles_path.read_text())
    profiles["case_fixture"]["outputs"]["local"]["config_options"] = {"access_mode": "read_only"}
    yaml.dump(profiles, profiles_path)
    return project


def _fingerprints(project):
    return {
        str(path.relative_to(project)): (
            hashlib.sha256(path.read_bytes()).hexdigest(),
            path.stat().st_mtime_ns,
        )
        for path in [*project.rglob("*.yml"), *project.glob("*.duckdb")]
    }


def _invoke(project, *args):
    catalog = project / "target" / "catalog.json"
    catalog_args = ["--catalog-path", str(catalog)] if catalog.exists() else []
    return subprocess.run(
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
            "--no-detect-column-renames",
            *catalog_args,
            *args,
        ],
        capture_output=True,
        text=True,
        timeout=180,
        check=False,
        env=dict(os.environ, DBT_SEND_ANONYMOUS_USAGE_STATS="false"),
    )


def _missing_source(project):
    yaml = YAML()
    path = project / "models" / "schema.yml"
    schema = yaml.load(path.read_text())
    schema["sources"][0]["tables"][0]["identifier"] = "absent_accounts"
    yaml.dump(schema, path)


@pytest.mark.parametrize("output_format", ["json", "sql", "markdown"])
def test_missing_catalog_relation_aborts_whole_cli_plan(metadata_producer, tmp_path, output_format):
    project = _consumer(metadata_producer, tmp_path)
    _missing_source(project)
    output = tmp_path / "existing-plan.txt"
    output.write_text("preserve this prior plan\n")
    before = _fingerprints(project)
    result = _invoke(
        project,
        "--disable-introspection",
        "--output-format",
        output_format,
        "--output",
        str(output),
        "--severity",
        "safe",
    )
    assert result.returncode != 0, result.stdout + result.stderr
    assert "source.case_fixture.local.source_accounts" in result.stderr
    assert "absent_accounts" in result.stderr
    assert "column metadata" in result.stderr
    assert "catalog" in result.stderr and "introspection" in result.stderr
    assert "ALTER TABLE" not in result.stdout
    assert "No schema changes" not in result.stdout
    assert output.read_text() == "preserve this prior plan\n"
    assert _fingerprints(project) == before


@pytest.mark.parametrize("mode", ["no-catalog", "empty-entry", "live-absent"])
def test_unavailable_metadata_never_emits_yaml_only_drop(metadata_producer, tmp_path, mode):
    project = _consumer(metadata_producer, tmp_path)
    catalog_path = project / "target" / "catalog.json"
    args = ["--disable-introspection"]
    if mode == "empty-entry":
        # Deliberately malformed producer coverage: a valid catalog entry with no columns.
        catalog = json.loads(catalog_path.read_text())
        for entry in [*catalog["nodes"].values(), *catalog["sources"].values()]:
            entry["columns"] = {}
        catalog_path.write_text(json.dumps(catalog))
    else:
        catalog_path.unlink()
        if mode == "live-absent":
            _missing_source(project)
            args = []
    before = _fingerprints(project)
    result = _invoke(project, "--output-format", "sql", *args)
    assert result.returncode != 0, result.stdout + result.stderr
    assert "column metadata" in result.stderr
    assert "ALTER TABLE" not in result.stdout
    assert _fingerprints(project) == before


def test_known_columns_preserve_legitimate_type_change_and_drop(metadata_producer, tmp_path):
    project = _consumer(metadata_producer, tmp_path)
    before = _fingerprints(project)
    result = _invoke(project, "--disable-introspection", "--output-format", "json")
    assert result.returncode == 0, result.stdout + result.stderr
    payload = json.loads(result.stdout[result.stdout.index("{\n") :])
    assert payload["total_nodes"] == 2
    for plan in payload["plans"].values():
        assert [step["sql"] for step in plan["steps"]] == [
            'ALTER TABLE "main"."physical_accounts" ALTER COLUMN "id" TYPE INTEGER;',
            'ALTER TABLE "main"."physical_accounts" DROP COLUMN "obsolete";',
        ]
    assert _fingerprints(project) == before


def _node(producer):
    manifest = Manifest.from_dict(json.loads((producer / "target" / "manifest.json").read_text()))
    return copy.deepcopy(manifest.nodes["model.case_fixture.accounts"])


@pytest.mark.parametrize("has_yaml", [False, True])
def test_required_metadata_stops_before_classification(metadata_producer, has_yaml):
    node = _node(metadata_producer)
    if not has_yaml:
        node.columns = {}
    differ = SchemaDiff(SimpleNamespace(), require_database_columns=True)
    with (
        mock.patch("dbt_osmosis.core.introspection.get_columns", return_value={}),
        mock.patch.object(differ, "_comparison_columns_by_name") as compare,
        pytest.raises(IntrospectionError, match="column metadata"),
    ):
        differ.compare_node(node)
    compare.assert_not_called()


def test_public_planner_refuses_yaml_only_result(metadata_producer):
    node = _node(metadata_producer)
    context = SimpleNamespace(
        project=SimpleNamespace(
            runtime_cfg=SimpleNamespace(credentials=SimpleNamespace(type="duckdb"))
        )
    )
    with pytest.raises(IntrospectionError, match="column metadata"):
        MigrationPlanner(context).plan_for_result(
            SchemaDiffResult(node=node, yaml_columns=node.columns, database_columns={})
        )


def test_optional_diff_metadata_behavior_stays_unchanged(metadata_producer):
    node = _node(metadata_producer)
    context = SimpleNamespace(
        project=SimpleNamespace(
            runtime_cfg=SimpleNamespace(credentials=SimpleNamespace(type="duckdb"))
        )
    )
    with mock.patch("dbt_osmosis.core.introspection.get_columns", return_value={}):
        result = SchemaDiff(context, detect_column_renames=False).compare_node(node)
    assert {change.column_name for change in result.changes} == {"id", "obsolete"}


@pytest.mark.usefixtures("fresh_caches")
@pytest.mark.parametrize("mode", ["adapter-error", "adapter-empty", "ignore-all"])
def test_strict_comparison_handles_unavailable_collection(metadata_producer, tmp_path, mode):
    """Exercise get_columns' real empty-result paths rather than replacing the collector."""
    from dbt_osmosis.core.config import DbtConfiguration, create_dbt_project_context
    from dbt_osmosis.core.settings import YamlRefactorContext, YamlRefactorSettings

    project = _consumer(metadata_producer, tmp_path)
    if mode == "ignore-all":
        yaml = YAML()
        project_file = project / "dbt_project.yml"
        definition = yaml.load(project_file.read_text())
        definition["vars"] = {"dbt-osmosis": {"column_ignore_patterns": [".*"]}}
        yaml.dump(definition, project_file)
    before = _fingerprints(project)
    config = DbtConfiguration(project_dir=str(project), profiles_dir=str(project))
    settings = YamlRefactorSettings(
        catalog_path=str(project / "target" / "catalog.json") if mode == "ignore-all" else None
    )
    with YamlRefactorContext(
        project=create_dbt_project_context(config), settings=settings
    ) as context:
        # Check the effective adapter connection, not just an accepted profile key.
        _, access = context.project.adapter.execute(
            "select current_setting('access_mode'), readonly from duckdb_databases() "
            "where database_name=current_database()",
            auto_begin=False,
            fetch=True,
        )
        assert tuple(access.rows[0]) == ("read_only", True)
        node = context.project.manifest.nodes["model.case_fixture.accounts"]
        with mock.patch.object(
            context.project.adapter,
            "get_columns_in_relation",
            side_effect=RuntimeError("bounded adapter failure")
            if mode == "adapter-error"
            else None,
            return_value=[],
        ) as collect:
            with pytest.raises(IntrospectionError, match="column metadata"):
                SchemaDiff(context, require_database_columns=True).compare_node(node)
            if mode == "ignore-all":
                collect.assert_not_called()
            else:
                collect.assert_called_once()
    assert _fingerprints(project) == before
