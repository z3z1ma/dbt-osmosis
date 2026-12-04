"""Local DuckDB migration plans retain the catalog they introspected."""

import copy
import json
import os
import shutil
import subprocess
import sys
from types import SimpleNamespace

import duckdb
import pytest
from dbt.adapters.duckdb.credentials import Attachment, DuckDBCredentials
from dbt.contracts.graph.manifest import Manifest
from dbt_common.exceptions import DbtRuntimeError
from ruamel.yaml import YAML

from dbt_osmosis.core.diff import SchemaDiffResult
from dbt_osmosis.core.migration import MigrationPlanner
from tests.support import run_dbt_command
from tests.test_migration_physical_identifier import _changes


@pytest.fixture(scope="module")
def attached_catalog_producer(tmp_path_factory):
    project = tmp_path_factory.mktemp("attached_catalog_producer")
    (project / "models").mkdir()
    yaml = YAML()
    yaml.dump(
        {
            "name": "attached_fixture",
            "version": "1.0",
            "config-version": 2,
            "profile": "attached_fixture",
            "models": {"attached_fixture": {"+materialized": "table"}},
        },
        project / "dbt_project.yml",
    )
    yaml.dump(
        {
            "attached_fixture": {
                "target": "local",
                "outputs": {
                    "local": {
                        "type": "duckdb",
                        "path": str(project / "primary_db.duckdb"),
                        "threads": 1,
                        "keep_open": False,
                        "attach": [
                            {
                                "path": str(project / "different_filename.duckdb"),
                                "alias": "ext_catalog",
                            }
                        ],
                    }
                },
            }
        },
        project / "profiles.yml",
    )
    for name, database, data_type in [
        ("primary_accounts", "primary_db", "varchar"),
        ("external_accounts", "ext_catalog", "integer"),
    ]:
        (project / "models" / f"{name}.sql").write_text(
            "{{ config(alias='physical_accounts', database='" + database + "') }}\n"
            f'select 1::{data_type} as "id"\n'
        )
    columns = [{"name": "id", "data_type": "BIGINT"}]
    yaml.dump(
        {
            "version": 2,
            "models": [
                {"name": name, "columns": copy.deepcopy(columns)}
                for name in ["primary_accounts", "external_accounts"]
            ],
            "sources": [
                {
                    "name": "external",
                    "database": "ext_catalog",
                    "schema": "main",
                    "tables": [
                        {
                            "name": "source_accounts",
                            "identifier": "physical_accounts",
                            "columns": copy.deepcopy(columns),
                        }
                    ],
                }
            ],
        },
        project / "models" / "schema.yml",
    )
    for command in [["run"], ["docs", "generate"]]:
        run_dbt_command(command + ["--project-dir", str(project), "--profiles-dir", str(project)])
    with duckdb.connect(str(project / "primary_db.duckdb"), read_only=True) as connection:
        connection.execute(
            f"ATTACH '{project / 'different_filename.duckdb'}' AS ext_catalog (READ_ONLY)"
        )
        assert connection.execute(
            'SELECT typeof(id) FROM "main"."physical_accounts"'
        ).fetchone() == ("VARCHAR",)
        assert connection.execute(
            'SELECT typeof(id) FROM "ext_catalog"."main"."physical_accounts"'
        ).fetchone() == ("INTEGER",)
    manifest = Manifest.from_dict(json.loads((project / "target" / "manifest.json").read_text()))
    return project, manifest


def _run_migration(project, output_format="json"):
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


@pytest.mark.parametrize("output_format", ["json", "sql"])
def test_live_attached_catalog_migration_cli(attached_catalog_producer, output_format):
    project, _ = attached_catalog_producer
    inputs = [*project.rglob("*.yml"), *project.glob("*.duckdb")]
    before = {path: (path.read_bytes(), path.stat().st_mtime_ns) for path in inputs}
    result = _run_migration(project, output_format)
    assert result.returncode == 0, result.stdout + result.stderr
    assert before == {path: (path.read_bytes(), path.stat().st_mtime_ns) for path in inputs}
    primary = 'ALTER TABLE "primary_db"."main"."physical_accounts" ALTER COLUMN "id" TYPE VARCHAR;'
    external = (
        'ALTER TABLE "ext_catalog"."main"."physical_accounts" ALTER COLUMN "id" TYPE INTEGER;'
    )
    if output_format == "json":
        plans = json.loads(result.stdout[result.stdout.index("{\n") :])["plans"]
        assert len(plans) == 3
        for unique_id, plan in plans.items():
            expected = primary if unique_id.endswith("primary_accounts") else external
            assert [step["sql"] for step in plan["steps"]] == [expected]
            assert [step["rollback_sql"] for step in plan["steps"]] == [
                expected.replace("VARCHAR;", "BIGINT;").replace("INTEGER;", "BIGINT;")
            ]
    else:
        assert result.stdout.count(primary) == 1
        assert result.stdout.count(external) == 2
        assert result.stdout.count(external.replace("INTEGER;", "BIGINT;")) == 2


@pytest.mark.parametrize("resource", ["model", "source"])
@pytest.mark.parametrize(
    "database,target_database,attachment_alias,expected_catalog",
    [
        ("ext_catalog", "primary_db", "ext_catalog", '"ext_catalog".'),
        ("EXT_CATALOG", "primary_db", "ext_catalog", '"EXT_CATALOG".'),
        ("ext_catalog", "ext_catalog", "ext_catalog", '"ext_catalog".'),
        ("PRIMARY_DB", "primary_db", "ext_catalog", '"PRIMARY_DB".'),
        ("PRIMARY_DB", "primary_db", None, ""),
        ("ÄCATALOG", "Äcatalog", None, ""),
        ("Äcatalog", "äcatalog", None, '"Äcatalog".'),
        ("ext_catalog", "primary_db", None, '"ext_catalog".'),
        ("ext_catalog", None, None, '"ext_catalog".'),
        ("Äcatalog", "äcatalog", "ext_catalog", '"Äcatalog".'),
        ('ext.cat"alog', "primary_db", 'ext.cat"alog', '"ext.cat""alog".'),
    ],
)
def test_catalog_components_for_all_changes(
    attached_catalog_producer,
    resource,
    database,
    target_database,
    attachment_alias,
    expected_catalog,
):
    project, manifest = attached_catalog_producer
    node = copy.deepcopy(
        manifest.nodes["model.attached_fixture.external_accounts"]
        if resource == "model"
        else manifest.sources["source.attached_fixture.external.source_accounts"]
    )
    node.database = database
    before = node.to_dict()
    credentials = DuckDBCredentials(
        database=target_database,
        path=str(project / "unrelated_filename.duckdb"),
        attach=[Attachment(path=str(project / "attached_file.duckdb"), alias=attachment_alias)]
        if attachment_alias
        else None,
    )
    context = SimpleNamespace(
        project=SimpleNamespace(runtime_cfg=SimpleNamespace(credentials=credentials))
    )
    plan = MigrationPlanner(context).plan_for_result(
        SchemaDiffResult(node=node, yaml_columns={}, database_columns={}, changes=_changes(node))
    )
    table = expected_catalog + '"main"."physical_accounts"'
    assert all(step.sql.startswith(f"ALTER TABLE {table} ") for step in plan.steps)
    assert all(step.rollback_sql.startswith(f"ALTER TABLE {table} ") for step in plan.steps[:-1])
    assert plan.steps[-1].rollback_sql.startswith("-- ROLLBACK:")
    assert node.to_dict() == before


@pytest.mark.parametrize(
    "profile_mode", ["target_alias", "session_default", "unaliased_attachment"]
)
def test_attached_catalog_default_discriminators(attached_catalog_producer, tmp_path, profile_mode):
    source, _ = attached_catalog_producer
    project = tmp_path / "project"
    shutil.copytree(source, project)
    yaml = YAML()
    profiles_path = project / "profiles.yml"
    profiles = yaml.load(profiles_path.read_text())
    output = profiles["attached_fixture"]["outputs"]["local"]
    output["path"] = str(project / "primary_db.duckdb")
    attachment = output["attach"][0]
    attachment["path"] = str(project / "different_filename.duckdb")
    if profile_mode == "target_alias":
        output["database"] = "ext_catalog"
        try:
            DuckDBCredentials.from_dict(copy.deepcopy(output))
        except DbtRuntimeError as error:
            assert "Inconsistency detected between 'path' and 'database'" in str(error)
            pytest.skip("Installed adapter rejects an attachment alias as profile database")
    elif profile_mode == "session_default":
        output["settings"] = {"schema": "ext_catalog.main"}
    else:
        attachment.pop("alias")
        # The adapter derives this attachment name; Osmosis must use parsed metadata.
        external_sql = project / "models" / "external_accounts.sql"
        external_sql.write_text(
            external_sql.read_text().replace("ext_catalog", "different_filename")
        )
        schema_path = project / "models" / "schema.yml"
        schema = yaml.load(schema_path.read_text())
        schema["sources"][0]["database"] = "different_filename"
        yaml.dump(schema, schema_path)
    yaml.dump(profiles, profiles_path)
    before = {
        path: (path.read_bytes(), path.stat().st_mtime_ns)
        for path in [*project.rglob("*.yml"), *project.glob("*.duckdb")]
    }
    result = _run_migration(project)
    assert result.returncode == 0, result.stdout + result.stderr
    if profile_mode == "session_default":
        with duckdb.connect(str(project / "primary_db.duckdb"), read_only=True) as connection:
            connection.execute(
                f"ATTACH '{project / 'different_filename.duckdb'}' AS ext_catalog (READ_ONLY)"
            )
            connection.execute("SET schema = 'ext_catalog.main'")
            assert connection.execute(
                'SELECT typeof(id) FROM "main"."physical_accounts"'
            ).fetchone() == ("INTEGER",)
            assert connection.execute(
                'SELECT typeof(id) FROM "primary_db"."main"."physical_accounts"'
            ).fetchone() == ("VARCHAR",)
    assert before == {path: (path.read_bytes(), path.stat().st_mtime_ns) for path in before}
    plans = json.loads(result.stdout[result.stdout.index("{\n") :])["plans"]
    assert len(plans) == 3
    for unique_id, plan in plans.items():
        database = (
            "primary_db"
            if unique_id.endswith("primary_accounts")
            else ("different_filename" if profile_mode == "unaliased_attachment" else "ext_catalog")
        )
        expected_type = "VARCHAR" if unique_id.endswith("primary_accounts") else "INTEGER"
        assert [step["sql"] for step in plan["steps"]] == [
            f'ALTER TABLE "{database}"."main"."physical_accounts" ALTER COLUMN "id" TYPE {expected_type};'
        ]
        assert [step["rollback_sql"] for step in plan["steps"]] == [
            f'ALTER TABLE "{database}"."main"."physical_accounts" ALTER COLUMN "id" TYPE BIGINT;'
        ]
