"""Regression coverage for #495: nesting, rather than sibling history, sets width."""

import io
import os
import subprocess
import sys
import threading
from types import MappingProxyType

import pytest
from ruamel.yaml import YAML
from ruamel.yaml.representer import RepresenterError
from ruamel.yaml.scalarstring import (
    DoubleQuotedScalarString,
    FoldedScalarString,
    LiteralScalarString,
)

from dbt_osmosis.core.schema.parser import create_yaml_instance
from dbt_osmosis.core.schema.reader import _YAML_BUFFER_CACHE, _YAML_ORIGINAL_CACHE, _read_yaml
from dbt_osmosis.core.schema.writer import _write_yaml

INDENTS = [(2, 4, 2), (3, 5, 2), (4, 4, 2), (2, 6, 3)]


def _document(kind, descriptions, count=10):
    resources = [
        {
            "name": f"resource_{i}",
            "columns": [
                {"name": f"col_{j}", "description": description}
                for j, description in enumerate(descriptions)
            ],
        }
        for i in range(count)
    ]
    if kind == "models":
        return {"version": 2, "models": resources}
    return {"version": 2, "sources": [{"name": "source", "schema": "main", "tables": resources}]}


def _resources(data, kind):
    return data["models"] if kind == "models" else data["sources"][0]["tables"]


def _dump(handler, data):
    output = io.StringIO()
    handler.dump(data, output)
    return output.getvalue()


@pytest.mark.parametrize("kind", ["models", "sources"])
@pytest.mark.parametrize("indents", INDENTS)
def test_short_descriptions_ignore_sibling_history(kind, indents):
    handler = create_yaml_instance(
        indent_mapping=indents[0], indent_sequence=indents[1], indent_offset=indents[2]
    )
    data = _document(kind, ["Soft delete flag"] * 5)
    first = _dump(handler, data)
    assert first.count("description: Soft delete flag") == 50
    assert "description: >" not in first
    assert _dump(handler, data) == first  # Same handler resets its traversal state.
    assert _dump(handler, YAML().load(first)) == first
    # Earlier siblings can disappear without changing the remaining scalar styles.
    _resources(data, kind)[:] = _resources(data, kind)[-2:]
    assert _dump(handler, data).count("description: Soft delete flag") == 10


@pytest.mark.parametrize("kind", ["models", "sources"])
@pytest.mark.parametrize("indents", INDENTS)
@pytest.mark.parametrize("width", [60, 100])
def test_nested_description_exact_width_and_one_over(kind, indents, width):
    handler = create_yaml_instance(
        indent_mapping=indents[0], indent_sequence=indents[1], indent_offset=indents[2], width=width
    )
    probe = _dump(handler, _document(kind, ["short"], count=1))
    line = next(line for line in probe.splitlines() if "description: short" in line)
    # Derive the boundary from actual ruamel emission, independently of our helper.
    available = width - line.index("short")
    exact, over = "x" * available, "x" * available + "y"
    text = _dump(handler, _document(kind, [exact, over, exact, over], count=3))
    result = YAML().load(text)
    for resource in _resources(result, kind):
        for column, expected in zip(resource["columns"], [exact, over, exact, over]):
            assert column["description"] == expected
            assert (getattr(column["description"], "style", None) == ">") == (expected == over)
    assert all(line == line.rstrip() for line in text.splitlines())
    assert _dump(handler, result) == text


@pytest.mark.parametrize("kind", ["models", "sources"])
@pytest.mark.parametrize("indents", INDENTS)
def test_quoted_read_write_uses_same_nested_width(tmp_path, kind, indents):
    handler = create_yaml_instance(
        indent_mapping=indents[0], indent_sequence=indents[1], indent_offset=indents[2]
    )
    probe = _dump(handler, _document(kind, ["short"], count=1))
    line = next(line for line in probe.splitlines() if "description: short" in line)
    available = 100 - line.index("short")
    values = ["x" * available, "y" * (available + 1)]
    data = _document(kind, [DoubleQuotedScalarString(value) for value in values], count=3)
    data["x-unrelated"] = {"owner": DoubleQuotedScalarString("Analytics"), "keep": [1, 2]}
    path = tmp_path / "schema.yml"
    YAML().dump(data, path)
    lock = threading.Lock()
    previous = None
    for _ in range(2):
        _YAML_BUFFER_CACHE.clear()
        _YAML_ORIGINAL_CACHE.clear()
        loaded = _read_yaml(handler, lock, path)
        _write_yaml(handler, lock, path, loaded, dry_run=False)
        text = path.read_text()
        result = YAML().load(text)
        for resource in _resources(result, kind):
            assert resource["columns"][0]["description"] == values[0]
            assert getattr(resource["columns"][0]["description"], "style", None) != ">"
            assert resource["columns"][1]["description"] == values[1]
            assert resource["columns"][1]["description"].style == ">"
        assert result["x-unrelated"] == {"owner": "Analytics", "keep": [1, 2]}
        assert 'owner: "Analytics"' in text
        if previous is not None:
            assert text == previous
        previous = text
    _YAML_BUFFER_CACHE.clear()
    _YAML_ORIGINAL_CACHE.clear()


def test_live_ancestry_survives_alias_mapping_proxy_and_representation_errors():
    handler = create_yaml_instance()
    shared = {"name": "shared", "description": "Soft delete flag"}
    data = {"models": [MappingProxyType({"name": "m", "columns": [shared, shared]})]}
    rendered = _dump(handler, data)
    assert "description: Soft delete flag" in rendered
    loaded = YAML().load(rendered)
    assert loaded["models"][0]["columns"][0] is loaded["models"][0]["columns"][1]
    assert handler.representer.containers == []
    with pytest.raises(RepresenterError):
        handler.representer.represent_data({"models": [{"columns": [{"description": object()}]}]})
    assert handler.representer.containers == []
    with pytest.raises(RepresenterError):
        handler.representer.represent_key(object())
    assert not handler.representer.representing_key
    assert (
        _dump(handler, _document("models", ["Soft delete flag"])).count(
            "description: Soft delete flag"
        )
        == 10
    )


def test_explicit_blocks_multiline_boolean_and_model_level_contracts_are_unchanged():
    handler = create_yaml_instance()
    values = [
        FoldedScalarString("short authored block"),
        LiteralScalarString("line one\nline two\n"),
        "line one\nline two",
        "yes",
    ]
    data = _document("models", values, count=2)
    data["models"][0]["description"] = "x" * 87
    data["models"][1]["description"] = "x" * 88
    text = _dump(handler, data)
    result = YAML().load(text)
    assert getattr(result["models"][0]["description"], "style", None) != ">"
    assert result["models"][1]["description"].style == ">"
    for resource in result["models"]:
        assert resource["columns"][0]["description"].style == ">"
        assert resource["columns"][1]["description"].style == "|"
        assert resource["columns"][2]["description"] == "line one\nline two\n"
        assert resource["columns"][3]["description"] == "yes"
    assert 'description: "yes"' in text
    assert _dump(handler, result) == text


@pytest.mark.parametrize("kind", ["models", "sources"])
def test_issue_311_long_descriptions_fold_at_every_position(kind):
    values = ["x" * 65 + " " + "y" * (length - 66) for length in range(80, 88)]
    handler = create_yaml_instance()
    text = _dump(handler, _document(kind, values))
    assert text.count("description: >-") == 80
    assert all(line == line.rstrip() for line in text.splitlines())
    assert _dump(handler, YAML().load(text)) == text


def test_refactor_preserves_short_description_style_through_cli(tmp_path):
    project = tmp_path / "project"
    models = project / "models"
    models.mkdir(parents=True)
    raw = YAML()
    raw.indent(mapping=2, sequence=4, offset=2)
    raw.dump(
        {
            "name": "format_fixture",
            "version": "1.0",
            "config-version": 2,
            "profile": "format_fixture",
            "model-paths": ["models"],
            "models": {"format_fixture": {"+dbt-osmosis": "schema.yml"}},
        },
        project / "dbt_project.yml",
    )
    database = project / "absent.duckdb"
    raw.dump(
        {
            "format_fixture": {
                "target": "local",
                "outputs": {"local": {"type": "duckdb", "path": str(database), "threads": 1}},
            }
        },
        project / "profiles.yml",
    )
    values = ["Soft delete flag"] * 5 + ["x" * 65 + " " + "y" * 16, "line one\nline two\n"]
    data = _document("models", values)
    data.update(_document("sources", values))
    exposure = {
        "name": "report",
        "type": "dashboard",
        "owner": {"name": "Owner"},
        "depends_on": ["ref('resource_0')"],
        "description": "Keep unrelated text",
    }
    data["exposures"] = [exposure]
    for resource in data["models"]:
        (models / f"{resource['name']}.sql").write_text("select 1 as col_0")
    schema = models / "schema.yml"
    raw.dump(data, schema)
    args = [
        sys.executable,
        "-m",
        "dbt_osmosis",
        "yaml",
        "refactor",
        "--project-dir",
        str(project),
        "--profiles-dir",
        str(project),
        "--disable-introspection",
        "--auto-apply",
        "--skip-add-columns",
        "--skip-add-data-types",
        "--skip-inherit-descriptions",
    ]
    env = dict(os.environ, DBT_SEND_ANONYMOUS_USAGE_STATS="false")
    before = {path: (path.read_bytes(), path.stat().st_mtime_ns) for path in project.rglob("*.yml")}
    dry = subprocess.run(
        [*args, "--dry-run"], capture_output=True, text=True, env=env, timeout=180, check=False
    )
    assert dry.returncode == 0, dry.stdout + dry.stderr
    assert before == {path: (path.read_bytes(), path.stat().st_mtime_ns) for path in before}
    previous = None
    for _ in range(2):
        run = subprocess.run(
            args, capture_output=True, text=True, env=env, timeout=180, check=False
        )
        assert run.returncode == 0, run.stdout + run.stderr
        text = schema.read_text()
        result = raw.load(text)
        assert text.count("description: Soft delete flag") == 100
        for kind in ["models", "sources"]:
            for resource in _resources(result, kind):
                assert [str(c["description"]) for c in resource["columns"]] == values
                assert resource["columns"][5]["description"].style == ">"
                assert resource["columns"][6]["description"].style == "|"
        assert result["exposures"] == [exposure]
        assert all(line == line.rstrip() for line in text.splitlines())
        assert not database.exists()
        if previous is not None:
            assert schema.read_bytes() == previous
        previous = schema.read_bytes()


def test_description_context_does_not_capture_identical_non_description_values():
    handler = create_yaml_instance()
    shared = "x" * 80
    text = _dump(
        handler,
        {
            "models": [
                {
                    "name": "m",
                    "columns": [
                        {"name": shared, "description": shared, "meta": {"description": shared}}
                    ],
                }
            ]
        },
    )
    result = YAML().load(text)["models"][0]["columns"][0]
    assert getattr(result["name"], "style", None) != ">"
    assert result["description"].style == ">"
    assert getattr(result["meta"]["description"], "style", None) != ">"
