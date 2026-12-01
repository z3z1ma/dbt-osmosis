"""Anthropic compatibility requests and CLI synthesis, entirely in-process/offline."""

import importlib
import json
import socket
from functools import partial

import pytest
from click.testing import CliRunner
from ruamel.yaml import YAML

from dbt_osmosis.cli.main import cli
from dbt_osmosis.core import llm
from dbt_osmosis.core.exceptions import LLMResponseError

openai = pytest.importorskip("openai")
http = importlib.import_module("httpx2" if int(openai.__version__.split(".")[0]) >= 3 else "httpx")


@pytest.fixture(params=["default", "override"])
def anthropic_transport(request, monkeypatch):
    """Keep real SDK serialization but reject every socket and ambient credential."""

    def reject_network(*args, **kwargs):
        raise AssertionError("Anthropic synthesis tests must never open a socket")

    monkeypatch.setattr(socket.socket, "connect", reject_network)
    monkeypatch.setattr(socket.socket, "connect_ex", reject_network)
    monkeypatch.setenv("DBT_SEND_ANONYMOUS_USAGE_STATS", "false")
    monkeypatch.setenv("LLM_PROVIDER", "anthropic")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "offline-test-key")
    monkeypatch.delenv("ANTHROPIC_MODEL", raising=False)
    monkeypatch.delenv("ANTHROPIC_BASE_URL", raising=False)
    model = "claude-haiku-4-5"
    endpoint = "https://api.anthropic.com/v1/chat/completions"
    if request.param == "override":
        model = "explicit-gateway-model"
        endpoint = "https://gateway.invalid/custom/v1/chat/completions"
        monkeypatch.setenv("ANTHROPIC_MODEL", model)
        monkeypatch.setenv("ANTHROPIC_BASE_URL", "https://gateway.invalid/custom/v1")
    replies = []
    calls = []

    def handle(req):
        assert req.method == "POST"
        assert str(req.url) == endpoint
        assert req.headers["authorization"] == "Bearer offline-test-key"
        body = json.loads(req.content)
        assert body["model"] == model
        assert [message["role"] for message in body["messages"]] == ["system", "user"]
        assert all(message["content"] for message in body["messages"])
        assert "response_format" not in body  # JSON is prompted, not forced by the API.
        calls.append(body)
        return http.Response(
            200,
            json={
                "id": "offline-anthropic-completion",
                "object": "chat.completion",
                "created": 0,
                "model": model,
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {
                            "role": "assistant",
                            "content": replies.pop(0),
                        },
                    }
                ],
            },
        )

    with http.Client(transport=http.MockTransport(handle)) as client:
        monkeypatch.setattr(
            llm, "OpenAI", partial(openai.OpenAI, http_client=client, max_retries=0)
        )
        yield replies, calls
        assert not replies


def test_anthropic_text_and_json(anthropic_transport):
    replies, calls = anthropic_transport
    expected = {"description": "Customers", "columns": [{"name": "id", "description": "ID"}]}
    replies.extend(["  Customer identifier.  ", "```json\n" + json.dumps(expected) + "\n```"])
    assert llm.generate_column_doc("id", table_name="customers") == "Customer identifier."
    assert llm.generate_model_spec_as_json("select id from customers") == expected
    assert [call["temperature"] for call in calls] == [0.7, 0.3]
    assert "id" in calls[0]["messages"][1]["content"]
    assert "select id from customers" in calls[1]["messages"][1]["content"]


@pytest.mark.parametrize("content,error", [(None, "empty response"), ("not JSON", "invalid JSON")])
def test_anthropic_invalid_json_response(anthropic_transport, content, error):
    replies, _ = anthropic_transport
    replies.append(content)
    with pytest.raises(LLMResponseError, match=error):
        llm.generate_model_spec_as_json("select id from customers")


@pytest.mark.parametrize("missing_columns", [1, 11], ids=["individual", "bulk"])
def test_anthropic_synthesis_cli(anthropic_transport, tmp_path, monkeypatch, missing_columns):
    """Real CLI parsing, dbt manifest, transforms and YAML writes; only HTTP is mocked."""
    replies, calls = anthropic_transport
    monkeypatch.chdir(tmp_path)
    models = tmp_path / "models"
    models.mkdir()
    (tmp_path / "dbt_project.yml").write_text(
        "name: offline_synthesis\nversion: '1.0'\nconfig-version: 2\n"
        "profile: offline_synthesis\nmodel-paths: [models]\n"
    )
    (tmp_path / "profiles.yml").write_text(
        "offline_synthesis:\n  target: test\n  outputs:\n    test:\n"
        "      type: duckdb\n      path: ':memory:'\n      threads: 1\n"
    )
    names = [f"column_{i}" for i in range(missing_columns)]
    (models / "customers.sql").write_text("select " + ", ".join(f"1 as {name}" for name in names))
    columns = [{"name": name, "description": ""} for name in names]
    columns.append({"name": "already_documented", "description": "Keep this description."})
    schema = models / "schema.yml"
    yaml = YAML()
    yaml.dump(
        {"version": 2, "models": [{"name": "customers", "description": "", "columns": columns}]},
        schema,
    )
    if missing_columns > 10:
        replies.append(
            json.dumps({
                "description": "Generated customers.",
                "columns": [{"name": name, "description": f"Generated {name}."} for name in names]
                + [{"name": "already_documented", "description": "Do not overwrite."}],
            })
        )
    else:
        replies.extend(["Generated customers.", "Generated column_0."])
    result = CliRunner().invoke(
        cli,
        [
            "yaml",
            "document",
            "--project-dir",
            str(tmp_path),
            "--profiles-dir",
            str(tmp_path),
            "--disable-introspection",
            "--skip-add-columns",
            "--synthesize",
        ],
    )
    assert result.exit_code == 0, (result.output, result.exception)
    model = yaml.load(schema.read_text())["models"][0]
    assert model["description"] == "Generated customers."
    by_name = {column["name"]: column["description"] for column in model["columns"]}
    assert by_name == {
        **{name: f"Generated {name}." for name in names},
        "already_documented": "Keep this description.",
    }
    assert [call["temperature"] for call in calls] == (
        [0.4] if missing_columns > 10 else [0.7, 0.7]
    )
