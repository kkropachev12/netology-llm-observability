import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import httpx
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config
from src.langfuse_export import credential_values, export_snapshots, redact, verify_readback
from src.model_client import MeteredOpenAI


def test_provider_routing(monkeypatch):
    monkeypatch.setattr(config, "load_env", lambda: None)
    monkeypatch.setenv("OPENAI_API_KEY", "direct-test-key")
    monkeypatch.setenv("OPENROUTER_API_KEY", "router-test-key")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://openrouter.ai/api/v1")
    with config.get_openai_client(config.OPENAI_MODEL) as direct:
        assert str(direct.base_url) == "https://api.openai.com/v1/"
        assert direct.api_key == "direct-test-key"
    with config.get_openai_client(config.OPENROUTER_MODEL) as router:
        assert str(router.base_url) == "https://openrouter.ai/api/v1/"
        assert router.api_key == "router-test-key"


def test_metered_routing_and_pricing():
    models = config.MODELS
    clients = {model: MagicMock() for model in models}
    response = SimpleNamespace(usage=SimpleNamespace(prompt_tokens=1000, completion_tokens=200))
    for client in clients.values():
        client.chat.completions.create.return_value = response
    metered = MeteredOpenAI(clients)
    metered.stage = "task1"
    for model in models:
        metered.chat.completions.create(model=model, messages=[], temperature=0.7, max_tokens=200)
    direct = clients[config.OPENAI_MODEL].chat.completions.create.call_args.kwargs
    router = clients[config.OPENROUTER_MODEL].chat.completions.create.call_args.kwargs
    assert direct == {"model": config.OPENAI_MODEL, "messages": [], "max_completion_tokens": 512}
    assert router == {"model": config.OPENROUTER_MODEL, "messages": [], "temperature": 0.7,
                      "max_tokens": 200, "extra_body": {"reasoning": {"enabled": False}}}
    assert config.estimate_cost(1_000_000, 1_000_000, config.OPENAI_MODEL) == pytest.approx(0.60)
    assert config.estimate_cost(1_000_000, 1_000_000, config.OPENROUTER_MODEL) == pytest.approx(0.149)
    assert metered.total_cost_usd == pytest.approx(0.0002 + 0.000045)
    assert metered.reserved == 0


def test_budget_guard_blocks_before_provider_call():
    client = MagicMock()
    metered = MeteredOpenAI({config.OPENAI_MODEL: client})
    assert metered.budget_usd == config.BUDGET_USD == 0.10
    with pytest.raises(RuntimeError, match="budget limit"):
        metered.chat.completions.create(model=config.OPENAI_MODEL,
                                        messages=[{"role": "user", "content": "a" * 1_000_000}])
    client.chat.completions.create.assert_not_called()
    assert metered.reserved == metered.total_cost_usd == 0


def test_budget_unknown_usage_keeps_reservation():
    client = MagicMock()
    client.chat.completions.create.return_value = SimpleNamespace(usage=None)
    metered = MeteredOpenAI({config.OPENAI_MODEL: client})
    with pytest.raises(RuntimeError, match="request failed"):
        metered.chat.completions.create(model=config.OPENAI_MODEL, messages=[])
    assert metered.unconfirmed_cost_usd > 0
    assert metered.reserved == metered.total_cost_usd == 0


def test_recursive_redaction_preserves_usage():
    payload = {"userEmail": "fixture@example.com", "nested": [
        {"api_key": "dummy-secret", "password": "dummy-password", "accessToken": "opaque"},
        {"text": "Email fixture@example.com, Bearer fixture-auth, sk-lf-dummy, known-secret"},
        {"usage": {"input_tokens": 10, "output_tokens": 20, "total_tokens": 30}},
    ]}
    result = redact(payload, ["known-secret"])
    serialized = json.dumps(result)
    for secret in ("fixture@example.com", "dummy-secret", "dummy-password", "opaque",
                   "fixture-auth", "sk-lf-dummy", "known-secret"):
        assert secret not in serialized
    assert result["nested"][2] == payload["nested"][2]
    assert result["userEmail"] == "[REDACTED]"
    assert payload["userEmail"] == "fixture@example.com"


def test_header_redaction_removes_complete_values():
    payload = (
        "Cookie: theme=light; sessionid=opaque-session-value\r\n"
        "set-cookie: sessionid=another-opaque-value; Path=/; HttpOnly\n"
        "AUTHORIZATION: Digest username=example, response=opaque-digest\n"
        "X-Other: unchanged\n"
        "Authorization: Bearer opaque-token extra-secret"
    )
    assert redact(payload) == (
        "Cookie: [REDACTED]\r\n"
        "set-cookie: [REDACTED]\n"
        "AUTHORIZATION: [REDACTED]\n"
        "X-Other: unchanged\n"
        "Authorization: [REDACTED]"
    )


def test_redaction_preserves_markdown_labels():
    assert redact("**Email:**") == "**Email:**"
    assert redact("**Email:**\nNext section") == "**Email:**\nNext section"
    assert redact("**API-Key:**\n**Set-Cookie:**") == "**API-Key:**\n**Set-Cookie:**"
    assert redact("**Email:** fixture@example.com") == "**Email:** [REDACTED]"
    assert redact("**Password:** fixture-password") == "**Password:** [REDACTED]"


def test_self_hosted_setup_uses_published_port(tmp_path):
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    setup_script = scripts / "setup_langfuse.sh"
    setup_script.write_bytes((Path(__file__).resolve().parents[1] / "scripts" / setup_script.name).read_bytes())
    env_file = tmp_path / ".env"
    env_file.write_text("LANGFUSE_HOST=http://localhost:3000\n")
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    for name, body in {
        "docker": 'case "$*" in\n  *" up -d") exit 0 ;;\n  *" port langfuse-web 3000") echo 127.0.0.1:3005 ;;\n  *) exit 1 ;;\nesac\n',
        "curl": '[[ "${@: -1}" == "http://127.0.0.1:3005/api/public/health" ]]\n',
        "sleep": "exit 1\n",
    }.items():
        stub = bin_dir / name
        stub.write_text("#!/bin/bash\n" + body)
        stub.chmod(0o755)
    result = subprocess.run(
        ["bash", str(setup_script), "self-hosted", "bash", "-c", 'echo "$LANGFUSE_HOST $LANGFUSE_BASE_URL"'],
        env={**os.environ, "PATH": f"{bin_dir}:{os.environ['PATH']}"},
        capture_output=True, text=True, check=True, timeout=5,
    )
    assert result.stdout.splitlines()[-1] == "http://127.0.0.1:3005 http://127.0.0.1:3005"
    assert env_file.read_text() == "LANGFUSE_HOST=http://localhost:3000\n"


def test_snapshot_readback_polls_and_exports(tmp_path, monkeypatch):
    trace_reads = 0
    requests = []

    def handler(request):
        nonlocal trace_reads
        path = request.url.path
        requests.append(path)
        if path == "/api/public/traces":
            trace_reads += 1
            data = [] if trace_reads == 1 else [{"id": "trace-new", "input": "fixture@example.com"}]
        elif path == "/api/public/v2/prompts":
            data = [{"name": "test", "versions": [1, 2, 3]}]
        elif path == "/api/public/datasets":
            data = [{"name": "test"}]
        elif path == "/api/public/datasets/test/runs":
            data = [{"id": "run-one"}, {"id": "run-two"}]
        elif path == "/api/public/v2/scores":
            return httpx.Response(404)
        elif path == "/api/public/scores":
            data = [{"traceId": "trace-new", "name": "quality", "value": 1}]
        else:
            raise AssertionError(path)
        return httpx.Response(200, json={"data": data, "meta": {"totalPages": 1}})

    monkeypatch.setattr("src.langfuse_export.time.sleep", lambda _: None)
    results = {"task1": {"requests": [{"trace_id": "trace-new"}]},
               **{f"task{i}": {"records": []} for i in (2, 3, 4)},
               "task5": {"models": {
                   "one": {"experiment_id": "run-one", "per_item_evaluations": []},
                   "two": {"experiment_id": "run-two", "per_item_evaluations": []},
               }}}
    with httpx.Client(transport=httpx.MockTransport(handler), base_url="http://offline-test") as client:
        summary = export_snapshots(client, tmp_path, results)
    assert trace_reads == 2
    assert set(requests) == {"/api/public/traces", "/api/public/v2/prompts",
                             "/api/public/datasets", "/api/public/datasets/test/runs",
                             "/api/public/v2/scores", "/api/public/scores"}
    assert summary["confirmed_trace_ids"] == ["trace-new"]
    assert summary["confirmed_dataset_run_ids"] == ["run-one", "run-two"]
    assert summary["experiment_score_count"] == 1
    assert set(file.name for file in tmp_path.iterdir()) == {
        "traces.json", "prompts.json", "datasets.json", "scores.json", "summary.json"}
    assert "fixture@example.com" not in (tmp_path / "traces.json").read_text()


def test_structured_dispatch_uses_only_direct_provider():
    from src.eval_pipeline import JudgeResult

    clients = {model: MagicMock() for model in config.MODELS}
    direct, router = (clients[model] for model in config.MODELS)
    direct.beta.chat.completions.parse.return_value = SimpleNamespace(
        usage=SimpleNamespace(prompt_tokens=100, completion_tokens=30))
    metered = MeteredOpenAI(clients)
    metered.beta.chat.completions.parse(model=config.OPENAI_MODEL, messages=[],
                                       response_format=JudgeResult, max_completion_tokens=1024,
                                       temperature=0)
    call = direct.beta.chat.completions.parse.call_args.kwargs
    assert call["max_completion_tokens"] == 1024
    assert "temperature" not in call and "max_tokens" not in call
    router.beta.chat.completions.parse.assert_not_called()
    assert metered.total_cost_usd == pytest.approx(config.estimate_cost(100, 30))


def test_runner_live_preflight(monkeypatch, tmp_path):
    from scripts import run_all_experiments as runner_module

    monkeypatch.setattr(runner_module, "load_env", lambda: None)
    monkeypatch.setattr(runner_module, "get_langfuse_host", lambda: config.DEFAULT_LANGFUSE_HOST)
    api = MagicMock()
    api.get.return_value.status_code = 200
    langfuse = MagicMock()
    langfuse.auth_check.return_value = True
    live_api = MagicMock(return_value=api)
    live_client = MagicMock(return_value=langfuse)
    providers = MagicMock()
    monkeypatch.setattr(runner_module, "public_api_client", live_api)
    monkeypatch.setattr(runner_module, "get_langfuse_client", live_client)
    monkeypatch.setattr(runner_module, "get_openai_client", providers)
    runner = runner_module.ExperimentRunner(tmp_path)
    try:
        runner.start()
        live_api.assert_called_once_with(config.DEFAULT_LANGFUSE_HOST)
        api.get.assert_called_once_with("/api/public/health")
        langfuse.auth_check.assert_called_once()
        assert [call.args[0] for call in providers.call_args_list] == list(config.MODELS)
    finally:
        runner.close()
    langfuse.shutdown.assert_called_once()
    api.close.assert_called_once()

    api.get.return_value.status_code = 503
    providers.reset_mock()
    with pytest.raises(RuntimeError, match="setup failed"):
        runner_module.ExperimentRunner(tmp_path).start()
    providers.assert_not_called()


def test_short_env_values_do_not_corrupt_tasks(monkeypatch):
    monkeypatch.setenv("LANGFUSE_AUTH", "1")
    monkeypatch.setenv("TEST_API_KEY", "fixture-private-secret")
    monkeypatch.setenv("UNRELATED_FLAG", "unrelated-long-value")
    secrets = credential_values()
    assert "1" not in secrets
    assert "fixture-private-secret" in secrets
    assert "unrelated-long-value" not in secrets
    result = redact({"task1": "task1 fixture-private-secret", "task2": "task2"}, (*secrets, "1"))
    assert result == {"task1": "task1 [REDACTED]", "task2": "task2"}


def test_v3_scores_and_native_run_registration():
    from src.eval_pipeline import register_v3_run
    from src.langfuse_export import _list_scores
    from src.langfuse_v3 import V3Langfuse

    posted = []
    read_paths = []

    def handler(request):
        path = request.url.path
        if request.method == "POST":
            body = json.loads(request.content)
            assert isinstance(body, dict)
            posted.append((path, body))
            return httpx.Response(200, json={"datasetRunId": "native-id"} if path.endswith("dataset-run-items") else {"id": body["id"]})
        read_paths.append(path)
        assert path == "/api/public/v2/scores"
        return httpx.Response(200, json={"data": [{"datasetRunId": "native-id"}], "meta": {"totalPages": 1}})

    with httpx.Client(transport=httpx.MockTransport(handler), base_url="http://test") as api:
        client = object.__new__(V3Langfuse)
        client.public_api, client.pending_scores, client.native_run_ids = api, [], {}
        client.create_score(name="format", value=1, trace_id="trace-one", observation_id="obs-one")
        client.create_score(name="pass_rate", value=1, dataset_run_id="sdk-id")
        run = SimpleNamespace(experiment_id="sdk-id", experiment_url="http://test/project/project-one/experiments/results", run_name="run-one",
                              item_results=[SimpleNamespace(item={"id": "item-one"}, trace_id="trace-one"), SimpleNamespace(item={"id": "item-two"}, trace_id="trace-two")])
        native_id, _ = register_v3_run(client, SimpleNamespace(id="dataset-one"), run, {"model": "one"})
        assert native_id == "native-id"
        client.publish_scores()
        assert [path for path, _ in posted] == ["/api/public/dataset-run-items"] * 2 + ["/api/public/scores"] * 2
        assert posted[0][1] == {"datasetItemId": "item-one", "traceId": "trace-one", "runName": "run-one", "metadata": {"model": "one"}}
        assert posted[1][1]["datasetItemId"] == "item-two"
        assert posted[2][1]["observationId"] == "obs-one"
        assert posted[3][1]["datasetRunId"] == "native-id"
        assert not client.pending_scores
        assert _list_scores(api)["data"] == [{"datasetRunId": "native-id"}]
        assert read_paths == ["/api/public/v2/scores"]


def test_incomplete_readback_fails():
    summary = {"confirmed_trace_count": 111, "expected_trace_count": 111,
               "confirmed_prompt_versions": list(range(6)), "expected_prompt_versions": list(range(6)),
               "confirmed_dataset_run_ids": ["one", "two"], "expected_dataset_run_ids": ["one", "two"],
               "confirmed_dataset_run_items": {"one": 8, "two": 8},
               "confirmed_experiment_score_count": 86, "experiment_score_count": 86,
               "expected_experiment_score_count": 86}
    verify_readback(summary)
    for field, value, message in [("confirmed_trace_count", 110, "traces 110/111"),
                                  ("confirmed_prompt_versions", [], "prompt versions 0/6"),
                                  ("confirmed_dataset_run_items", {"one": 8, "two": 7}, "eight items 1/2"),
                                  ("confirmed_experiment_score_count", 85, "scores 85/86")]:
        with pytest.raises(RuntimeError, match=message):
            verify_readback({**summary, field: value})
