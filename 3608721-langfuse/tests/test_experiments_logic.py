"""Offline experiment coverage with real Langfuse SDK and a local collector."""

import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import pytest
import numpy as np
from langfuse import Langfuse
from opentelemetry.sdk.trace import TracerProvider

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import reporting
from src.config import MODELS, OPENAI_MODEL, OPENROUTER_MODEL, estimate_cost
from src.experiments_ab_params import (
    build_task3_summary,
    jaccard_variability,
    latency_percentiles,
    mann_whitney_u_pvalue,
    run_task3_ab_testing,
    run_task4_param_experiments,
    welch_ttest,
)
from src.experiments_basic import run_task1_basic_tracing, run_task2_prompt_versioning
from tools.local_langfuse_collector import local_collector


def test_welch_ttest():
    statistic, p_value = welch_ttest([1, 2, 3], [3, 4, 5])
    assert statistic == pytest.approx(-math.sqrt(6))
    assert p_value == pytest.approx(0.0704839969)
    assert welch_ttest(np.array([1, 2]), np.array([3, 4])) == pytest.approx(
        welch_ttest([1, 2], [3, 4])
    )
    assert welch_ttest([2, 2], [2, 2]) == (0, 1)
    assert welch_ttest([2, 2], [3, 3]) == (-math.inf, 0)
    with pytest.raises(ValueError):
        welch_ttest([1], [1, 2])


def test_mann_whitney_u_pvalue():
    assert mann_whitney_u_pvalue([1, 2, 3], [4, 5, 6]) == pytest.approx(0.1)
    assert mann_whitney_u_pvalue([1, 1, 1], [1, 1, 1]) == 1.0
    assert mann_whitney_u_pvalue([1, 2, 2], [2, 3, 3]) == pytest.approx(0.1572992071)


@pytest.mark.parametrize("b_count", [15, 16])
def test_identical_ratings_summary_is_json_serializable(b_count):
    records = [
        {"variant": variant, "rating": 4.2, "latency_ms": 100, "tokens": 50,
         "cost_usd": 0.001, "prompt_name": variant, "prompt_version": 1}
        for variant, count in (("A", 15), ("B", b_count)) for _ in range(count)
    ]
    summary = build_task3_summary(records)
    assert summary["p_value"] == summary["mann_whitney_u_p_value"] == 1.0
    assert summary["welch_t_statistic"] == 0.0
    assert summary["mann_whitney_u_statistic"] == 15 * b_count / 2
    assert summary["better_variant"] is None
    json.dumps(summary, allow_nan=False)


def test_mann_whitney_nan_pvalue(monkeypatch):
    monkeypatch.setattr("src.experiments_ab_params.stats.mannwhitneyu", lambda *args, **kwargs:
                        SimpleNamespace(statistic=2, pvalue=math.nan))
    assert mann_whitney_u_pvalue([1, 2], [1, 2]) == 1.0


@pytest.mark.parametrize(("texts", "expected"), [
    ([], 0),
    (["один"], 0),
    (["Привет, мир!", "мир ПРИВЕТ"], 0),
    (["кошка", "собака"], 1),
    (["кошка мяч", "собака мяч"], 2 / 3),
    (["", ""], 0),
    (["а б", "а в", "а б"], 4 / 9),
])
def test_jaccard_variability(texts, expected):
    assert jaccard_variability(texts) == pytest.approx(expected)


def test_latency_percentiles():
    assert latency_percentiles([100, 200, 300, 400, 500]) == {
        "p50": 300.0, "p90": 460.0, "p95": 480.0,
    }
    assert latency_percentiles([100]) == {"p50": 100, "p90": 100, "p95": 100}


class OfflineCompletions:
    def __init__(self):
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        limit = kwargs.get("max_completion_tokens", kwargs.get("max_tokens"))
        output_tokens = min(limit, 90)
        output = (
            "Суть: " + kwargs["messages"][-1]["content"] +
            "\nДействия: Проверьте данные и настройки, сравните результаты. "
            "Сохраните изменения и повторите проверку.\n"
            "Следующий шаг: Обратитесь в поддержку при повторной ошибке."
        )
        finish_reason = "length" if output_tokens == limit else "stop"
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=output),
                                     finish_reason=finish_reason)],
            usage=SimpleNamespace(prompt_tokens=50, completion_tokens=output_tokens,
                                  total_tokens=50 + output_tokens),
        )


def test_experiment_summaries_and_sdk_traces(tmp_path):
    completions = OfflineCompletions()
    openai = SimpleNamespace(chat=SimpleNamespace(completions=completions))
    with local_collector(tmp_path / "collector") as server:
        client = Langfuse(
            public_key=f"local-public-experiments-{uuid4().hex}", secret_key="local-secret-offline",
            base_url=server.url, tracer_provider=TracerProvider(),
            otel_compression="gzip",
        )
        try:
            results = {
                "task1": run_task1_basic_tracing(client, openai),
                "task2": run_task2_prompt_versioning(client, openai),
                "task3": run_task3_ab_testing(client, openai),
                "task4": run_task4_param_experiments(client, openai),
            }
            snapshot = server.state.snapshot()
        finally:
            client.shutdown()

    t1, t2, t3, t4 = (results[f"task{i}"] for i in range(1, 5))
    assert t1["request_count"] == 20
    assert t1["span_structure"] == {
        "traces": 20, "root_spans": 20, "generation_spans": 20, "spans_per_request": 2,
    }
    assert t1["total_tokens"] == 2800
    assert t1["total_cost_usd"] == pytest.approx(sum(10 * estimate_cost(50, 90, model) for model in MODELS))
    assert len(t2["records"]) == 15
    assert [v["prompt_version"] for v in t2["versions"].values()] == [1, 2, 1]
    assert [v["prompt_type"] for v in t2["versions"].values()] == ["text", "text", "chat"]
    assert [v["prompt_name"] for v in t2["versions"].values()] == [
        "lesson-3608721-v2/support", "lesson-3608721-v2/support",
        "lesson-3608721-v2/support-chat",
    ]
    questions = [
        {r["question"] for r in t2["records"] if r["version"] == version}
        for version in t2["versions"]
    ]
    assert questions[0] == questions[1] == questions[2]
    assert len(questions[0]) == 5
    assert all(0 <= v["quality"] <= 1 and v["quality_std"] >= 0 for v in t2["versions"].values())
    assert len(t3["records"]) == len({r["question"] for r in t3["records"]}) == 30
    assert [v["count"] for v in t3["variants"].values()] == [15, 15]
    assert all(1 <= r["rating"] <= 5 for r in t3["records"])
    assert 0 <= t3["p_value"] <= 1
    assert t3["total_cost_usd"] < 0.05
    assert [sum(e["count"] for e in entries) for entries in t4["sweeps"].values()] == [18, 6, 6]
    assert [e["truncated_count"] for e in t4["sweeps"]["max_tokens"]] == [2, 0, 0]
    assert t4["baseline"]["parameters"] == {
        "temperature": 0.2, "max_tokens": 220, "system_prompt": "default",
        "extra_body": {"reasoning": {"enabled": False}},
    }
    assert len(completions.calls) == 95
    assert len([c for c in completions.calls if c["model"] == OPENAI_MODEL]) == 25
    assert len([c for c in completions.calls if c["model"] == OPENROUTER_MODEL]) == 70
    for call in completions.calls:
        if call["model"] == OPENAI_MODEL:
            assert call["max_completion_tokens"] >= 512
            assert "temperature" not in call and "max_tokens" not in call
        else:
            assert call["extra_body"] == {"reasoning": {"enabled": False}}
            assert "temperature" in call and "max_tokens" in call
    assert len(snapshot["prompts"]) == 5
    assert len(snapshot["traces"]) == 95
    assert len(snapshot["spans"]) == 190
    assert len(snapshot["scores"]) == 30

    spans = {s["spanId"]: s for s in snapshot["spans"]}
    scores = {s["traceId"]: s for s in snapshot["scores"]}
    for record in t1["requests"] + t2["records"] + t3["records"] + t4["records"]:
        generation = spans[record["generation_id"]]
        root = spans[record["root_span_id"]]
        assert generation["parentSpanId"] == root["spanId"]
        assert generation["traceId"] == root["traceId"] == record["trace_id"]
        attrs = generation["attributes"]
        assert attrs["langfuse.trace.tags"] == record["tags"]
        assert attrs["user.id"] == record["user_id"]
        assert attrs["session.id"] == record["session_id"]
        assert json.loads(attrs["langfuse.observation.usage_details"]) == record["usage_details"]
        assert json.loads(attrs["langfuse.observation.cost_details"])["total"] == record["cost_usd"]
        assert attrs["langfuse.observation.model.name"] == record["model"]
        assert attrs["langfuse.observation.output"] == record["output"]
        if record["task"] in {"task2", "task3"}:
            assert attrs["langfuse.observation.prompt.name"] == record["prompt_name"]
            assert attrs["langfuse.observation.prompt.version"] == record["prompt_version"]
        if record["task"] == "task3":
            score = scores[record["trace_id"]]
            assert score["name"] == "user_rating" and score["value"] == record["rating"]
        if record["task"] == "task4":
            for key, value in record["parameters"].items():
                if key == "extra_body":
                    continue
                assert json.loads(attrs[f"langfuse.observation.metadata.{key}"]) == value

    plots = {
        "task1": reporting.plot_task1_tracing,
        "task2": reporting.plot_task2_prompt_versions,
        "task3": reporting.plot_task3_ab_test,
        "task4": reporting.plot_task4_params,
    }
    images = {}
    for task, plot in plots.items():
        images[task] = tmp_path / f"{task}.png"
        plot(results[task], images[task])
        assert images[task].read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    results["task5"] = {"models": {m: {"items": [], "aggregate_metrics": {"pass_rate": 0}} for m in MODELS}}
    images["task5"] = tmp_path / "task5.png"
    dashboard = tmp_path / "dashboard.html"
    reporting.generate_html_dashboard(results, images, dashboard)
    assert dashboard.read_text().count("<table>") == 5
    json.dumps(results, allow_nan=False)
