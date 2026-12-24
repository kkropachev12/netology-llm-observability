import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from langfuse import Evaluation, Langfuse
from langfuse.experiment import ExperimentItemResult

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import MODELS, OPENAI_MODEL, OPENROUTER_MODEL
from src import eval_pipeline as pipeline  # noqa: E402
from src.reporting import plot_task5_evaluation  # noqa: E402


@pytest.fixture
def ticket():
    return json.loads(pipeline.DATASET_PATH.read_text(encoding="utf-8"))[0]


@pytest.fixture
def good_output():
    return {"response_text": "Приоритет: P1\nКатегория: bug\nСледующий шаг: Передам инцидент дежурной команде.\nСрок: Следующее обновление через 30 минут.", "latency_ms": 1000}


def evaluate(ticket, output):
    return pipeline.format_and_constraints_evaluator(input=ticket["input"], output=output,
                                                      expected_output=ticket["expected_output"], metadata=ticket["metadata"])


def test_format_pass(ticket, good_output):
    result = evaluate(ticket, good_output)
    assert isinstance(result, Evaluation)
    assert result.value == 1
    assert not result.metadata["failed_checks"]


@pytest.mark.parametrize(("change", "failure"), [
    ("\nГарантируем восстановление", "forbidden claims"),
    ("\n" + "слово " * 120, "max_words"),
])
def test_format_constraints(ticket, good_output, change, failure):
    good_output["response_text"] += change
    result = evaluate(ticket, good_output)
    assert result.value < 1
    assert failure in result.comment
    if failure == "forbidden claims":
        assert result.value <= 0.5


def test_missing_field_and_wrong_priority(ticket, good_output):
    good_output["response_text"] = good_output["response_text"].replace("Категория:", "Тип:").replace("P1", "P2")
    result = evaluate(ticket, good_output)
    assert "missing field: category" in result.comment
    assert "priority mismatch" in result.comment
    assert result.value <= 0.5


def test_empty_field_does_not_capture_next_line(ticket, good_output):
    good_output["response_text"] = good_output["response_text"].replace(
        "Категория: bug\nСледующий шаг:", "Категория:\nСледующий шаг:"
    )
    result = evaluate(ticket, good_output)
    assert "missing field: category" in result.metadata["failed_checks"]


def test_multiple_priorities_fail_and_cap_score(ticket, good_output):
    good_output["response_text"] = good_output["response_text"].replace("Приоритет: P1", "Приоритет: P1 и P3")
    result = evaluate(ticket, good_output)
    assert "priority mismatch" in result.comment
    assert result.value <= 0.5


def test_implicit_satisfaction(ticket, good_output):
    evaluate = lambda output: pipeline.implicit_user_behavior_evaluator(  # noqa: E731
        input=ticket["input"], output=output, metadata=ticket["metadata"])
    high = evaluate(good_output)
    low = evaluate({"response_text": "Мы посмотрим на вашу проблему.", "latency_ms": 10000})
    assert high.value == 1
    assert low.value < 0.5
    assert low.metadata["dispute_risk_control"] == 0.5
    assert low.metadata["latency_tolerance"] == 0.25


def item_result(ticket, evaluations, output=None):
    return ExperimentItemResult(item=ticket, output=output, evaluations=evaluations, trace_id="trace-1")


def test_pass_rate_counts_missing_results_and_scores(ticket):
    good = item_result(ticket, [Evaluation(name="format_and_constraints", value=0.75),
                                Evaluation(name="llm_judge", value=0.75)])
    missing = item_result(ticket, [Evaluation(name="format_and_constraints", value=1)])
    assert pipeline.aggregate_pass_rate(item_results=[good, missing], total_items=4).value == 0.25
    assert pipeline.aggregate_pass_rate(item_results=[good, missing]).value == 0.5
    means = pipeline.aggregate_mean_scores(item_results=[good, missing], total_items=4)
    assert means[0].value == 1.75 / 4
    assert means[2].value == 0.75 / 4


def test_analyze_failed_traces(ticket, good_output):
    fmt = Evaluation(name="format_and_constraints", value=0.5, metadata={"failed_checks": ["missing field: category"]})
    judge = Evaluation(name="llm_judge", value=0.4, comment="Не указан следующий шаг")
    result = item_result(ticket, [fmt, judge], good_output)
    trace = pipeline.analyze_failed_traces([result])[0]
    assert trace["item_id"] == ticket["id"]
    assert trace["trace_id"] == "trace-1"
    assert trace["input"] == ticket["input"] and trace["output"] == good_output
    assert "missing field: category" in trace["failed_checks"]
    assert trace["judge_reasoning"] == judge.comment
    assert trace["latency_ms"] == 1000 and trace["proposed_fix"]


def test_judge_structured_parse(ticket, good_output):
    client = MagicMock()
    parsed = pipeline.JudgeResult(key_points_covered=["сбой"], missing_points=["время"], factuality_score=0.8,
                                  completeness_score=0.6, reasoning="Пропущен срок")
    client.beta.chat.completions.parse.return_value.choices = [SimpleNamespace(message=SimpleNamespace(parsed=parsed))]
    client.beta.chat.completions.parse.return_value.usage = SimpleNamespace(prompt_tokens=100, completion_tokens=20, total_tokens=120)
    result = pipeline.llm_judge_factuality_evaluator(input=ticket["input"], output=good_output,
                                                      expected_output=ticket["expected_output"], openai_client=client)
    assert result.value == pytest.approx(0.7)
    assert result.metadata["missing_points"] == ["время"]
    kwargs = client.beta.chat.completions.parse.call_args.kwargs
    assert kwargs["model"] == OPENAI_MODEL
    assert kwargs["max_completion_tokens"] >= 512
    assert "temperature" not in kwargs and "max_tokens" not in kwargs


def test_pipeline_with_real_sdk_dataset_and_plot(tmp_path, good_output):
    from tools.local_langfuse_collector import local_collector
    from opentelemetry.sdk.trace import TracerProvider

    openai = MagicMock()
    openai.chat.completions.create.return_value = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=good_output["response_text"]))],
        usage=SimpleNamespace(prompt_tokens=100, completion_tokens=20, total_tokens=120))
    judge = pipeline.JudgeResult(key_points_covered=[], missing_points=[], factuality_score=1,
                                  completeness_score=1, reasoning="OK")
    openai.beta.chat.completions.parse.return_value = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(parsed=judge))],
        usage=SimpleNamespace(prompt_tokens=100, completion_tokens=20, total_tokens=120))
    with local_collector(tmp_path / "collector") as server:
        client = Langfuse(public_key="local-public-eval", secret_key="local-secret-eval",
                          base_url=server.url, tracer_provider=TracerProvider(), otel_compression="gzip")
        try:
            result = pipeline.run_task5_evaluation(client, openai)
            snapshot = server.state.snapshot()
            assert set(result["models"]) == set(MODELS)
            assert len(snapshot["dataset_items"]) == 8
            assert len(snapshot["dataset_runs"]) == 2
            assert len(snapshot["dataset_run_items"]) == 16
            assert len(snapshot["scores"]) == 2 * (8 * 3 + 4)
            assert openai.chat.completions.create.call_count == 16
            assert openai.beta.chat.completions.parse.call_count == 16
            for run in result["models"].values():
                assert len(run["items"]) == len(run["per_item_evaluations"]) == 8
                assert run["aggregate_metrics"]["pass_rate"] == 2 / 8
                assert len(run["closing_answers"]) == 3
            calls = openai.chat.completions.create.call_args_list
            assert [call.kwargs["model"] for call in calls].count(OPENAI_MODEL) == 8
            assert [call.kwargs["model"] for call in calls].count(OPENROUTER_MODEL) == 8
            assert all(call.kwargs["model"] == OPENAI_MODEL for call in
                       openai.beta.chat.completions.parse.call_args_list)
            path = tmp_path / "task5.png"
            plot_task5_evaluation(result, path)
            assert path.stat().st_size > 0
        finally:
            client.shutdown()
