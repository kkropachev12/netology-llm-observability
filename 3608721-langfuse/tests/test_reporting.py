import importlib.util
import json
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("reporting", ROOT / "src" / "reporting.py")
reporting = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(reporting)


@pytest.fixture
def summaries():
    return {
        "task1": {"requests": [{"request_id": f"req-{i}", "latency_ms": 100 + i * 12,
                                "tokens": 200 + i * 9, "model": model, "cost_usd": 0.00001}
                                for model in ("gpt-6-luna", "deepseek/deepseek-v4.1-flash-1214")
                                for i in range(1, 11)]},
        "task2": {"versions": {
            "v1": {"quality": 0.5, "length": 40, "latency_ms": 110, "tokens": 80, "cost_usd": 0.00002},
            "v2": {"quality": 0.7, "length": 50, "latency_ms": 120, "tokens": 90, "cost_usd": 0.00003},
            "v3": {"quality": 0.9, "length": 60, "latency_ms": 130, "tokens": 100, "cost_usd": 0.00004},
        }},
        "task3": {"variants": {
            "A": {"ratings": [2, 3, 4], "latency_ms": [100, 120, 140], "tokens": [80, 90, 100]},
            "B": {"ratings": [3, 4, 5], "latency_ms": [110, 130, 150], "tokens": [90, 100, 110]},
        }, "p_value": 0.043},
        "task4": {"sweeps": {
            "temperature": [{"value": 0.1, "variability": 0.1, "latency_ms": [100, 120, 130]},
                            {"value": 0.9, "variability": 0.8, "latency_ms": [110, 140, 150]}],
            "max_tokens": [{"value": 100, "variability": 0.2, "latency_ms": [90, 100, 110]},
                           {"value": 200, "variability": 0.3, "latency_ms": [150, 160, 180]}],
            "system_prompt": [{"value": "краткий", "variability": 0.2, "latency_ms": [90, 110]},
                              {"value": "подробный", "variability": 0.4, "latency_ms": [120, 140]}],
        }},
        "task5": {"dataset_name": "test", "models": {model: {"items": [
            {"id": "ticket-01", "format_score": 1.0, "satisfaction_score": 0.8,
             "judge_score": 0.9, "passed": True},
            {"id": "ticket-02", "format_score": 0.5, "satisfaction_score": 0.3,
             "judge_score": 0.4, "passed": False},
        ], "aggregate_metrics": {"pass_rate": 0.5}}
        for model in ("gpt-6-luna", "deepseek/deepseek-v4.1-flash-1214")}},
    }


def test_dataset_schema():
    items = json.loads((ROOT / "data" / "support_triage_dataset.json").read_text(encoding="utf-8"))
    assert len(items) == 8
    assert len({item["id"] for item in items}) == 8
    assert len({item["input"]["ticket_id"] for item in items}) == 8
    assert len({item["input"]["message"] for item in items}) == 8
    assert sum(item["metadata"]["difficulty"] == "edge_case" for item in items) >= 2
    for item in items:
        assert set(item) == {"id", "input", "expected_output", "metadata"}
        assert isinstance(item["id"], str) and item["id"]
        ticket = item["input"]
        assert set(ticket) == {"ticket_id", "customer_tier", "channel", "message"}
        assert all(isinstance(ticket[key], str) and ticket[key] for key in ticket)
        assert ticket["customer_tier"] in {"starter", "pro", "enterprise"}
        expected = item["expected_output"]
        assert set(expected) == {"priority", "category", "key_points"}
        assert expected["priority"] in {"P1", "P2", "P3"}
        assert expected["category"] in {"billing", "bug", "access", "integration", "feature"}
        assert isinstance(expected["key_points"], list) and 2 <= len(expected["key_points"]) <= 3
        assert all(isinstance(point, str) and point for point in expected["key_points"])
        metadata = item["metadata"]
        assert set(metadata) == {"required_fields", "max_words", "forbidden_claims",
                                 "requires_escalation", "difficulty"}
        assert metadata["required_fields"] == ["priority", "category", "next_step", "eta_note"]
        assert type(metadata["max_words"]) is int and metadata["max_words"] > 0
        assert isinstance(metadata["forbidden_claims"], list) and metadata["forbidden_claims"]
        assert all(isinstance(claim, str) and claim for claim in metadata["forbidden_claims"])
        assert type(metadata["requires_escalation"]) is bool
        assert metadata["difficulty"] in {"standard", "edge_case"}


@pytest.mark.parametrize("task,plot", [
    ("task1", reporting.plot_task1_tracing),
    ("task2", reporting.plot_task2_prompt_versions),
    ("task3", reporting.plot_task3_ab_test),
    ("task4", reporting.plot_task4_params),
    ("task5", reporting.plot_task5_evaluation),
])
def test_plots_generate_png(task, plot, summaries, tmp_path):
    path = tmp_path / f"{task}.png"
    plot(summaries[task], path)
    assert path.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    assert path.stat().st_size > 1000
    assert not reporting.plt.get_fignums()


def test_dashboard_embeds_relative_charts_and_escapes_results(summaries, tmp_path):
    charts = tmp_path / "charts"
    charts.mkdir()
    images = {key: charts / f"{key}.png" for key in summaries}
    for path in images.values():
        path.write_bytes(b"chart")
    summaries["task1"]["note"] = '<script>alert("test")</script>'
    output = tmp_path / "report.html"
    reporting.generate_html_dashboard(summaries, images, output)
    html = output.read_text(encoding="utf-8")
    assert len(html) > 1000
    assert html.count("<section>") == 5
    assert html.count("<table>") == 5
    assert "Доля прошедших" in html and "50.0%" in html
    assert "p-value" in html and "0.043" in html
    assert "p90, мс" in html and "LLM-судья" in html
    for key in summaries:
        assert f'src="charts/{key}.png"' in html
    assert "&lt;script&gt;" in html
    assert '<script>alert("test")</script>' not in html
