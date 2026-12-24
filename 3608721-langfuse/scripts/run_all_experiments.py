#!/usr/bin/env python3
"""Запустить пять экспериментов в Langfuse и сохранить измерения."""

import argparse
import json
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from opentelemetry.sdk.trace import TracerProvider  # noqa: E402

from src.config import (  # noqa: E402
    BUDGET_USD, MODELS, get_langfuse_client, get_langfuse_host, get_openai_client, load_env,
)
from src.eval_pipeline import run_task5_evaluation  # noqa: E402
from src.experiments_ab_params import run_task3_ab_testing, run_task4_param_experiments  # noqa: E402
from src.experiments_basic import run_task1_basic_tracing, run_task2_prompt_versioning  # noqa: E402
from src.langfuse_export import credential_values, export_snapshots, public_api_client, redact, verify_readback  # noqa: E402
from src.model_client import MeteredOpenAI  # noqa: E402
from src.reporting import (  # noqa: E402
    plot_task1_tracing,
    plot_task2_prompt_versions,
    plot_task3_ab_test,
    plot_task4_params,
    plot_task5_evaluation,
)

PLOTS = (plot_task1_tracing, plot_task2_prompt_versions, plot_task3_ab_test,
         plot_task4_params, plot_task5_evaluation)
TASKS = (run_task1_basic_tracing, run_task2_prompt_versioning, run_task3_ab_testing,
         run_task4_param_experiments, run_task5_evaluation)


class ExperimentRunner:
    def __init__(self, artifacts_dir, offline_collector=False):
        self.artifacts = Path(artifacts_dir).resolve()
        self.artifacts.mkdir(parents=True, exist_ok=True)
        self.offline_collector = offline_collector
        self.collector = None
        self.langfuse = None
        self.api = None
        self.openai = None
        self.results = {}

    def start(self):
        load_env()
        try:
            if self.offline_collector:
                from tools.local_langfuse_collector import local_collector

                self.collector = local_collector(self.artifacts / "collector_export")
                server = self.collector.__enter__()
                self.langfuse = get_langfuse_client(
                    public_key="local-public", secret_key="local-secret", base_url=server.url,
                    tracer_provider=TracerProvider(), otel_compression="gzip")
            else:
                host = get_langfuse_host()
                self.api = public_api_client(host)
                if self.api.get("/api/public/health").status_code != 200:
                    raise RuntimeError("Langfuse health check failed")
                self.langfuse = get_langfuse_client(base_url=host, tracing_enabled=True, public_api=self.api)
            if not self.langfuse.auth_check():
                raise RuntimeError("Langfuse auth_check failed")
            self.openai = MeteredOpenAI({model: get_openai_client(model) for model in MODELS})
            return self
        except Exception:
            self.close()
            raise RuntimeError("Experiment setup failed: verify Langfuse health and credentials, "
                               "and both LLM provider keys") from None

    def run(self, number):
        key = f"task{number}"
        self.openai.stage = key
        try:
            self.results[key] = TASKS[number - 1](self.langfuse, self.openai)
            if not self.offline_collector:
                self.langfuse.publish_scores()
            return self.results[key]
        except BaseException:
            self.close()
            raise

    def finish(self):
        if set(self.results) != {f"task{i}" for i in range(1, 6)}:
            raise RuntimeError("All five experiments must finish before exporting")
        self.langfuse.flush()
        self.results["model_usage"] = self.openai.usage
        self.results["total_cost_usd"] = self.openai.total_cost_usd
        self.results["unconfirmed_cost_usd"] = self.openai.unconfirmed_cost_usd
        self.results["budget_usd"] = BUDGET_USD
        chart_dir = self.artifacts / "charts"
        chart_dir.mkdir(parents=True, exist_ok=True)
        paths = {}
        for number, plot in enumerate(PLOTS, 1):
            key = f"task{number}"
            paths[key] = chart_dir / f"{key}.png"
            plot(self.results[key], paths[key])
        self.save_results()
        if not self.offline_collector:
            self.results["langfuse_readback"] = export_snapshots(
                self.api, self.artifacts / "langfuse_snapshots", self.results)
            self.save_results()
            verify_readback(self.results["langfuse_readback"])
        print(f"Готово: 5 заданий. Расход моделей: ${self.results['total_cost_usd']:.6f}")
        if "langfuse_readback" in self.results:
            proof = self.results["langfuse_readback"]
            print(f"Langfuse API: {proof['confirmed_trace_count']}/{proof['expected_trace_count']} трасс, "
                  f"{len(proof['confirmed_dataset_run_ids'])}/2 запусков датасета, "
                  f"{proof['experiment_score_count']}/{proof['expected_experiment_score_count']} оценок")
        return paths

    def save_results(self):
        (self.artifacts / "experiment_results.json").write_text(
            json.dumps(redact(self.results, credential_values()), ensure_ascii=False, indent=2,
                       allow_nan=False) + "\n", encoding="utf-8")

    def close(self):
        try:
            if self.langfuse:
                try:
                    self.langfuse.flush()
                finally:
                    self.langfuse.shutdown()
                    self.langfuse = None
        finally:
            if self.openai:
                openai, self.openai = self.openai, None
                openai.close()
            if self.api:
                self.api.close()
                self.api = None
            if self.collector:
                collector, self.collector = self.collector, None
                collector.__exit__(None, None, None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline-collector", action="store_true",
                        help="Use local test collector instead of the live Langfuse server")
    parser.add_argument("--artifacts-dir", type=Path, default=PROJECT / "artifacts")
    args = parser.parse_args()
    runner = ExperimentRunner(args.artifacts_dir, args.offline_collector)
    try:
        runner.start()
        for number in range(1, 6):
            print(f"Задание {number}/5", flush=True)
            runner.run(number)
        runner.finish()
    finally:
        runner.close()


if __name__ == "__main__":
    main()
