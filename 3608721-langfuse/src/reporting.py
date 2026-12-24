"""Графики и HTML-отчёт для результатов пяти заданий.

Формат сводок (все числовые значения передаются как числа):

* task1: {"requests": [{"request_id", "model", "latency_ms", "tokens", "cost_usd"}, ...]}
* task2: {"versions": {"v1": {"quality", "length", "latency_ms", "tokens"}, ...}}
* task3: {"variants": {"A": {"ratings": [...], "latency_ms": [...],
  "tokens": [...]}, "B": {...}}, "p_value": float}
* task4: {"sweeps": {"temperature": [{"value", "variability",
  "latency_ms": [числа...]}, ...], "max_tokens": [...], "system_prompt": [...]}}
* task5: {"models": {model: {"items": [{"id", "format_score", "satisfaction_score",
  "judge_score", "passed"}, ...]}}}; оценки и доля прошедших задаются от 0 до 1.

Генератор HTML принимает результаты и пути изображений с ключами task1 … task5.
Относительные пути к изображениям интерпретируются относительно текущего каталога.
"""

from html import escape
import json
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({"font.family": "DejaVu Sans", "figure.dpi": 150, "savefig.dpi": 150})


def _save(fig, out_path):
    try:
        fig.tight_layout()
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
    finally:
        plt.close(fig)


def plot_task1_tracing(task1_summary, out_path):
    """Задержка, токены и стоимость каждого запроса по моделям."""
    requests = task1_summary["requests"]
    labels = list(dict.fromkeys(item["request_id"] for item in requests))
    models = list(dict.fromkeys(item["model"] for item in requests))
    positions = np.arange(len(labels))
    width = 0.8 / len(models)
    fig, axes = plt.subplots(3, 1, figsize=(12, 9), sharex=True)
    for index, model in enumerate(models):
        by_id = {item["request_id"]: item for item in requests if item["model"] == model}
        for ax, (metric, title) in zip(axes, [
            ("latency_ms", "Задержка, мс"), ("tokens", "Токены"), ("cost_usd", "Стоимость, USD"),
        ]):
            ax.bar(positions + (index - (len(models) - 1) / 2) * width,
                   [by_id[label][metric] for label in labels], width=width, label=model)
            ax.set_ylabel(title)
    axes[0].legend()
    axes[-1].set(xticks=positions, xticklabels=labels)
    fig.suptitle("Трассировка: сравнение моделей на одинаковых запросах")
    _save(fig, out_path)


def plot_task2_prompt_versions(task2_summary, out_path):
    """Сравнение качества, длины ответа, задержки и токенов по версиям."""
    versions = task2_summary["versions"]
    labels = list(versions)
    metrics = [("quality", "Качество"), ("length", "Длина ответа"),
               ("latency_ms", "Задержка, мс"), ("tokens", "Токены"),
               ("cost_usd", "Стоимость, USD")]
    fig, axes = plt.subplots(2, 3, figsize=(12, 6))
    for ax, (key, title) in zip(axes.flat, metrics):
        ax.bar(labels, [versions[label][key] for label in labels], color="#4c78a8")
        ax.set_title(title)
        ax.set_ylim(bottom=0)
    axes.flat[-1].axis("off")
    fig.suptitle("Сравнение версий промпта")
    _save(fig, out_path)


def plot_task3_ab_test(task3_summary, out_path):
    """Распределения оценок, задержек и токенов в A/B-тесте."""
    variants = task3_summary["variants"]
    labels = list(variants)
    fig, axes = plt.subplots(1, 3, figsize=(10, 4))
    for ax, (key, title) in zip(axes, [("ratings", "Оценки"),
                                       ("latency_ms", "Задержка, мс"),
                                       ("tokens", "Токены")]):
        ax.boxplot([variants[label][key] for label in labels], tick_labels=labels,
                   showmeans=True)
        ax.set_title(title)
        ax.set_xlabel("Вариант")
    p_value = task3_summary["p_value"]
    fig.suptitle(f"A/B-тест: p = {p_value:.4g}")
    _save(fig, out_path)


def plot_task4_params(task4_summary, out_path):
    """Вариативность и перцентили задержки при изменении параметров."""
    sweeps = task4_summary["sweeps"]
    fig, axes = plt.subplots(3, 2, figsize=(11, 10))
    for row, (key, title) in enumerate([("temperature", "Температура"),
                                         ("max_tokens", "Максимум токенов"),
                                         ("system_prompt", "Системный промпт")]):
        entries = sweeps[key]
        labels = [str(entry["value"]) for entry in entries]
        positions = np.arange(len(entries))
        axes[row, 0].bar(positions, [entry["variability"] for entry in entries],
                         color="#4c78a8")
        axes[row, 0].set(title=f"{title}: вариативность", ylabel="Вариативность",
                         xticks=positions, xticklabels=labels)
        percentiles = np.array([np.percentile(entry["latency_ms"], [50, 90, 95])
                                for entry in entries])
        for index, percentile in enumerate((50, 90, 95)):
            axes[row, 1].plot(positions, percentiles[:, index], marker="o",
                              label=f"p{percentile}")
        axes[row, 1].set(title=f"{title}: задержка", ylabel="Задержка, мс",
                         xticks=positions, xticklabels=labels)
        axes[row, 1].legend()
        for ax in axes[row]:
            ax.tick_params(axis="x", rotation=25)
    fig.suptitle("Влияние параметров генерации")
    _save(fig, out_path)


def plot_task5_evaluation(task5_summary, out_path):
    """Сравнение результатов двух запусков одного датасета."""
    runs = task5_summary["models"]
    models = list(runs)
    items = runs[models[0]]["items"]
    labels = [item["id"].removeprefix(task5_summary["dataset_name"] + "-") for item in items]
    positions = np.arange(len(items))
    fig, axes = plt.subplots(2, 2, figsize=(13, 8))
    width = 0.8 / len(models)
    for index, (model, run) in enumerate(runs.items()):
        by_id = {item["id"]: item for item in run["items"]}
        for ax, (metric, title) in zip(axes.flat, [
            ("format_score", "Формат"), ("satisfaction_score", "Прокси удовлетворённости"),
            ("judge_score", "LLM-судья"), ("passed", "Прошёл проверку"),
        ]):
            ax.bar(positions + (index - (len(models) - 1) / 2) * width,
                   [by_id[item["id"]][metric] for item in items], width=width, label=model)
            ax.set(xticks=positions, xticklabels=labels, ylim=(0, 1.05), title=title)
            ax.tick_params(axis="x", rotation=35)
    axes[0, 0].legend(fontsize=8)
    rates = " | ".join(f"{model}: {run['aggregate_metrics']['pass_rate']:.0%}" for model, run in runs.items())
    fig.suptitle("Оценка датасета: доля прошедших\n" + rates)
    _save(fig, out_path)


def _summary_table(key, result):
    if key == "task1":
        headers = ["Запрос", "Модель", "Задержка, мс", "Токены", "Стоимость, USD"]
        rows = [[r["request_id"], r["model"], r["latency_ms"], r["tokens"], r["cost_usd"]] for r in result["requests"]]
    elif key == "task2":
        headers = ["Версия", "Качество", "Длина", "Задержка, мс", "Токены"]
        rows = [[name, v["quality"], v["length"], v["latency_ms"], v["tokens"]]
                for name, v in result["versions"].items()]
    elif key == "task3":
        headers = ["Вариант", "Средняя оценка", "Средняя задержка, мс", "Среднее число токенов", "p-value"]
        rows = [[name, f'{np.mean(v["ratings"]):.2f}', f'{np.mean(v["latency_ms"]):.2f}',
                 f'{np.mean(v["tokens"]):.2f}', f'{result["p_value"]:.4g}']
                for name, v in result["variants"].items()]
    elif key == "task4":
        headers = ["Параметр", "Значение", "Вариативность", "p50, мс", "p90, мс", "p95, мс"]
        rows = [[name, entry["value"], entry["variability"],
                 *(f"{p:.1f}" for p in np.percentile(entry["latency_ms"], [50, 90, 95]))]
                for name, entries in result["sweeps"].items() for entry in entries]
    else:
        headers = ["Модель", "Пример", "Формат", "Прокси удовлетворённости", "LLM-судья", "Пройден"]
        rows = []
        for model, run in result["models"].items():
            rows.extend([model, item["id"], item["format_score"], item["satisfaction_score"],
                         item["judge_score"], "Да" if item["passed"] else "Нет"] for item in run["items"])
            rows.append([model, "Доля прошедших", "", "", "", f"{run['aggregate_metrics']['pass_rate']:.1%}"])
    head = "".join(f"<th>{escape(str(value))}</th>" for value in headers)
    body = "".join("<tr>" + "".join(f"<td>{escape(str(value))}</td>" for value in row) + "</tr>"
                   for row in rows)
    return f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"


def generate_html_dashboard(all_results, image_paths, out_path):
    """Создать автономный HTML с таблицами и относительными ссылками на графики."""
    output = Path(out_path)
    titles = {"task1": "Трассировка", "task2": "Версии промпта",
              "task3": "A/B-тест", "task4": "Параметры генерации",
              "task5": "Оценка датасета"}
    sections = []
    for key, title in titles.items():
        result = all_results[key]
        image_path = os.path.relpath(Path(image_paths[key]).resolve(), output.parent.resolve())
        raw = escape(json.dumps(result, ensure_ascii=False, indent=2))
        sections.append(
            f'<section><h2>{escape(title)}</h2><img src="{escape(image_path, quote=True)}" '
            f'alt="{escape(title, quote=True)}">{_summary_table(key, result)}'
            f'<details><summary>Исходные данные</summary><pre>{raw}</pre></details></section>'
        )
    html = """<!doctype html>
<html lang="ru"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Отчёт Langfuse</title><style>
body{font:16px/1.5 DejaVu Sans,Arial,sans-serif;color:#1f2937;background:#f5f7fa;margin:0}
main{max-width:1100px;margin:auto;padding:24px}section{background:white;margin:24px 0;padding:20px;border-radius:8px}
img{display:block;max-width:100%;height:auto;margin:0 auto 20px}table{border-collapse:collapse;width:100%}
th,td{border:1px solid #d7dfe8;padding:8px;text-align:left;vertical-align:top}th{background:#f5f7fa}details{margin-top:12px}
pre{font:inherit;white-space:pre-wrap;overflow-wrap:anywhere;margin:0}
</style></head><body><main><h1>Отчёт Langfuse</h1>""" + "\n".join(sections) + "</main></body></html>"
    output.write_text(html, encoding="utf-8")
