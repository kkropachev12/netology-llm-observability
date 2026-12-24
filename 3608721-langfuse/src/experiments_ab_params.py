"""Randomized A/B prompt comparison and controlled generation-parameter sweeps."""

import math
import random
import re
from itertools import combinations
from statistics import mean, stdev
from uuid import uuid4

import numpy as np
from scipy import stats

from .config import OPENROUTER_MODEL, OPENAI_MODEL
from .experiments_basic import (
    BASELINE_TASKS,
    DEFAULT_PARAMS,
    DEFAULT_SYSTEM,
    SUPPORT_TASKS,
    compile_messages,
    generate_request,
    quality_components,
    register_prompt,
)


def _welch_error_df(a, b):
    if len(a) < 2 or len(b) < 2:
        raise ValueError("Welch's test requires at least two observations per sample")
    va = float(np.var(a, ddof=1)) / len(a)
    vb = float(np.var(b, ddof=1)) / len(b)
    error = math.sqrt(va + vb)
    if not error:
        return 0.0, math.inf
    df = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1))
    return error, df


def _same_constant_samples(a, b):
    return (
        len(a) > 0 and len(b) > 0
        and np.all(np.asarray(a) == a[0]) and np.all(np.asarray(b) == a[0])
    )


def welch_ttest(a, b):
    """Two-sided Welch test, returning (t statistic, p-value) for A minus B."""
    error, df = _welch_error_df(a, b)
    if _same_constant_samples(a, b):
        return 0.0, 1.0
    difference = float(np.mean(a) - np.mean(b))
    if not error:
        return (0.0, 1.0) if difference == 0 else (math.copysign(math.inf, difference), 0.0)
    statistic = difference / error
    p_value = float(2 * stats.t.sf(abs(statistic), df))
    return statistic, 1.0 if math.isnan(p_value) else p_value


def _mann_whitney_u(a, b):
    if _same_constant_samples(a, b):
        return len(a) * len(b) / 2, 1.0
    result = stats.mannwhitneyu(a, b, alternative="two-sided", method="auto")
    p_value = float(result.pvalue)
    return float(result.statistic), 1.0 if math.isnan(p_value) else p_value


def mann_whitney_u_pvalue(a, b):
    """Two-sided Mann–Whitney U p-value, with tie correction where applicable."""
    return _mann_whitney_u(a, b)[1]


def _jaccard_distance(first, second):
    a, b = (set(re.findall(r"\w+", text.casefold())) for text in (first, second))
    return 1 - len(a & b) / len(a | b) if a or b else 0.0


def jaccard_variability(texts):
    """Mean pairwise word-set Jaccard distance, ignoring case and punctuation."""
    distances = [_jaccard_distance(a, b) for a, b in combinations(texts, 2)]
    return mean(distances) if distances else 0.0


def latency_percentiles(latencies_ms):
    percentiles = (50, 90, 95)
    return dict(zip(
        (f"p{p}" for p in percentiles),
        map(float, np.percentile(latencies_ms, percentiles)),
    ))


AB_TASKS = BASELINE_TASKS + SUPPORT_TASKS + [
    ("billing", "Как выгрузить счета за последний квартал?", ("счёт", "платёж", "квартал")),
    ("access", "Как ограничить гостю доступ к отдельным папкам?", ("доступ", "папк", "роль")),
    ("delivery", "Как изменить адрес уже оформленного заказа?", ("адрес", "заказ", "достав")),
    ("product", "Как сравнить два тарифа для команды из десяти человек?", ("тариф", "команд", "стоимост")),
    ("integration", "Как избежать дублирования записей при повторном вызове API?", ("дублик", "идемпотент", "запрос")),
    ("integration", "Почему импорт иногда обрывается по таймауту?", ("таймаут", "импорт", "пакет")),
    ("analytics", "Как определить, какой рекламный канал окупается?", ("канал", "расход", "выручк")),
    ("ml", "Как измерить качество поиска по базе знаний?", ("поиск", "релевант", "метрик")),
    ("ml", "Что проверить при резком росте ошибок чат-бота?", ("ошиб", "лог", "запрос")),
    ("saas", "Как настроить резервное копирование рабочих данных?", ("копи", "резерв", "восстанов")),
    ("ecommerce", "Как проверить доступность товара в нескольких магазинах?", ("товар", "налич", "магазин")),
    ("saas", "Как отключить лишние уведомления ночью?", ("уведомлен", "режим", "настрой")),
    ("product", "Как измерить популярность новой функции?", ("функци", "метрик", "пользовател")),
    ("access", "Как поступить при истечении срока приглашения?", ("приглаш", "срок", "ссылк")),
    ("analytics", "Как объяснить руководителю рост оттока клиентов?", ("отток", "клиент", "причин")),
]

AB_PROMPTS = {
    "A": "Ответь кратко на русском. {{question}}",
    "B": (
        "Ты консультант по продуктам и технологиям. Ответь по-русски в 25–100 словах. "
        "Чек-лист ответа: кратко обозначь суть, дай 2–3 конкретных шага, "
        "укажи следующий шаг или ограничение. Используй понятные разделы, "
        "не выдумывай условия продукта.\nВопрос: {{question}}"
    ),
}


def build_task3_summary(records):
    variants = {}
    for label in ("A", "B"):
        group = [r for r in records if r["variant"] == label]
        ratings = [r["rating"] for r in group]
        latencies = [r["latency_ms"] for r in group]
        tokens = [r["tokens"] for r in group]
        variants[label] = {
            "prompt_name": group[0]["prompt_name"],
            "prompt_version": group[0]["prompt_version"],
            "count": len(group), "ratings": ratings,
            "latency_ms": latencies, "tokens": tokens,
            "mean_rating": mean(ratings), "rating_std": stdev(ratings),
            "mean_latency_ms": mean(latencies), "latency_std_ms": stdev(latencies),
            "mean_tokens": mean(tokens), "tokens_std": stdev(tokens),
            "cost_usd": sum(r["cost_usd"] for r in group),
        }
    a, b = (variants[label]["ratings"] for label in ("A", "B"))
    statistic, p_value = welch_ttest(a, b)
    difference = mean(a) - mean(b)
    error, df = _welch_error_df(a, b)
    margin = float(stats.t.ppf(0.975, df)) * error if error else 0.0
    winner = ("A" if difference > 0 else "B") if p_value < 0.05 else None
    u_statistic, u_p_value = _mann_whitney_u(a, b)
    return {
        "variants": variants, "records": records, "p_value": p_value,
        "welch_t_statistic": statistic if math.isfinite(statistic) else None,
        "mann_whitney_u_statistic": u_statistic,
        "mann_whitney_u_p_value": u_p_value,
        "mean_rating_difference_a_minus_b": difference,
        "ci95_rating_difference_a_minus_b": [difference - margin, difference + margin],
        "better_variant": winner,
        "conclusion": f"Variant {winner} has a higher rating" if winner else "No significant difference",
        "rating_method": "1 + 4 × mean of five binary rubric checks; a proxy for user rating",
        "significance_level": 0.05,
        "total_cost_usd": sum(r["cost_usd"] for r in records),
    }


def run_task3_ab_testing(
    langfuse_client, openai_client, n_requests=30, seed=42, model=OPENROUTER_MODEL,
) -> dict:
    if n_requests < 4:
        raise ValueError("At least four requests are needed for two samples of size >= 2")
    rng = random.Random(seed)
    session = f"task3-{uuid4().hex}"
    prompts = {
        variant: register_prompt(
            langfuse_client, f"lesson-3608721-v2/ab-{variant.lower()}", content, "text",
        )
        for variant, content in AB_PROMPTS.items()
    }
    # Random allocation without replacement keeps both groups equally sized.
    allocation = ["A"] * (n_requests // 2) + ["B"] * (n_requests // 2)
    if n_requests % 2:
        allocation.append(rng.choice(["A", "B"]))
    rng.shuffle(allocation)
    tasks = rng.sample(AB_TASKS, len(AB_TASKS))
    records = []
    for index, variant in enumerate(allocation):
        topic, question, keywords = tasks[index % len(tasks)]
        prompt = prompts[variant]
        record = generate_request(
            langfuse_client, openai_client, model=model, prompt=prompt,
            messages=compile_messages(prompt, question),
            request_id=f"ab-{index + 1:02}", user_id=f"ab-user-{index + 1:02}",
            session_id=session, tags=["ab_test", f"variant_{variant.lower()}"],
            trace_name="task3-ab-test",
            metadata={"task": "task3", "topic": topic, "question": question,
                      "variant": variant, "prompt_name": prompt.name,
                      "prompt_version": prompt.version},
        )
        components = quality_components(record["output"], keywords)
        rating = 1 + 4 * mean(components.values())
        record.update(rating=rating, quality_components=components)
        langfuse_client.create_score(
            trace_id=record["trace_id"], name="user_rating", value=rating,
            data_type="NUMERIC", comment="Deterministic five-component quality rubric",
            metadata=components,
        )
        records.append(record)
    langfuse_client.flush()
    return {**build_task3_summary(records), "seed": seed}


PARAM_PROMPTS = [
    "Предложи три идеи для приветственного письма нового пользователя приложения.",
    "Объясни команде, как сократить время ответа службы поддержки: предложи три шага.",
]
SYSTEM_PROMPTS = {
    "strict_concise": "Ты строгий консультант. Отвечай короткими пунктами, без вступлений.",
    "balanced_analyst": "Ты аналитик. Объясни причины, предложи конкретные действия и ограничения.",
    "creative_copywriter": "Ты креативный копирайтер. Предлагай оригинальные идеи и живые формулировки.",
}
LUNA_PARAMETER_NOTE = f"{OPENAI_MODEL}: default temperature and max_completion_tokens only"
SWEEPS = {
    "temperature": (0.2, 0.7, 1.0),
    "max_tokens": (80, 200, 350),
    "system_prompt": tuple(SYSTEM_PROMPTS),
}


def _sweep_parameters(sweep, value):
    params = dict(DEFAULT_PARAMS)
    system_name, system = "default", DEFAULT_SYSTEM
    if sweep == "system_prompt":
        system_name, system = value, SYSTEM_PROMPTS[value]
    else:
        params[sweep] = value
    return {**params, "system_prompt": system_name}, system


def build_task4_summary(records):
    baseline = [r for r in records if r["sweep"] == "temperature" and r["value"] == 0.2]
    baseline_by_prompt = {
        prompt_id: [r["output"] for r in baseline if r["prompt_id"] == prompt_id]
        for prompt_id in {r["prompt_id"] for r in baseline}
    }
    sweeps = {}
    for sweep, values in SWEEPS.items():
        entries = []
        for value in values:
            group = [r for r in records if r["sweep"] == sweep and r["value"] == value]
            latencies = [r["latency_ms"] for r in group]
            if sweep == "temperature":
                variability = mean(
                    jaccard_variability([r["output"] for r in group if r["prompt_id"] == prompt_id])
                    for prompt_id in baseline_by_prompt
                )
                metric = "within-prompt pairwise Jaccard distance"
            else:
                # Single repetitions cannot measure repeatability; use a matched baseline.
                variability = mean(
                    _jaccard_distance(r["output"], reference)
                    for r in group for reference in baseline_by_prompt[r["prompt_id"]]
                )
                metric = "same-prompt Jaccard distance from baseline responses"
            truncated = sum(r["finish_reason"] == "length" for r in group)
            entries.append({
                "value": value, "parameters": group[0]["parameters"],
                "count": len(group), "variability": variability,
                "variability_method": metric,
                "latency_ms": latencies, "mean_latency_ms": mean(latencies),
                "latency_percentiles": latency_percentiles(latencies),
                "mean_length_words": mean(r["length_words"] for r in group),
                "mean_length_chars": mean(r["length_chars"] for r in group),
                "mean_tokens": mean(r["tokens"] for r in group),
                "mean_output_tokens": mean(r["usage_details"]["output"] for r in group),
                "truncated_count": truncated, "truncation_rate": truncated / len(group),
                "cost_usd": sum(r["cost_usd"] for r in group),
            })
        sweeps[sweep] = entries
    temperature = sweeps["temperature"]
    fastest = min(
        (entry for entries in sweeps.values() for entry in entries),
        key=lambda entry: entry["latency_percentiles"]["p50"],
    )
    return {
        "baseline": temperature[0], "sweeps": sweeps, "records": records,
        "latency_percentiles": latency_percentiles([r["latency_ms"] for r in records]),
        "best_params": {
            "stability": min(temperature, key=lambda e: e["variability"])["parameters"],
            "creativity": max(temperature, key=lambda e: e["variability"])["parameters"],
            "min_latency": fastest["parameters"],
        },
        "selection_method": {
            "stability": "lowest within-prompt lexical variability",
            "creativity": "highest within-prompt lexical variability (proxy)",
            "min_latency": "lowest median latency across tested settings",
        },
        "total_cost_usd": sum(r["cost_usd"] for r in records),
    }


def run_task4_param_experiments(langfuse_client, openai_client, model=OPENROUTER_MODEL) -> dict:
    session = f"task4-{uuid4().hex}"
    records = []
    for sweep, values in SWEEPS.items():
        repeats = 3 if sweep == "temperature" else 1
        for value in values:
            parameters, system = _sweep_parameters(sweep, value)
            params = {key: parameters[key] for key in DEFAULT_PARAMS}
            for index, question in enumerate(PARAM_PROMPTS, 1):
                for repeat in range(1, repeats + 1):
                    record = generate_request(
                        langfuse_client, openai_client, model=model, params=params,
                        messages=[{"role": "system", "content": system},
                                  {"role": "user", "content": question}],
                        request_id=f"param-{len(records) + 1:02}",
                        user_id=f"param-user-{index}", session_id=session,
                        tags=["param_experiment", sweep], trace_name="task4-parameters",
                        metadata={"task": "task4", "sweep": sweep, "value": value,
                                  "prompt_id": index, "repeat": repeat, **parameters,
                                  "system_prompt_text": system, "question": question,
                                  "model_parameter_note": LUNA_PARAMETER_NOTE},
                    )
                    record["parameters"]["system_prompt"] = parameters["system_prompt"]
                    records.append(record)
    langfuse_client.flush()
    return {**build_task4_summary(records), "model": model,
            "model_parameter_note": LUNA_PARAMETER_NOTE}
