"""Basic Langfuse tracing and controlled prompt-version comparisons."""

import re
from statistics import mean, median, pstdev
from time import perf_counter
from uuid import uuid4

import numpy as np
from langfuse import observe, propagate_attributes

from .config import MODEL, MODELS, estimate_cost, model_parameters

# Each task includes topic-specific terms for the inexpensive relevance rubric.
BASELINE_TASKS = [
    ("ecommerce", "Как выбрать размер обуви при покупке онлайн?", ("размер", "стоп", "таблиц")),
    ("ecommerce", "Как оформить возврат товара из интернет-магазина?", ("возврат", "заказ", "товар")),
    ("saas", "Как пригласить коллегу в рабочее пространство SaaS?", ("приглаш", "роль", "доступ")),
    ("saas", "Что проверить, если не приходит уведомление из сервиса?", ("уведомлен", "настрой", "спам")),
    ("ml", "Объясни разницу между классификацией и регрессией.", ("класс", "числ", "регресс")),
    ("ml", "Как выявить переобучение модели на табличных данных?", ("валидац", "обучен", "выборк")),
    ("analytics", "Как рассчитать конверсию посетителей в покупателей?", ("конверси", "посетител", "покуп")),
    ("analytics", "Как организовать ежедневный отчёт по продажам?", ("отчёт", "продаж", "данн")),
    ("integration", "Что проверить, если вебхук возвращает ошибку 401?", ("токен", "авторизац", "ключ")),
    ("product", "Как собрать обратную связь после запуска новой функции?", ("опрос", "пользовател", "отзыв")),
]

SUPPORT_TASKS = [
    ("billing", "Списалась двойная оплата подписки. Что делать?", ("платёж", "оплат", "списан")),
    ("delivery", "Заказ ещё не пришёл, хотя срок доставки прошёл.", ("заказ", "достав", "трек")),
    ("access", "Не получается войти после смены телефона.", ("вход", "доступ", "аккаунт", "телефон")),
    ("integration", "Импорт CSV останавливается с ошибкой формата.", ("csv", "формат", "файл", "кодиров")),
    ("product", "Как перенести проекты в новый рабочий аккаунт?", ("проект", "аккаунт", "перенос")),
]

DEFAULT_SYSTEM = "Ты русскоязычный помощник. Отвечай по существу и ясно."
DEFAULT_PARAMS = {"temperature": 0.2, "max_tokens": 220}


def generate_request(
    langfuse_client, openai_client, *, model, messages, request_id, session_id,
    user_id, tags, metadata, trace_name, params=None, prompt=None,
):
    """Record one traced workflow with a child OpenAI generation."""
    params = model_parameters(model, **{**DEFAULT_PARAMS, **(params or {})})
    metadata = {"request_id": request_id, **metadata}
    if "extra_body" in params:
        metadata["reasoning_enabled"] = params["extra_body"]["reasoning"]["enabled"]

    @observe(name=trace_name, capture_input=False, capture_output=False)
    def workflow():
        with propagate_attributes(
            user_id=user_id, session_id=session_id, tags=tags, metadata=metadata,
            trace_name=trace_name,
        ):
            langfuse_client.update_current_span(input=messages)
            root_id = langfuse_client.get_current_observation_id()
            with langfuse_client.start_as_current_observation(
                name="openai-chat-completion", as_type="generation",
                input=messages, model=model, model_parameters={k: v for k, v in params.items() if k != "extra_body"},
                metadata=metadata, prompt=prompt,
            ) as generation:
                start = perf_counter()
                response = openai_client.chat.completions.create(
                    model=model, messages=messages, **params,
                )
                latency_ms = (perf_counter() - start) * 1000
                choice = response.choices[0]
                output = choice.message.content or ""
                usage = response.usage
                usage_details = {
                    "input": usage.prompt_tokens,
                    "output": usage.completion_tokens,
                    "total": usage.total_tokens,
                }
                cost_usd = estimate_cost(usage.prompt_tokens, usage.completion_tokens, model)
                generation.update(
                    output=output, usage_details=usage_details,
                    cost_details={
                        "input": estimate_cost(usage.prompt_tokens, 0, model),
                        "output": estimate_cost(0, usage.completion_tokens, model),
                        "total": cost_usd,
                    },
                    metadata={**metadata, "latency_ms": latency_ms, "cost_usd": cost_usd,
                              "finish_reason": choice.finish_reason},
                )
                record = {
                    "request_id": request_id, "trace_id": generation.trace_id,
                    "root_span_id": root_id, "generation_id": generation.id,
                    "user_id": user_id, "session_id": session_id, "tags": tags,
                    "model": model, "input": messages, "output": output,
                    "latency_ms": latency_ms, "tokens": usage_details["total"],
                    "usage_details": usage_details, "cost_usd": cost_usd,
                    "length_chars": len(output), "length_words": len(output.split()),
                    "finish_reason": choice.finish_reason, "parameters": params,
                    **metadata,
                }
            langfuse_client.update_current_span(output=output)
            return record

    # Route @observe to the same SDK project as the supplied client.
    return workflow(langfuse_public_key=langfuse_client._resources.public_key)


def register_prompt(langfuse_client, name, content, prompt_type):
    """Register and fetch the exact server-assigned version, including on reruns."""
    created = langfuse_client.create_prompt(name=name, prompt=content, type=prompt_type)
    return langfuse_client.get_prompt(
        name, version=created.version, type=prompt_type, cache_ttl_seconds=0,
    )


def compile_messages(prompt, question):
    compiled = prompt.compile(question=question)
    if isinstance(compiled, str):
        return [{"role": "user", "content": compiled}]
    return list(compiled)


def quality_components(text, keywords):
    """Five transparent binary checks, all weighted equally.

    The rubric estimates relevance, Russian-language clarity, brevity,
    organization, and actionable content. It is a proxy for response quality.
    """
    normalized = text.casefold()
    words = re.findall(r"[^\W\d_]+", normalized)
    cyrillic_words = sum(bool(re.search(r"[а-яё]", word)) for word in words)
    action = re.search(
        r"\b(проверь|провер|открой|перейд|укаж|выбер|сравн|обрат|сохран|"
        r"уточн|настрой|использ|рассчит|раздел|собер|добав|созда|запрос|"
        r"нужно|можно|рекоменду|сдела|повтор)", normalized,
    )
    sections = [line for line in text.splitlines() if line.strip()]
    return {
        "relevance": int(any(keyword in normalized for keyword in keywords)),
        "russian_language": int(bool(words) and cyrillic_words / len(words) >= 0.5),
        "length_adherence": int(25 <= len(text.split()) <= 100),
        "structure": int(len(sections) >= 3 or len(re.findall(r"[.!?](?:\s|$)", text)) >= 3),
        "actionability": int(bool(action)),
    }


def build_task1_summary(records):
    latencies = [r["latency_ms"] for r in records]
    return {
        "requests": records,
        "request_count": len(records),
        "mean_latency_ms": mean(latencies),
        "median_latency_ms": median(latencies),
        "p95_latency_ms": float(np.percentile(latencies, 95)),
        "total_tokens": sum(r["tokens"] for r in records),
        "mean_tokens": mean(r["tokens"] for r in records),
        "total_cost_usd": sum(r["cost_usd"] for r in records),
        "span_structure": {
            "traces": len({r["trace_id"] for r in records}),
            "root_spans": len({r["root_span_id"] for r in records}),
            "generation_spans": len({r["generation_id"] for r in records}),
            "spans_per_request": 2,
        },
    }


def run_task1_basic_tracing(langfuse_client, openai_client) -> dict:
    session = f"task1-{uuid4().hex}"
    records = []
    for model in MODELS:
        for index, (topic, question, _) in enumerate(BASELINE_TASKS, 1):
            records.append(generate_request(
                langfuse_client, openai_client, model=model,
                messages=[{"role": "system", "content": DEFAULT_SYSTEM},
                          {"role": "user", "content": question}],
                request_id=f"req-{index:02}", user_id=f"user-{topic}",
                session_id=f"{session}-{topic}", trace_name="task1-basic-tracing",
                tags=["test", "baseline", "experiment1", topic],
                metadata={"task": "task1", "topic": topic, "question": question},
            ))
    langfuse_client.flush()
    summary = build_task1_summary(records)
    summary["models"] = {model: {k: v for k, v in build_task1_summary(
        [r for r in records if r["model"] == model]).items() if k != "requests"}
        for model in MODELS}
    return summary


PROMPT_VERSIONS = [
    ("text", "Ответь на обращение клиента: {{question}}"),
    ("text", "Ты специалист службы поддержки. Ответь на русском в деловом тоне, "
             "по разделам «Суть», «Действия», «Следующий шаг». Дай конкретные "
             "шаги, не обещай непроверенных сроков. 25–100 слов.\n"
             "Обращение: {{question}}"),
    ("chat", [
        {"role": "system", "content": (
            "Ты специалист продуктовой поддержки. Пиши на русском в спокойном "
            "деловом тоне. Используй три коротких раздела: «Суть» — признай "
            "проблему; «Действия» — 2–3 проверяемых шага; «Следующий шаг» — "
            "что делать, если проблема сохраняется. Соблюдай 25–100 слов. "
            "Не выдумывай правила сервиса и сроки, уточняй недостающие сведения."
        )},
        {"role": "user", "content": "{{question}}"},
    ]),
]


def build_task2_summary(records):
    versions = {}
    for label in ("v1", "v2", "v3"):
        group = [r for r in records if r["version"] == label]
        qualities = [r["quality"] for r in group]
        lengths = [r["length_words"] for r in group]
        versions[label] = {
            "prompt_name": group[0]["prompt_name"],
            "prompt_version": group[0]["prompt_version"],
            "prompt_type": group[0]["prompt_type"],
            "count": len(group),
            "quality": mean(qualities),
            "length": mean(lengths),
            "length_chars": mean(r["length_chars"] for r in group),
            "latency_ms": mean(r["latency_ms"] for r in group),
            "tokens": mean(r["tokens"] for r in group),
            "quality_std": pstdev(qualities),
            "length_std": pstdev(lengths),
            "length_chars_std": pstdev(r["length_chars"] for r in group),
            "cost_usd": sum(r["cost_usd"] for r in group),
        }
    return {
        "versions": versions, "records": records, "length_unit": "words",
        "quality_method": "mean of five binary rubric checks (0–1)",
        "total_cost_usd": sum(r["cost_usd"] for r in records),
    }


def run_task2_prompt_versioning(langfuse_client, openai_client, model=MODEL) -> dict:
    session = f"task2-{uuid4().hex}"
    prompts = [
        register_prompt(langfuse_client,
                        "lesson-3608721-v2/support-chat" if kind == "chat"
                        else "lesson-3608721-v2/support", content, kind)
        for kind, content in PROMPT_VERSIONS
    ]
    records = []
    for index, (topic, question, keywords) in enumerate(SUPPORT_TASKS, 1):
        for number, prompt in enumerate(prompts, 1):
            label = f"v{number}"
            record = generate_request(
                langfuse_client, openai_client, model=model, prompt=prompt,
                messages=compile_messages(prompt, question),
                request_id=f"{label}-{index:02}", user_id=f"support-{index:02}",
                session_id=session, trace_name="task2-prompt-versioning",
                tags=["prompt_versioning", label],
                metadata={"task": "task2", "topic": topic, "question": question,
                          "version": label, "prompt_name": prompt.name,
                          "prompt_version": prompt.version,
                          "prompt_type": PROMPT_VERSIONS[number - 1][0]},
            )
            components = quality_components(record["output"], keywords)
            record.update(quality_components=components, quality=mean(components.values()))
            records.append(record)
    langfuse_client.flush()
    return build_task2_summary(records)
