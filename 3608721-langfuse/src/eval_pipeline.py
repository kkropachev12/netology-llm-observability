"""Langfuse evaluation of Russian SaaS support triage responses."""

import json
import re
import time
from contextlib import nullcontext
from functools import partial
from uuid import uuid4
from pathlib import Path
from urllib.parse import quote, urlsplit

from langfuse import Evaluation
from pydantic import BaseModel, Field

from .config import MODELS, OPENAI_MODEL, estimate_cost, model_parameters
from .langfuse_v3 import V3Langfuse, post_object

DATASET_PATH = Path(__file__).resolve().parents[1] / "data/support_triage_dataset.json"
DATASET_NAME = "saas-support-triage-eval-v2"
PROMPT_NAME = "saas-support-triage-v2"
PROMPT = """Ты сотрудник поддержки SaaS. Разбери обращение и ответь по-русски.
Укажи отдельными строками: Приоритет (P1, P2 или P3), Категория,
Следующий шаг и Срок следующего обновления. Не обещай восстановление,
возврат или компенсацию без подтверждения. При массовом сбое эскалируй
инцидент дежурной команде. Соблюдай ограничения тикета, запрещённые фразы
не повторяй. Ответ должен быть кратким и содержательным.
Обращение: {{ticket}}"""
FIELDS = {
    "priority": r"приоритет|priority",
    "category": r"категори[яи]|category",
    "next_step": r"следующ(?:ий|ие) шаг(?:и)?|дальнейш(?:ий|ие) шаг(?:и)?|next[_ ]step",
    "eta_note": r"срок(?: следующего обновления)?|время(?: следующего обновления)?|eta(?:[_ ]note)?|обновление статуса",
}
METRICS = ("format_and_constraints", "implicit_user_satisfaction", "llm_judge")


class JudgeResult(BaseModel):
    key_points_covered: list[str]
    missing_points: list[str]
    factuality_score: float = Field(ge=0, le=1)
    completeness_score: float = Field(ge=0, le=1)
    reasoning: str


def _get(item, key, default=None):
    return item.get(key, default) if isinstance(item, dict) else getattr(item, key, default)


def _text(output):
    return (output or {}).get("response_text", "") if isinstance(output, dict) else str(output or "")


def _field_value(text, field):
    match = re.search(rf"(?im)^[ \t]*(?:[-*•][ \t]*)?(?:\*\*)?(?:{FIELDS[field]})(?:\*\*)?[ \t]*[:：—–-][ \t]*(.*)$", text)
    return match.group(1).strip() if match else ""


def _forbidden(text, metadata):
    return [claim for claim in metadata.get("forbidden_claims", []) if claim.casefold() in text.casefold()]


def _record_generation(generation, response, model, output):
    usage = response.usage
    if usage is None:
        raise RuntimeError("Provider did not return token usage")
    costs = {
        "input": estimate_cost(usage.prompt_tokens, 0, model),
        "output": estimate_cost(0, usage.completion_tokens, model),
        "total": estimate_cost(usage.prompt_tokens, usage.completion_tokens, model),
    }
    if generation is not None:
        generation.update(output=output, usage_details={"input": usage.prompt_tokens,
                          "output": usage.completion_tokens, "total": usage.total_tokens},
                          cost_details=costs)
    return usage, costs["total"]


def generate_triage_response(item, openai_client, prompt_template, model=OPENAI_MODEL,
                             langfuse_client=None):
    """Generate one response; latency covers only the generation request."""
    prompt = prompt_template.compile(ticket=json.dumps(
        {"input": _get(item, "input"), "constraints": _get(item, "metadata")}, ensure_ascii=False
    ))
    messages = [{"role": "user", "content": prompt}]
    params = model_parameters(model, temperature=0, max_tokens=350)
    context = langfuse_client.start_as_current_observation(
        name="triage-generation", as_type="generation", model=model, input=messages,
        model_parameters={k: v for k, v in params.items() if k != "extra_body"},
        prompt=prompt_template, metadata={"reasoning_enabled": False} if "extra_body" in params else None,
    ) if langfuse_client else nullcontext()
    with context as generation:
        start = time.perf_counter()
        response = openai_client.chat.completions.create(model=model, messages=messages, **params)
        latency = (time.perf_counter() - start) * 1000
        output = response.choices[0].message.content or ""
        usage, cost = _record_generation(generation, response, model, output)
    return {"response_text": output, "latency_ms": latency,
            "usage": {"input_tokens": usage.prompt_tokens, "output_tokens": usage.completion_tokens,
                      "total_tokens": usage.total_tokens},
            "cost_usd": cost, "model": model}


def format_and_constraints_evaluator(*, input, output, expected_output=None, metadata=None, **kwargs):
    metadata, expected_output = metadata or {}, expected_output or {}
    text = _text(output)
    checks = []
    for field in metadata.get("required_fields", []):
        checks.append((field in FIELDS and bool(_field_value(text, field)), f"missing field: {field}"))
    words = len(text.split())
    limit = metadata.get("max_words")
    checks.append((limit is None or words <= limit, f"max_words exceeded: {words} > {limit}"))
    forbidden = _forbidden(text, metadata)
    checks.append((not forbidden, f"forbidden claims: {', '.join(forbidden)}"))
    expected = str(expected_output.get("priority", "")).upper()
    priority = _field_value(text, "priority").upper()
    priorities = re.findall(r"\bP[123]\b", priority)
    checks.append((bool(expected) and priorities == [expected],
                   f"priority mismatch: expected {expected}, got {priority or 'missing'}"))
    failed = [message for passed, message in checks if not passed]
    score = sum(passed for passed, _ in checks) / len(checks)
    if forbidden or not checks[-1][0]:
        score = min(score, 0.5)
    return Evaluation(name=METRICS[0], value=score,
                      comment="; ".join(failed) if failed else "Все проверки пройдены",
                      metadata={"failed_checks": failed, "word_count": words})


def implicit_user_behavior_evaluator(*, input, output, expected_output=None, metadata=None, **kwargs):
    metadata = metadata or {}
    text = _text(output)
    next_step = _field_value(text, "next_step")
    eta = _field_value(text, "eta_note")
    actionable = bool(re.search(r"[\wа-яё]{4,}", next_step, re.I)) and len(next_step.split()) >= 2
    clear_eta = bool(re.search(r"\d|сегодня|завтра|час|минут|дн[яей]|today|tomorrow|hour|minute", eta, re.I))
    readiness = (int(actionable) + int(clear_eta)) / 2
    lines = [line for line in text.splitlines() if line.strip()]
    structured = sum(bool(re.match(r"\s*(?:[-*•]\s+|(?:\*\*)?(?:" + "|".join(FIELDS.values()) + r")(?:\*\*)?\s*[:：—–-])", line, re.I)) for line in lines)
    scannability = min(1.0, structured / 3) if len(lines) >= 2 else 0.0
    latency_ms = (output or {}).get("latency_ms") if isinstance(output, dict) else None
    latency = min(1.0, 2500 / max(2500, latency_ms)) if isinstance(latency_ms, (int, float)) and latency_ms >= 0 else 0.0
    escalation = bool(re.search(r"эскалир|escalat|дежурн|переда\w*[^.\n]{0,60}(?:команд|инженер|инцидент)|(?:команд|инженер)[^.\n]{0,60}переда", text, re.I))
    risk = max(0.0, 1.0 - 0.5 * bool(_forbidden(text, metadata)) - 0.5 * bool(metadata.get("requires_escalation") and not escalation))
    signals = {"readiness": readiness, "scannability": scannability, "latency_tolerance": latency, "dispute_risk_control": risk}
    return Evaluation(name=METRICS[1], value=sum(signals.values()) / 4,
                      comment="Прокси по тексту и задержке, не наблюдаемое поведение: " + json.dumps(signals, ensure_ascii=False),
                      metadata=signals)


def llm_judge_factuality_evaluator(*, input, output, expected_output=None, metadata=None,
                                    openai_client, langfuse_client=None, **kwargs):
    if not _text(output):
        return Evaluation(name=METRICS[2], value=0.0, comment="Нет ответа для оценки")
    messages = [
        {"role": "system", "content": "Оцени фактическую корректность ответа относительно обращения и полноту относительно ключевых пунктов. Не считай неподтверждённые обещания фактами. Верни оценку от 0 до 1 и объяснение на русском."},
        {"role": "user", "content": json.dumps({"ticket": input, "response": _text(output),
                                               "expected": expected_output}, ensure_ascii=False)},
    ]
    params = model_parameters(OPENAI_MODEL, max_completion_tokens=1024)
    context = langfuse_client.start_as_current_observation(
        name="triage-llm-judge", as_type="generation", input=messages, model=OPENAI_MODEL,
        model_parameters=params,
    ) if langfuse_client else nullcontext()
    with context as generation:
        completion = openai_client.beta.chat.completions.parse(
            model=OPENAI_MODEL, messages=messages, response_format=JudgeResult, **params,
        )
        result = completion.choices[0].message.parsed
        if result is None:
            raise ValueError("Judge returned no parsed result")
        _record_generation(generation, completion, OPENAI_MODEL, result.model_dump())
    return Evaluation(name=METRICS[2], value=(result.factuality_score + result.completeness_score) / 2,
                      comment=result.reasoning, metadata=result.model_dump())


def _scores(result):
    return {e.name: float(e.value) for e in result.evaluations if e.name in METRICS and isinstance(e.value, (float, int))}


def _passed(scores):
    return scores.get(METRICS[0], 0) >= 0.75 and scores.get(METRICS[2], 0) >= 0.75


def aggregate_pass_rate(*, item_results, total_items=None, **kwargs):
    total = len(item_results) if total_items is None else total_items
    if total < len(item_results):
        raise ValueError("total_items cannot be smaller than item_results")
    passed = sum(_passed(_scores(result)) for result in item_results)
    return Evaluation(name="pass_rate", value=passed / total if total else 0.0,
                      comment=f"Прошли {passed} из {total}; отсутствующие результаты считаются непройденными")


def aggregate_mean_scores(*, item_results, total_items=None, **kwargs):
    total = len(item_results) if total_items is None else total_items
    if total < len(item_results):
        raise ValueError("total_items cannot be smaller than item_results")
    return [Evaluation(name=f"mean_{metric}", value=sum(_scores(r).get(metric, 0) for r in item_results) / total if total else 0.0,
                       comment=f"Среднее по {total} элементам; отсутствующие оценки равны нулю") for metric in METRICS]


def analyze_failed_traces(item_results):
    """Return every failed trace, or the lowest-scoring trace if all passed."""
    if not item_results:
        return []
    ranked = sorted(item_results, key=lambda r: sum(_scores(r).get(m, 0) for m in METRICS) / len(METRICS))
    failed = [r for r in ranked if not _passed(_scores(r))]
    traces = []
    for result in failed or ranked[:1]:
        scores = _scores(result)
        evaluations = {e.name: e for e in result.evaluations}
        fmt = evaluations.get(METRICS[0])
        judge = evaluations.get(METRICS[2])
        failures = list((fmt.metadata or {}).get("failed_checks", [])) if fmt else ["Оценка формата отсутствует"]
        if judge is None:
            failures.append("Оценка судьи отсутствует")
        elif scores.get(METRICS[2], 0) < 0.75:
            failures.append("Оценка судьи ниже 0.75")
        output = result.output if isinstance(result.output, dict) else {}
        if output.get("error"):
            failures.append(f"Ошибка генерации: {output['error']}")
        fixes = []
        if fmt and scores.get(METRICS[0], 0) < 0.75:
            fixes.append("Усилить шаблон полей и ограничения, проверить приоритет и запрещённые обещания")
        if judge is None or scores.get(METRICS[2], 0) < 0.75:
            fixes.append("Уточнить ключевые факты обращения и ожидаемые действия; проверить работу судьи")
        if scores.get(METRICS[1], 0) < 0.75:
            fixes.append("Добавить конкретный следующий шаг, срок обновления и эскалацию; сократить задержку")
        traces.append({"item_id": _get(result.item, "id"), "trace_id": result.trace_id,
                       "input": _get(result.item, "input"), "output": result.output,
                       "failed_checks": failures, "judge_reasoning": judge.comment if judge else "Судья не вернул оценку",
                       "latency_ms": output.get("latency_ms"), "scores": scores,
                       "proposed_fix": "; ".join(fixes) or "Проверить на более сложных обращениях"})
    return traces


def run_task5_evaluation(langfuse_client, openai_client, dataset_path=DATASET_PATH) -> dict:
    items = json.loads(Path(dataset_path).read_text(encoding="utf-8"))
    if not items or len({item["id"] for item in items}) != len(items):
        raise ValueError("Dataset must contain items with unique IDs")
    created = langfuse_client.create_prompt(name=PROMPT_NAME, prompt=PROMPT, type="text")
    prompt = langfuse_client.get_prompt(PROMPT_NAME, version=created.version, cache_ttl_seconds=0)
    langfuse_client.create_dataset(name=DATASET_NAME, description="Russian SaaS support triage")
    ids = {f"{DATASET_NAME}-{item['id']}" for item in items}
    for item in items:
        langfuse_client.create_dataset_item(dataset_name=DATASET_NAME, id=f"{DATASET_NAME}-{item['id']}",
                                            input=item["input"], expected_output=item["expected_output"], metadata=item["metadata"])
    dataset = langfuse_client.get_dataset(DATASET_NAME)
    actual_ids = {_get(item, "id") for item in dataset.items}
    if actual_ids != ids or len(dataset.items) != len(items):
        raise ValueError("Langfuse dataset items differ from the local dataset; reconcile them before running")

    runs = {model: _run_dataset_model(langfuse_client, openai_client, dataset, prompt, model)
            for model in MODELS}
    langfuse_client.flush()
    return {"dataset_name": DATASET_NAME, "prompt_name": prompt.name, "prompt_version": prompt.version,
            "models": runs,
            "comparison": {model: run["aggregate_metrics"] for model, run in runs.items()}}


def _run_dataset_model(langfuse_client, openai_client, dataset, prompt, model):
    def task(*, item, **kwargs):
        try:
            return generate_triage_response(item, openai_client, prompt, model, langfuse_client)
        except Exception as exc:
            return {"response_text": "", "latency_ms": None, "usage": None, "cost_usd": None,
                    "model": model, "error": type(exc).__name__}

    total = len(dataset.items)
    metadata = {"task": "task5", "model": model, "judge_model": OPENAI_MODEL}
    result = dataset.run_experiment(
        name=f"saas-support-triage-v2/{model}", task=task,
        run_name=f"{model}-{uuid4().hex[:8]}", max_concurrency=2,
        metadata=metadata,
        evaluators=[format_and_constraints_evaluator, implicit_user_behavior_evaluator,
                    partial(llm_judge_factuality_evaluator, openai_client=openai_client,
                            langfuse_client=langfuse_client)],
        run_evaluators=[partial(aggregate_pass_rate, total_items=total),
                        partial(aggregate_mean_scores, total_items=total)],
    )
    native_id, native_url = result.experiment_id, result.experiment_url
    if isinstance(langfuse_client, V3Langfuse):
        native_id, native_url = register_v3_run(langfuse_client, dataset, result, metadata)
    by_id = {_get(r.item, "id"): r for r in result.item_results}
    summary, details = [], []
    for item in dataset.items:
        item_id = _get(item, "id")
        r = by_id.get(item_id)
        scores = _scores(r) if r else {}
        summary.append({"id": item_id, "format_score": scores.get(METRICS[0], 0),
                        "satisfaction_score": scores.get(METRICS[1], 0), "judge_score": scores.get(METRICS[2], 0),
                        "passed": _passed(scores)})
        details.append({"id": item_id, "input": _get(item, "input"), "output": r.output if r else None,
                        "trace_id": r.trace_id if r else None,
                        "evaluations": [{"name": e.name, "value": e.value, "comment": e.comment, "metadata": e.metadata} for e in r.evaluations] if r else [],
                        "error": None if r else "Langfuse не вернул результат элемента"})
    failures = [{"item_id": d["id"], "trace_id": None, "input": d["input"], "output": None,
                     "failed_checks": [d["error"]], "judge_reasoning": "Судья не запускался", "latency_ms": None,
                     "scores": {}, "proposed_fix": "Проверить ошибку выполнения в логах Langfuse и повторить запуск"}
                    for d in details if d["error"]]
    failures.extend(analyze_failed_traces(result.item_results))
    metrics = [aggregate_pass_rate(item_results=result.item_results, total_items=total),
               *aggregate_mean_scores(item_results=result.item_results, total_items=total)]
    aggregate = {e.name: e.value for e in metrics}
    worst = failures[0] if failures else None
    answers = {
        "Что измеряют ваши метрики?": "Формат проверяет поля, длину, обещания и приоритет; прокси оценивает готовность к решению, читаемость, задержку и риск спора; судья оценивает фактичность и полноту. Прокси не является измерением реального поведения пользователей.",
        "Где система ошибается?": (f"Обнаружено непройденных элементов: {sum(not s['passed'] for s in summary)} из {total}. Пример: {worst['item_id']}: {'; '.join(worst['failed_checks']) or 'низкая относительная оценка'}." if worst else "Нет результатов для анализа."),
        "Что вы бы изменили в следующем эксперименте?": worst["proposed_fix"] if worst else "Уточнить промпт и повторить оценку на том же наборе.",
    }
    return {"task5_summary": {"items": summary}, "items": summary, "per_item_evaluations": details,
            "aggregate_metrics": aggregate, "failed_trace_analysis": failures, "closing_answers": answers,
            "model": model, "run_name": result.run_name,
            "experiment_id": native_id, "experiment_url": native_url,
            "sdk_experiment_id": result.experiment_id}


def register_v3_run(client, dataset, result, metadata):
    """Register the evaluated traces in the legacy dataset-run API."""
    run_ids = set()
    for item in result.item_results:
        registered = post_object(client.public_api, "/api/public/dataset-run-items", {
            "datasetItemId": _get(item.item, "id"), "traceId": item.trace_id,
            "runName": result.run_name, "metadata": metadata,
        })
        run_ids.add(registered["datasetRunId"])
    if len(run_ids) != 1:
        raise RuntimeError("Langfuse dataset run registration did not return a single run ID")
    native_id = run_ids.pop()
    client.native_run_ids[result.experiment_id] = native_id
    original = urlsplit(result.experiment_url or "")
    project_path = original.path.split("/experiments/")[0]
    native_url = f"{original.scheme}://{original.netloc}{project_path}/datasets/{quote(dataset.id, safe='')}/runs/{quote(native_id, safe='')}" if original.netloc else None
    return native_id, native_url
