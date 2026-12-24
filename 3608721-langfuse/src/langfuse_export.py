"""Read back Langfuse public API data and save sanitized evidence."""

import json
import os
import re
import time
from pathlib import Path
from urllib.parse import quote

import httpx

REDACTED = "[REDACTED]"
SENSITIVE_KEYS = {
    "key", "keys", "apikey", "publickey", "secretkey", "privatekey", "password",
    "passwd", "email", "authorization", "cookie", "setcookie", "token", "accesstoken",
    "refreshtoken", "idtoken", "sessiontoken", "credentials", "credential", "secret",
    "auth", "bearertoken", "clientsecret", "accesskey", "accesskeyid", "secretaccesskey",
    "signingkey", "encryptionkey", "sshkey",
}
EMAIL = re.compile(r"(?i)[\w.+%-]+@[\w.-]+\.[a-z]{2,}")
SECRET = re.compile(r"(?i)\b(?:sk-|pk-lf-|or-v1-)[\w-]+|\b(?:Bearer|Basic)\s+[\w.+=/-]+|\beyJ[\w-]+\.[\w-]+\.[\w-]+")
HEADER_SECRET = re.compile(
    r"""(?i)((?:(?P<bold>\*\*)|(?<![\w*-]))(?:set-cookie|cookie|authorization)["']?[ \t]*:(?(bold)\*\*)[ \t]*)[^ \t\r\n][^\r\n]*"""
)
INLINE_SECRET = re.compile(
    r"""(?ix)
    (
        (?:(?P<bold>\*\*)|(?<![\w*-]))
        (?:[\w-]*(?:api[_-]?key|secret[_-]?key|public[_-]?key|password|passwd|
            access[_-]?token|refresh[_-]?token|id[_-]?token)
           |(?:[\w-]+-)?(?:token|secret|authorization|cookie|email))
        ["']?[ \t]*[:=](?(bold)\*\*)[ \t]*
    )
    (?:"[^"]*"|'[^']*'|[^\s,;}]+)
    """
)


def _sensitive_key(key):
    normalized = re.sub(r"[^a-z0-9]", "", key.lower())
    return normalized in SENSITIVE_KEYS or normalized.endswith((
        "apikey", "secretkey", "publickey", "privatekey", "password", "passwd",
        "email", "accesstoken", "refreshtoken", "sessiontoken", "idtoken",
        "bearertoken", "clientsecret", "accesskey", "accesskeyid", "encryptionkey", "signingkey",
        "secret", "auth", "token",
    ))


def redact(payload, secrets=()):
    """Remove credential fields and scrub sensitive strings recursively."""
    if isinstance(payload, dict):
        return {redact(key, secrets): REDACTED if _sensitive_key(key) else redact(value, secrets)
                for key, value in payload.items()}
    if isinstance(payload, list):
        return [redact(value, secrets) for value in payload]
    if isinstance(payload, str):
        if payload.lstrip().startswith(("{", "[")):
            try:
                decoded = json.loads(payload)
            except ValueError:
                pass
            else:
                if isinstance(decoded, (dict, list)):
                    return json.dumps(redact(decoded, secrets), ensure_ascii=False)
        payload = HEADER_SECRET.sub(lambda match: match[1] + REDACTED, payload)
        for secret in secrets:
            if len(secret) >= 6:
                payload = payload.replace(secret, REDACTED)
        payload = EMAIL.sub(REDACTED, payload)
        payload = SECRET.sub(REDACTED, payload)
        return INLINE_SECRET.sub(lambda match: match[1] + REDACTED, payload)
    return payload


def credential_values():
    return tuple(sorted({value for key, value in os.environ.items()
                         if re.search(r"(?:^|_)(?:KEY|SECRET|PASSWORD|PASSWD|TOKEN|EMAIL|AUTH|AUTHORIZATION)(?:_|$)", key.upper())
                         and len(value) >= 6}, key=len, reverse=True))


class ReadbackError(RuntimeError):
    def __init__(self, path, status_code):
        self.status_code = status_code
        super().__init__(f"Langfuse read-back failed for {path} (HTTP {status_code})")


def _get_json(client, path, **params):
    response = client.get(path, params=params)
    if response.status_code != 200:
        raise ReadbackError(path, response.status_code)
    return response.json()


def _list_all(client, path, **params):
    page = 1
    records = []
    while True:
        payload = _get_json(client, path, page=page, limit=100, **params)
        records.extend(payload["data"])
        meta = payload.get("meta", {})
        total_pages = meta.get("totalPages")
        if (total_pages is not None and page >= total_pages) or (
            total_pages is None and len(payload["data"]) < 100
        ):
            return {"data": records, "meta": {**meta, "exportedCount": len(records)}}
        page += 1


def expected_trace_ids(results):
    records = list(results["task1"]["requests"])
    for number in (2, 3, 4):
        records.extend(results[f"task{number}"]["records"])
    for run in results["task5"]["models"].values():
        records.extend(run["per_item_evaluations"])
    return {record["trace_id"] for record in records if record.get("trace_id")}


def _list_scores(client):
    try:
        return _list_all(client, "/api/public/v2/scores")
    except ReadbackError as exc:
        if exc.status_code != 404:
            raise
        return _list_all(client, "/api/public/scores")


def expected_prompt_versions(results):
    records = results["task2"]["records"] + results["task3"]["records"] + [results["task5"]]
    return {(r["prompt_name"], r["prompt_version"]) for r in records if "prompt_name" in r}


def expected_score_keys(results):
    keys = {(r["trace_id"], None, "user_rating") for r in results["task3"]["records"]}
    for run in results["task5"]["models"].values():
        for item in run["per_item_evaluations"]:
            if item.get("trace_id"):
                keys.update((item["trace_id"], None, e["name"]) for e in item["evaluations"])
        keys.update((None, run["experiment_id"], name) for name in run.get("aggregate_metrics", {}))
    return keys


def _run_details(client, datasets, expected_runs):
    details = {}
    for dataset_name, collection in datasets["runs"].items():
        for run in collection["data"]:
            if run["id"] not in expected_runs or not run.get("name"):
                continue
            path = f"/api/public/datasets/{quote(dataset_name, safe='')}/runs/{quote(run['name'], safe='')}"
            details[run["id"]] = _get_json(client, path)
    return details


def export_snapshots(client, output_dir, results, poll_timeout=120):
    """Poll API evidence for the exact traces, prompt versions, run items and scores."""
    expected = expected_trace_ids(results)
    expected_prompts = expected_prompt_versions(results)
    expected_runs = {run["experiment_id"]: {(item["id"], item["trace_id"])
                     for item in run["per_item_evaluations"] if item.get("trace_id")}
                     for run in results["task5"]["models"].values()}
    score_keys = expected_score_keys(results)
    expected_scores = len(results["task3"]["records"]) + sum(
        3 * len(run.get("items", [])) + len(run.get("aggregate_metrics", {}))
        for run in results["task5"]["models"].values()
    )
    deadline = time.monotonic() + poll_timeout
    delay = 0.5
    while True:
        traces = _list_all(client, "/api/public/traces")
        actual = {trace["id"] for trace in traces["data"]}
        missing = expected - actual
        remaining = deadline - time.monotonic()
        if not missing or remaining <= 0:
            break
        time.sleep(min(delay, remaining))
        delay = min(delay * 2, 4)

    prompts = _list_all(client, "/api/public/v2/prompts")
    prompt_versions = {(p["name"], version) for p in prompts["data"] for version in p["versions"]}
    datasets = _list_all(client, "/api/public/datasets")
    deadline = time.monotonic() + poll_timeout
    while True:
        datasets["runs"] = {
            dataset["name"]: _list_all(client, f"/api/public/datasets/{quote(dataset['name'], safe='')}/runs")
            for dataset in datasets["data"]
        }
        datasets["run_details"] = _run_details(client, datasets, expected_runs)
        actual_runs = {run["id"] for collection in datasets["runs"].values() for run in collection["data"]}
        confirmed_items = {}
        for run_id, expected_items in expected_runs.items():
            items = datasets["run_details"].get(run_id, {}).get("datasetRunItems", [])
            actual_items = {(item["datasetItemId"], item["traceId"]) for item in items}
            confirmed_items[run_id] = len(expected_items & actual_items)
        scores = _list_scores(client)
        relevant_scores = [score for score in scores["data"]
                           if score.get("traceId") in expected or score.get("datasetRunId") in expected_runs]
        actual_keys = {(s.get("traceId"), s.get("datasetRunId"), s["name"]) for s in relevant_scores}
        confirmed_scores = len(score_keys & actual_keys)
        remaining = deadline - time.monotonic()
        if (set(expected_runs) <= actual_runs and confirmed_scores >= expected_scores
                and all(confirmed_items[r] == len(items) for r, items in expected_runs.items())) or remaining <= 0:
            break
        time.sleep(min(delay, remaining))
        delay = min(delay * 2, 4)
    summary = {
        "source": "Langfuse public API",
        "trace_count": len(actual), "expected_trace_count": len(expected),
        "confirmed_trace_count": len(expected & actual),
        "confirmed_trace_ids": sorted(expected & actual), "missing_trace_ids": sorted(missing),
        "prompt_count": len(prompts["data"]), "dataset_count": len(datasets["data"]),
        "expected_prompt_versions": [list(p) for p in sorted(expected_prompts)],
        "confirmed_prompt_versions": [list(p) for p in sorted(expected_prompts & prompt_versions)],
        "dataset_run_count": len(actual_runs), "expected_dataset_run_ids": sorted(expected_runs),
        "confirmed_dataset_run_ids": sorted(set(expected_runs) & actual_runs),
        "confirmed_dataset_run_items": confirmed_items,
        "score_count": len(scores["data"]), "experiment_score_count": len(relevant_scores),
        "confirmed_experiment_score_count": confirmed_scores,
        "expected_experiment_score_count": expected_scores,
    }
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    secrets = credential_values()
    for name, payload in (("traces", traces), ("prompts", prompts), ("datasets", datasets),
                          ("scores", scores), ("summary", summary)):
        (output / f"{name}.json").write_text(
            json.dumps(redact(payload, secrets), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return redact(summary, secrets)


def verify_readback(summary):
    checks = {
        "traces": (summary["confirmed_trace_count"], 111),
        "expected traces": (summary["expected_trace_count"], 111),
        "prompt versions": (len(summary["confirmed_prompt_versions"]), 6),
        "expected prompt versions": (len(summary["expected_prompt_versions"]), 6),
        "dataset runs": (len(summary["confirmed_dataset_run_ids"]), 2),
        "expected dataset runs": (len(summary["expected_dataset_run_ids"]), 2),
        "dataset runs with eight items": (sum(n == 8 for n in summary["confirmed_dataset_run_items"].values()), 2),
        "scores": (summary["confirmed_experiment_score_count"], 86),
        "experiment score records": (summary["experiment_score_count"], 86),
        "expected scores": (summary["expected_experiment_score_count"], 86),
    }
    failures = [f"{label} {actual}/{expected}" for label, (actual, expected) in checks.items() if actual != expected]
    if failures:
        raise RuntimeError("Incomplete Langfuse read-back: " + ", ".join(failures))

def public_api_client(host):
    return httpx.Client(base_url=host, auth=(os.environ["LANGFUSE_PUBLIC_KEY"],
                                           os.environ["LANGFUSE_SECRET_KEY"]),
                        timeout=60, trust_env=False)
