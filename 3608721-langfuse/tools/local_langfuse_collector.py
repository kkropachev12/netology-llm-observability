"""Minimal, in-memory Langfuse collector for local SDK demonstrations."""

import argparse
import gzip
import html
import json
import threading
from contextlib import contextmanager
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlsplit
from uuid import uuid4

from google.protobuf.json_format import MessageToDict
from google.protobuf.message import DecodeError
from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import (
    ExportTraceServiceRequest,
    ExportTraceServiceResponse,
)

PROJECT_ID = "local-collector"


def now():
    return datetime.now(timezone.utc).isoformat()


def any_value(value):
    kind = value.WhichOneof("value")
    if kind == "array_value":
        return [any_value(item) for item in value.array_value.values]
    if kind == "kvlist_value":
        return attributes(value.kvlist_value.values)
    if kind == "bytes_value":
        return value.bytes_value.hex()
    return getattr(value, kind) if kind else None


def attributes(values):
    return {entry.key: any_value(entry.value) for entry in values}


def paginate(records, query):
    page = max(1, int(query.get("page", 1)))
    limit = max(1, int(query.get("limit", 50)))
    start = (page - 1) * limit
    return {
        "data": records[start : start + limit],
        "meta": {
            "page": page,
            "limit": limit,
            "totalItems": len(records),
            "totalPages": (len(records) + limit - 1) // limit,
        },
    }


class CollectorState:
    def __init__(self, output_dir):
        self.output_dir = Path(output_dir)
        self.lock = threading.RLock()
        self.traces = {}
        self.spans = {}
        self.prompts = {}
        self.datasets = {}
        self.dataset_items = {}
        self.dataset_item_history = {}
        self.dataset_runs = {}
        self.dataset_run_items = {}
        self.scores = {}

    def snapshot(self):
        with self.lock:
            return {
                name: list(getattr(self, name).values())
                for name in (
                    "traces", "spans", "prompts", "datasets", "dataset_items",
                    "dataset_runs", "dataset_run_items", "scores",
                )
            }

    def export(self):
        with self.lock:
            self.output_dir.mkdir(parents=True, exist_ok=True)
            for name, records in self.snapshot().items():
                path = self.output_dir / f"{name}.json"
                temporary = path.with_suffix(".tmp")
                temporary.write_text(
                    json.dumps(records, ensure_ascii=False, indent=2) + "\n",
                    encoding="utf-8",
                )
                temporary.replace(path)

    def collect_otlp(self, payload):
        request = ExportTraceServiceRequest.FromString(payload)
        for resource in request.resource_spans:
            for scope in resource.scope_spans:
                for span in scope.spans:
                    record = MessageToDict(span)
                    record.update(
                        traceId=span.trace_id.hex(),
                        spanId=span.span_id.hex(),
                        parentSpanId=span.parent_span_id.hex(),
                        startTimeUnixNano=span.start_time_unix_nano,
                        endTimeUnixNano=span.end_time_unix_nano,
                        attributes=attributes(span.attributes),
                        resource=attributes(resource.resource.attributes),
                        scope=MessageToDict(scope.scope),
                    )
                    self.spans[record["spanId"]] = record
                    trace = self.traces.setdefault(
                        record["traceId"], {"id": record["traceId"], "spanIds": []}
                    )
                    if record["spanId"] not in trace["spanIds"]:
                        trace["spanIds"].append(record["spanId"])
                    attrs = record["attributes"]
                    if not record["parentSpanId"]:
                        trace.update(name=attrs.get("langfuse.trace.name", span.name))
                    for key in ("user.id", "session.id", "langfuse.trace.tags"):
                        if key in attrs:
                            trace[key] = attrs[key]
                    self.collect_experiment(record)

    def collect_experiment(self, span):
        attrs = span["attributes"]
        prefix = "langfuse.experiment."
        run_id = attrs.get(prefix + "id")
        if not run_id:
            return
        run = self.dataset_runs.setdefault(run_id, {"id": run_id, "itemIds": []})
        for field, key in (
            ("name", "name"), ("datasetId", "dataset.id"),
            ("description", "description"), ("metadata", "metadata"),
        ):
            if prefix + key in attrs:
                run[field] = attrs[prefix + key]
        item_id = attrs.get(prefix + "item.id")
        root_id = attrs.get(prefix + "item.root_observation_id")
        if item_id and root_id == span["spanId"]:
            self.collect_run_item({
                "datasetRunId": run_id,
                "datasetItemId": item_id,
                "traceId": span["traceId"],
                "observationId": root_id,
            })

    def collect_run_item(self, body):
        run_id = body["datasetRunId"]
        item_id = body["datasetItemId"]
        run = self.dataset_runs.setdefault(run_id, {"id": run_id, "itemIds": []})
        if item_id not in run["itemIds"]:
            run["itemIds"].append(item_id)
        key = (run_id, item_id, body.get("observationId"))
        record = {"id": str(uuid4()), "createdAt": now(), **body}
        if key not in self.dataset_run_items:
            self.dataset_run_items[key] = record
        return self.dataset_run_items[key]

    def create_prompt(self, body):
        versions = [p for p in self.prompts.values() if p["name"] == body["name"]]
        labels = set(body.get("labels", [])) | {"latest"}
        tags = body.get("tags")
        if tags is None:
            tags = versions[-1]["tags"] if versions else []
        for prompt in versions:
            prompt["labels"] = [label for label in prompt["labels"] if label not in labels]
            prompt["tags"] = tags
        record = {
            "config": {}, "type": "text", **body,
            "version": len(versions) + 1, "labels": sorted(labels), "tags": tags,
        }
        self.prompts[(record["name"], record["version"])] = record
        return record

    def get_prompt(self, name, query):
        if "version" in query:
            return self.prompts[(name, int(query["version"]))]
        label = query.get("label", "production")
        for prompt in self.prompts.values():
            if prompt["name"] == name and label in prompt["labels"]:
                return prompt
        raise KeyError(name)

    def create_dataset(self, body):
        existing = self.datasets.get(body["name"], {})
        record = {
            "id": str(uuid4()), "createdAt": now(), "metadata": None,
            **existing, **body, "projectId": PROJECT_ID, "updatedAt": now(),
        }
        self.datasets[record["name"]] = record
        return record

    def create_dataset_item(self, body):
        dataset = self.datasets[body["datasetName"]]
        item_id = body.get("id") or str(uuid4())
        existing = self.dataset_items.get(item_id, {})
        if existing and existing["datasetId"] != dataset["id"]:
            raise ValueError("Dataset item belongs to another dataset")
        timestamp = now()
        record = {
            "createdAt": timestamp, "input": None,
            "expectedOutput": None, "metadata": None, "mediaReferences": [],
            **existing, **body, "id": item_id, "datasetId": dataset["id"],
            "status": body.get("status") or existing.get("status", "ACTIVE"),
            "updatedAt": timestamp, "version": timestamp,
        }
        self.dataset_items[item_id] = record
        self.dataset_item_history.setdefault(item_id, []).append(record)
        return record

    def list_dataset_items(self, query):
        items = list(self.dataset_items.values())
        if "version" in query:
            version = datetime.fromisoformat(query["version"].replace("Z", "+00:00"))
            items = []
            for history in self.dataset_item_history.values():
                for item in reversed(history):
                    if datetime.fromisoformat(item["version"]) <= version:
                        items.append(item)
                        break
        for field in ("datasetName", "sourceTraceId", "sourceObservationId"):
            if field in query:
                items = [item for item in items if item.get(field) == query[field]]
        return paginate([item for item in items if item["status"] == "ACTIVE"], query)

    def collect_scores(self, scores):
        for body in scores:
            score_id = body.get("id") or str(uuid4())
            self.scores[score_id] = {"timestamp": now(), **body, "id": score_id}

    def collect_ingestion(self, batch):
        successes, errors = [], []
        for event in batch:
            try:
                body = event["body"]
                kind = event["type"]
                if kind == "score-create":
                    self.collect_scores([body])
                elif kind == "trace-create":
                    self.traces[body["id"]] = {**self.traces.get(body["id"], {}), **body}
                elif kind in ("span-create", "span-update", "generation-create",
                              "generation-update", "event-create"):
                    self.spans[body["id"]] = {**self.spans.get(body["id"], {}), **body}
                else:
                    raise ValueError(f"Unsupported ingestion type: {kind}")
                successes.append({"id": event["id"], "status": 201})
            except (KeyError, ValueError) as exc:
                errors.append({"id": event.get("id"), "status": 400, "message": str(exc)})
        return {"successes": successes, "errors": errors}


class CollectorHandler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        pass

    def respond(self, status, body, content_type="application/json"):
        if content_type == "application/json":
            body = json.dumps(body, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        parsed = urlsplit(self.path)
        path = unquote(parsed.path)
        query = {key: values[0] for key, values in parse_qs(parsed.query).items()}
        state = self.server.state
        with state.lock:
            try:
                if path == "/api/public/projects":
                    body = {"data": [{
                        "id": PROJECT_ID, "name": "Local collector",
                        "organization": {"id": "local-org", "name": "Local"},
                        "metadata": {},
                    }]}
                elif path.startswith("/api/public/v2/prompts/"):
                    body = state.get_prompt(path.removeprefix("/api/public/v2/prompts/"), query)
                elif path.startswith("/api/public/v2/datasets/"):
                    body = state.datasets[path.removeprefix("/api/public/v2/datasets/")]
                elif path == "/api/public/dataset-items":
                    body = state.list_dataset_items(query)
                elif path == "/ui":
                    sections = "".join(
                        f"<h2>{name} ({len(records)})</h2><pre>"
                        f"{html.escape(json.dumps(records, indent=2, ensure_ascii=False))}</pre>"
                        for name, records in state.snapshot().items()
                    )
                    page = "<!doctype html><meta charset='utf-8'><title>Local Langfuse</title>" + sections
                    self.respond(200, page.encode("utf-8"), "text/html; charset=utf-8")
                    return
                else:
                    raise KeyError(path)
                self.respond(200, body)
            except KeyError:
                self.respond(404, {"message": "Not found"})
            except ValueError as exc:
                self.respond(400, {"message": str(exc)})

    def do_POST(self):
        path = urlsplit(self.path).path
        state = self.server.state
        try:
            payload = self.rfile.read(int(self.headers.get("Content-Length", 0)))
            if self.headers.get("Content-Encoding", "").lower() == "gzip":
                payload = gzip.decompress(payload)
            with state.lock:
                if path == "/api/public/otel/v1/traces":
                    state.collect_otlp(payload)
                    state.export()
                    self.respond(200, ExportTraceServiceResponse().SerializeToString(),
                                 "application/x-protobuf")
                    return
                body = json.loads(payload)
                status = 200
                if path == "/api/public/v2/prompts":
                    result = state.create_prompt(body)
                elif path == "/api/public/v2/datasets":
                    result = state.create_dataset(body)
                elif path == "/api/public/dataset-items":
                    result = state.create_dataset_item(body)
                elif path == "/api/public/scores":
                    state.collect_scores(body if isinstance(body, list) else [body])
                    status, result = 202, {"message": "Accepted"}
                elif path == "/api/public/ingestion":
                    status, result = 207, state.collect_ingestion(body["batch"])
                elif path == "/api/public/dataset-run-items":
                    item = state.dataset_items[body["datasetItemId"]]
                    run_id = body.get("datasetRunId") or f'{item["datasetId"]}:{body["runName"]}'
                    run = state.dataset_runs.setdefault(run_id, {
                        "id": run_id, "name": body.get("runName"),
                        "datasetId": item["datasetId"], "itemIds": [],
                    })
                    result = state.collect_run_item({**body, "datasetRunId": run["id"]})
                else:
                    self.respond(404, {"message": "Unknown endpoint"})
                    return
                state.export()
                self.respond(status, result)
        except (ValueError, KeyError, TypeError, OSError, DecodeError) as exc:
            self.respond(400, {"message": str(exc)})


class CollectorServer(ThreadingHTTPServer):
    def __init__(self, host, port, output_dir):
        self.state = CollectorState(output_dir)
        super().__init__((host, port), CollectorHandler)

    @property
    def url(self):
        host, port = self.server_address
        return f"http://{host}:{port}"


@contextmanager
def local_collector(output_dir, host="127.0.0.1", port=0):
    """Run a collector in a background thread and export its final state on exit."""
    with CollectorServer(host, port, output_dir) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield server
        finally:
            server.shutdown()
            thread.join()
            server.state.export()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=3100)
    parser.add_argument("--output-dir", type=Path, default=Path("langfuse_data"))
    args = parser.parse_args()
    with CollectorServer(args.host, args.port, args.output_dir) as server:
        print(f"Local Langfuse collector: {server.url}/ui", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.state.export()


if __name__ == "__main__":
    main()
