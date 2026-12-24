import json
import sys
from importlib.metadata import version
from pathlib import Path

import httpx
from langfuse import Evaluation, Langfuse, observe, propagate_attributes
from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import (
    ExportTraceServiceRequest,
)
from opentelemetry.sdk.trace import TracerProvider

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.local_langfuse_collector import local_collector


def test_langfuse_sdk_round_trip(tmp_path):
    assert version("langfuse") == "5.3.0"
    public_key = "local-public-collector-sdk-test"

    with local_collector(tmp_path) as server:
        client = Langfuse(
            public_key=public_key,
            secret_key="local-secret-collector-sdk-test",
            base_url=server.url,
            tracer_provider=TracerProvider(),
            otel_compression="gzip",
        )
        try:
            assert client.auth_check()

            for prompt_type in ("text", "chat"):
                name = f"lesson/{prompt_type}"
                for number in range(1, 4):
                    text = f"v{number} Hello {{{{name}}}}"
                    content = (
                        text
                        if prompt_type == "text"
                        else [{"role": "user", "content": text}]
                    )
                    labels = ["production"] if number in (1, 3) else ["staging"]
                    created = client.create_prompt(
                        name=name,
                        prompt=content,
                        type=prompt_type,
                        labels=labels,
                        config={"temperature": 0.2},
                    )
                    assert created.version == number
                    fetched = client.get_prompt(
                        name,
                        version=number,
                        type=prompt_type,
                        cache_ttl_seconds=0,
                    )
                    compiled = fetched.compile(name="Ada")
                    assert compiled == (
                        f"v{number} Hello Ada"
                        if prompt_type == "text"
                        else [{"role": "user", "content": f"v{number} Hello Ada"}]
                    )
                for label, number in (("production", 3), ("staging", 2), ("latest", 3)):
                    assert (
                        client.get_prompt(
                            name,
                            label=label,
                            type=prompt_type,
                            cache_ttl_seconds=0,
                        ).version
                        == number
                    )
                assert (
                    client.get_prompt(
                        name,
                        type=prompt_type,
                        cache_ttl_seconds=0,
                    ).version
                    == 3
                )

            @observe(name="observed-workflow")
            def workflow(question):
                with propagate_attributes(
                    user_id="student",
                    session_id="session-1",
                    tags=["sdk-test"],
                    trace_name="qa-workflow",
                ):
                    with client.start_as_current_observation(
                        name="model-call",
                        as_type="generation",
                        model="gpt-6-luna",
                        input=question,
                        usage_details={"input": 10, "output": 2},
                    ) as generation:
                        generation.update(output="answer")
                        client.create_score(
                            trace_id=generation.trace_id,
                            observation_id=generation.id,
                            name="manual-score",
                            value=0.75,
                        )
                return "answer"

            assert workflow("question", langfuse_public_key=public_key) == "answer"

            created_dataset = client.create_dataset(
                name="lesson/qa",
                description="Local QA experiment",
                metadata={"lesson": 3608721},
            )
            for city, country in (("Paris", "France"), ("Rome", "Italy")):
                client.create_dataset_item(
                    dataset_name=created_dataset.name,
                    id=city,
                    input={"city": city},
                    expected_output=country,
                )
            dataset = client.get_dataset(created_dataset.name, fetch_items_page_size=1)
            assert len(dataset.items) == 2
            assert {item.id for item in dataset.items} == {"Paris", "Rome"}
            paris = next(item for item in dataset.items if item.id == "Paris")
            historic = client.get_dataset(created_dataset.name, version=paris.version)
            assert [item.id for item in historic.items] == ["Paris"]

            def task(*, item, **kwargs):
                return {"Paris": "France", "Rome": "Italy"}[item.input["city"]]

            def item_evaluator(*, output, expected_output, **kwargs):
                return Evaluation(
                    name="accuracy", value=float(output == expected_output)
                )

            def run_evaluator(*, item_results, **kwargs):
                return Evaluation(
                    name="run-accuracy",
                    value=sum(result.evaluations[0].value for result in item_results)
                    / len(item_results),
                )

            result = dataset.run_experiment(
                name="qa-experiment",
                run_name="qa-run",
                task=task,
                evaluators=[item_evaluator],
                run_evaluators=[run_evaluator],
                max_concurrency=2,
            )
            assert len(result.item_results) == 2
            assert [evaluation.value for evaluation in result.run_evaluations] == [1.0]
            client.flush()

            snapshot = server.state.snapshot()
            assert len(snapshot["prompts"]) == 6
            assert len(snapshot["datasets"]) == 1
            assert len(snapshot["dataset_items"]) == 2
            assert len(snapshot["traces"]) == 3
            spans = {span["name"]: span for span in snapshot["spans"]}
            root, generation = spans["observed-workflow"], spans["model-call"]
            assert root["traceId"] == generation["traceId"]
            assert root["spanId"] == generation["parentSpanId"]
            attrs = generation["attributes"]
            assert attrs["user.id"] == "student"
            assert attrs["session.id"] == "session-1"
            assert attrs["langfuse.trace.tags"] == ["sdk-test"]
            assert attrs["langfuse.observation.model.name"] == "gpt-6-luna"
            assert json.loads(attrs["langfuse.observation.usage_details"]) == {
                "input": 10,
                "output": 2,
            }
            assert attrs["langfuse.observation.output"] == "answer"
            assert snapshot["dataset_runs"][0]["id"] == result.experiment_id
            assert set(snapshot["dataset_runs"][0]["itemIds"]) == {"Paris", "Rome"}
            assert len(snapshot["dataset_run_items"]) == 2
            scores = snapshot["scores"]
            assert len(scores) == 4
            assert sorted(score["name"] for score in scores) == [
                "accuracy",
                "accuracy",
                "manual-score",
                "run-accuracy",
            ]
            run_score = next(
                score for score in scores if score["name"] == "run-accuracy"
            )
            assert run_score["datasetRunId"] == result.experiment_id
            manual = next(score for score in scores if score["name"] == "manual-score")
            assert manual["traceId"] == root["traceId"]
            assert manual["observationId"] == generation["spanId"]
            assert manual["value"] == 0.75

            for name, records in snapshot.items():
                assert json.loads((tmp_path / f"{name}.json").read_text()) == records
        finally:
            client.shutdown()


def test_compatibility_routes(tmp_path):
    # These legacy endpoints are absent from the Langfuse 5.3.0 SDK.
    with local_collector(tmp_path) as server, httpx.Client(base_url=server.url) as http:
        response = http.post(
            "/api/public/otel/v1/traces",
            content=ExportTraceServiceRequest().SerializeToString(),
        )
        assert response.status_code == 200
        assert response.headers["content-type"] == "application/x-protobuf"
        response = http.post("/api/public/v2/datasets", json={"name": "legacy"})
        assert response.status_code == 200
        response = http.post(
            "/api/public/dataset-items", json={"datasetName": "legacy", "id": "one"}
        )
        assert response.status_code == 200
        response = http.post(
            "/api/public/dataset-run-items",
            json={
                "datasetItemId": "one",
                "runName": "legacy-run",
                "traceId": "trace-one",
            },
        )
        assert response.status_code == 200
        assert response.json()["datasetItemId"] == "one"
        response = http.post(
            "/api/public/ingestion",
            json={
                "batch": [
                    {
                        "id": "event-one",
                        "type": "score-create",
                        "body": {
                            "id": "score-one",
                            "traceId": "trace-one",
                            "name": "legacy-score",
                            "value": 1,
                        },
                    }
                ]
            },
        )
        assert response.status_code == 207
        assert response.json() == {
            "successes": [{"id": "event-one", "status": 201}],
            "errors": [],
        }
        assert server.state.snapshot()["scores"][0]["id"] == "score-one"
        response = http.get("/ui")
        assert response.status_code == 200
        assert "legacy-score" in response.text
