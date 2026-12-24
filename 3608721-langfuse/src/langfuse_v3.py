"""Bridge SDK 5 experiment scores to the Langfuse v3 public API."""

from uuid import uuid4

from langfuse import Langfuse


def post_object(client, path, payload):
    response = client.post(path, json=payload)
    if not response.is_success:
        raise RuntimeError(f"Langfuse POST {path} failed (HTTP {response.status_code})")
    return response.json()


class V3Langfuse(Langfuse):
    def __init__(self, *, public_api, **kwargs):
        super().__init__(**kwargs)
        self.public_api = public_api
        self.pending_scores = []
        self.native_run_ids = {}

    def create_score(self, *, name, value, trace_id=None, observation_id=None,
                     dataset_run_id=None, session_id=None, score_id=None, data_type=None,
                     comment=None, config_id=None, metadata=None, timestamp=None, environment=None):
        # SDK experiment scoring happens before the native dataset run exists.
        payload = {"id": score_id or uuid4().hex, "name": name, "value": value,
                   "traceId": trace_id, "observationId": observation_id,
                   "datasetRunId": dataset_run_id, "sessionId": session_id,
                   "dataType": data_type or "NUMERIC", "comment": comment,
                   "configId": config_id, "metadata": metadata,
                   "timestamp": timestamp.isoformat() if timestamp else None,
                   "environment": environment}
        self.pending_scores.append({key: value for key, value in payload.items() if value is not None})

    def publish_scores(self):
        """Publish individually after the SDK has flushed traces and run IDs are known."""
        while self.pending_scores:
            payload = self.pending_scores[0].copy()
            if "datasetRunId" in payload:
                payload["datasetRunId"] = self.native_run_ids[payload["datasetRunId"]]
            post_object(self.public_api, "/api/public/scores", payload)
            self.pending_scores.pop(0)
