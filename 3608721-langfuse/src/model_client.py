"""Route requests and account for concurrent usage across both providers."""

import json
import threading
from types import SimpleNamespace

from .config import BUDGET_USD, MODELS, OPENAI_MODEL, estimate_cost, model_parameters


class MeteredOpenAI:
    def __init__(self, clients, budget_usd=BUDGET_USD):
        self.clients = clients
        self.budget_usd = budget_usd
        self.lock = threading.Lock()
        self.reserved = 0.0
        self.unconfirmed_cost_usd = 0.0
        self.stage = ""
        self.usage = {}
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))
        self.beta = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(
            parse=self.parse)))

    @property
    def total_cost_usd(self):
        return sum(entry["cost_usd"] for entry in self.usage.values())

    def close(self):
        for client in self.clients.values():
            client.close()

    def create(self, **kwargs):
        return self._call(False, kwargs)

    def parse(self, **kwargs):
        return self._call(True, kwargs)

    def _call(self, structured, kwargs):
        model = kwargs["model"]
        if model not in MODELS or (structured and model != OPENAI_MODEL):
            raise ValueError("Unsupported model for this request")
        # Apply the provider rules at the dispatch boundary as well.
        params = model_parameters(model, **{key: kwargs.pop(key) for key in (
            "temperature", "max_tokens", "max_completion_tokens", "top_p", "extra_body"
        ) if key in kwargs})
        kwargs.update(params)
        limit = params.get("max_completion_tokens", params.get("max_tokens"))
        raw = json.dumps(kwargs["messages"], ensure_ascii=False)
        schema = kwargs.get("response_format")
        if structured and schema is not None:
            raw += json.dumps(schema.model_json_schema(), ensure_ascii=False)
        # UTF-8 bytes bound the text token count, with space for message framing.
        reserve = estimate_cost(len(raw.encode("utf-8")) + 1024, limit, model)
        with self.lock:
            if self.total_cost_usd + self.unconfirmed_cost_usd + self.reserved + reserve > self.budget_usd:
                raise RuntimeError(f"LLM budget limit reached (${self.budget_usd:.2f})")
            self.reserved += reserve
            stage = self.stage
        try:
            client = self.clients[model]
            method = client.beta.chat.completions.parse if structured else client.chat.completions.create
            response = method(**kwargs)
            if response.usage is None:
                raise RuntimeError("Provider did not return token usage")
            usage = response.usage
        except Exception as exc:
            with self.lock:
                self.reserved -= reserve
                self.unconfirmed_cost_usd += reserve
            status = getattr(exc, "status_code", None)
            status_note = f", HTTP {status}" if isinstance(status, int) else ""
            raise RuntimeError(f"{model} request failed ({type(exc).__name__}{status_note})") from None

        with self.lock:
            key = f"{stage}/{model}"
            entry = self.usage.setdefault(key, {"stage": stage, "model": model, "requests": 0,
                                               "input_tokens": 0, "output_tokens": 0, "cost_usd": 0.0})
            entry["requests"] += 1
            entry["input_tokens"] += usage.prompt_tokens
            entry["output_tokens"] += usage.completion_tokens
            entry["cost_usd"] += estimate_cost(usage.prompt_tokens, usage.completion_tokens, model)
            self.reserved -= reserve
        return response
