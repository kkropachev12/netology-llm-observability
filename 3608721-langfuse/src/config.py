"""Shared environment, routing and model pricing for the Langfuse lesson."""

import os
from pathlib import Path

from dotenv import load_dotenv

PROJECT_DIR = Path(__file__).resolve().parents[1]
SHARED_ENV = PROJECT_DIR.parent.parent
OPENAI_MODEL = "gpt-6-luna"
OPENROUTER_MODEL = "deepseek/deepseek-v4.1-flash-1214"
MODELS = (OPENAI_MODEL, OPENROUTER_MODEL)
MODEL = OPENAI_MODEL
MODEL_PRICES = {OPENAI_MODEL: (0.10, 0.50), OPENROUTER_MODEL: (0.019, 0.130)}
DEFAULT_LANGFUSE_HOST = "http://127.0.0.1:3005"
BUDGET_USD = 0.10
LUNA_MAX_COMPLETION_TOKENS = 512


def load_env():
    """Preserve explicitly exported environment variables."""
    for path in (SHARED_ENV / ".env.langfuse", SHARED_ENV / ".env.local",
                 PROJECT_DIR / ".env", PROJECT_DIR.parent / ".env"):
        if path.is_file():
            load_dotenv(path, override=False)


def get_langfuse_host():
    return (os.environ.get("LANGFUSE_HOST") or DEFAULT_LANGFUSE_HOST).rstrip("/")


def get_openai_client(model=OPENAI_MODEL):
    from openai import OpenAI

    load_env()
    routes = {
        OPENAI_MODEL: ("OPENAI_API_KEY", "https://api.openai.com/v1"),
        OPENROUTER_MODEL: ("OPENROUTER_API_KEY", "https://openrouter.ai/api/v1"),
    }
    key_name, base_url = routes[model]
    if not os.environ.get(key_name):
        raise RuntimeError(f"Missing {key_name}")
    return OpenAI(api_key=os.environ[key_name], base_url=base_url, max_retries=0)


def get_langfuse_client(*, public_api=None, **kwargs):
    from langfuse import Langfuse

    load_env()
    kwargs.setdefault("base_url", get_langfuse_host())
    kwargs.setdefault("timeout", 60)
    if public_api is not None:
        from .langfuse_v3 import V3Langfuse

        return V3Langfuse(public_api=public_api, **kwargs)
    return Langfuse(**kwargs)


def model_parameters(model, *, temperature=0.2, max_tokens=220, **kwargs):
    """Build provider-specific Chat Completions parameters."""
    if model == OPENAI_MODEL:
        return {"max_completion_tokens": max(LUNA_MAX_COMPLETION_TOKENS,
                                             kwargs.get("max_completion_tokens", max_tokens))}
    if model == OPENROUTER_MODEL:
        return {"temperature": temperature, "max_tokens": max_tokens,
                "extra_body": {"reasoning": {"enabled": False}}}
    raise ValueError("Unsupported model")


def estimate_cost(input_tokens: int, output_tokens: int, model=OPENAI_MODEL) -> float:
    """Estimated inference cost in USD using the model's token rates."""
    input_price, output_price = MODEL_PRICES[model]
    return (input_tokens * input_price + output_tokens * output_price) / 1_000_000
