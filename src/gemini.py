"""Shared Gemini Developer API configuration for planning and semantic parsing."""
import logging
import os
from pathlib import Path

from dotenv import dotenv_values

DEFAULT_MODEL = "gemini-3.8-flash"
FALLBACK_MODELS = ("gemini-3.6-flash", "gemini-3.5-flash-lite")
logger = logging.getLogger(__name__)
ENV_FILE = Path(__file__).resolve().parents[1] / ".env"


class MissingGeminiKey(RuntimeError):
    pass


def generate_with_fallback(client, *, model, contents, config, attempts):
    models = tuple(dict.fromkeys((model, *FALLBACK_MODELS)))
    for index, candidate in enumerate(models):
        attempt = {"model": candidate}
        attempts.append(attempt)
        try:
            response = client.generate_content(model=candidate, contents=contents, config=config)
        except Exception as exc:
            code = getattr(exc, "code", None)
            attempt["error"] = code or type(exc).__name__
            logger.warning("Gemini %s failed: %s", candidate, attempt["error"])
            timed_out = isinstance(exc, TimeoutError) or type(exc).__name__ in {
                "TimeoutException",
                "ReadTimeout",
                "ConnectTimeout",
                "WriteTimeout",
                "PoolTimeout",
            }
            retryable = code in (429, 500, 502, 503, 504) or timed_out
            if index + 1 == len(models) or not retryable:
                raise
            continue
        attempt["responded"] = getattr(response, "model_version", None) or candidate
        logger.info("Gemini response from %s", attempt["responded"])
        return response


def create_client(timeout=None):
    from google import genai

    key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if not key:
        key = dotenv_values(ENV_FILE, encoding="utf-8-sig", interpolate=False).get("GEMINI_API_KEY")
    if not key:
        raise MissingGeminiKey()
    seconds = float(os.getenv("MEDBOT_LLM_TIMEOUT", "10")) if timeout is None else timeout
    return genai.Client(
        vertexai=False,
        api_key=key,
        http_options={"timeout": int(seconds * 1000), "retry_options": {"attempts": 1}},
    )
