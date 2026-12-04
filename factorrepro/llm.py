"""Model calls for the B pipeline (extractor, critic): one function that returns parsed JSON.

Owner: B. Uses LiteLLM (installed with openai-agents[litellm]) so the same code works with Vertex AI
Gemini on Cloud Run and with any other provider locally. Every call is logged with model, tokens and
latency so the orchestrator can report cost and time per step.

Environment:
  FACTORREPRO_MODEL      default "vertex_ai/gemini-3.5-flash"
  GOOGLE_CLOUD_PROJECT   Vertex AI project (Cloud Run: the service's project)
  GOOGLE_CLOUD_LOCATION  default "global" (newer Gemini models may not be in a regional endpoint)
  FACTORREPRO_LLM_TIMEOUT  seconds per call, default 90
  FACTORREPRO_LLM_RETRIES  retries on rate limits (429) and other transient errors, default 3

Tests pass a fake `LLM` object instead of calling a model.
"""

from __future__ import annotations

import json
import os
import random
import re
import time
from dataclasses import dataclass, field
from typing import Protocol


class LLMError(RuntimeError):
    """The model call failed or did not return usable JSON. A technical failure, not a paper verdict."""


@dataclass
class CallRecord:
    purpose: str
    model: str
    seconds: float
    input_tokens: int | None = None
    output_tokens: int | None = None
    ok: bool = True
    error: str | None = None

    def to_dict(self) -> dict:
        return self.__dict__.copy()


class LLM(Protocol):
    model: str
    calls: list[CallRecord]

    def json(self, system: str, user: str, purpose: str) -> dict: ...


def parse_json_object(text: str) -> dict:
    """Parse a JSON object from model text, tolerating ```json fences and leading prose."""
    t = text.strip()
    m = re.search(r"```(?:json)?\s*(.*?)```", t, re.S)
    if m:
        t = m.group(1).strip()
    if not t.startswith("{"):
        i, j = t.find("{"), t.rfind("}")
        if i == -1 or j <= i:
            raise LLMError(f"model reply has no JSON object: {text[:200]!r}")
        t = t[i:j + 1]
    try:
        obj = json.loads(t)
    except json.JSONDecodeError as e:
        raise LLMError(f"model reply is not valid JSON ({e}): {text[:200]!r}") from e
    if not isinstance(obj, dict):
        raise LLMError("model reply is JSON but not an object")
    return obj


@dataclass
class LiteLLMClient:
    model: str = field(default_factory=lambda: os.environ.get("FACTORREPRO_MODEL", "vertex_ai/gemini-3.5-flash"))
    timeout: float = field(default_factory=lambda: float(os.environ.get("FACTORREPRO_LLM_TIMEOUT", 90)))
    retries: int = field(default_factory=lambda: int(os.environ.get("FACTORREPRO_LLM_RETRIES", 3)))
    # Gemini 3+ ignores/rejects sampling params (LiteLLM raises UnsupportedParamsError), so none by default.
    temperature: float | None = field(default_factory=lambda: (
        float(os.environ["FACTORREPRO_TEMPERATURE"]) if os.environ.get("FACTORREPRO_TEMPERATURE") else None))
    calls: list[CallRecord] = field(default_factory=list)

    def json(self, system: str, user: str, purpose: str) -> dict:
        try:
            import litellm
            litellm.suppress_debug_info = True
        except ImportError as e:  # pragma: no cover - dependency is in pyproject
            raise LLMError("litellm is not installed; run `uv sync`") from e
        kwargs: dict = {}
        if self.temperature is not None:
            kwargs["temperature"] = self.temperature
        if self.model.startswith("vertex_ai/"):
            project = os.environ.get("GOOGLE_CLOUD_PROJECT")
            if not project:
                raise LLMError("GOOGLE_CLOUD_PROJECT is not set (needed for Vertex AI)")
            kwargs.update(vertex_project=project,
                          vertex_location=os.environ.get("GOOGLE_CLOUD_LOCATION", "global"))
        t0 = time.monotonic()
        rec = CallRecord(purpose=purpose, model=self.model, seconds=0.0)
        retries = max(0, self.retries)
        try:
            for attempt in range(retries + 1):
                try:
                    resp = litellm.completion(
                        model=self.model,
                        messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
                        response_format={"type": "json_object"},
                        timeout=self.timeout,
                        num_retries=0,
                        drop_params=True,
                        **kwargs,
                    )
                    break
                except Exception as e:
                    status = getattr(e, "status_code", None)
                    rate_limited = isinstance(e, litellm.RateLimitError) or status == 429
                    transient = (rate_limited or status in (408, 500, 502, 503, 504)
                                 or isinstance(e, (litellm.Timeout, litellm.APIConnectionError)))
                    if not transient:
                        raise
                    if attempt == retries:
                        if rate_limited:
                            provider = "Vertex AI" if self.model.startswith("vertex_ai/") else self.model
                            raise LLMError(
                                f"{provider} returned HTTP 429 during {purpose} after "
                                f"{attempt + 1} attempts. Wait a moment and try reading the paper again."
                            ) from e
                        raise
                    # Give provider capacity time to recover and stagger concurrent retries.
                    delay = min(2 ** (attempt + 1), 16)
                    time.sleep(delay + random.uniform(0, 1))
            text = resp.choices[0].message.content or ""
            usage = getattr(resp, "usage", None)
            if usage is not None:
                rec.input_tokens = getattr(usage, "prompt_tokens", None)
                rec.output_tokens = getattr(usage, "completion_tokens", None)
            return parse_json_object(text)
        except LLMError as e:
            rec.ok, rec.error = False, str(e)
            raise
        except Exception as e:  # noqa: BLE001 - provider errors come in many types
            rec.ok, rec.error = False, f"{type(e).__name__}: {e}"
            raise LLMError(f"model call failed ({purpose}): {type(e).__name__}: {e}") from e
        finally:
            rec.seconds = round(time.monotonic() - t0, 3)
            self.calls.append(rec)


def default_llm() -> LLM:
    return LiteLLMClient()
