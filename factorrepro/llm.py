"""Model calls for the B pipeline (extractor, critic): one function that returns parsed JSON.

Owner: B. Uses LiteLLM (installed with openai-agents[litellm]) so the same code works with Vertex AI
Gemini on Cloud Run and with any other provider locally. Every call is logged with model, tokens and
latency so the orchestrator can report cost and time per step.

Environment:
  FACTORREPRO_MODEL      default "vertex_ai/gemini-3.5-flash"
  GOOGLE_CLOUD_PROJECT   Vertex AI project (Cloud Run: the service's project)
  GOOGLE_CLOUD_LOCATION  default "global" (newer Gemini models may not be in a regional endpoint)
  FACTORREPRO_LLM_TIMEOUT  seconds per attempt, default 90 (never past the run's deadline)
  FACTORREPRO_LLM_RETRIES  extra attempts after a rate limit (429) or other transient error, default 3

Retries are done here, not inside LiteLLM, so that (1) no attempt or backoff wait runs past the run's
time budget (the orchestrator sets `deadline`) and (2) every attempt and every second spent waiting is
recorded in CallRecord and shows up in the trace instead of disappearing into one slow call.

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
    attempts: int = 1             # 1 = no retry
    retry_wait_s: float = 0.0     # seconds slept between attempts (backoff)
    retry_errors: list[str] = field(default_factory=list)  # short reason per failed attempt

    def to_dict(self) -> dict:
        d = self.__dict__.copy()
        d["retry_errors"] = list(self.retry_errors)
        return d


# Provider errors worth another attempt: rate limits, overload, timeouts, dropped connections.
# Checked by class name / status code so this module does not need litellm's exception classes.
_TRANSIENT_NAMES = {"RateLimitError", "Timeout", "APITimeoutError", "APIConnectionError",
                    "ServiceUnavailableError", "InternalServerError"}
_TRANSIENT_STATUS = {408, 429, 500, 502, 503, 504}


def is_rate_limited(e: Exception) -> bool:
    msg = str(e).lower()
    return (type(e).__name__ == "RateLimitError" or getattr(e, "status_code", None) == 429
            or "429" in msg or "resource_exhausted" in msg)


def is_transient(e: Exception) -> bool:
    return (is_rate_limited(e) or type(e).__name__ in _TRANSIENT_NAMES
            or getattr(e, "status_code", None) in _TRANSIENT_STATUS)


def short_error(e: Exception) -> str:
    if is_rate_limited(e):
        return "429 rate limit"
    return f"{type(e).__name__}: {str(e)[:120]}"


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
        # A complete object followed by stray text (seen: an extra "}" after the object) is still usable.
        try:
            obj, _ = json.JSONDecoder().raw_decode(t)
        except json.JSONDecodeError:
            raise LLMError(f"model reply is not valid JSON ({e}): {text[:200]!r}") from e
    if not isinstance(obj, dict):
        raise LLMError("model reply is JSON but not an object")
    return obj


@dataclass
class LiteLLMClient:
    model: str = field(default_factory=lambda: os.environ.get("FACTORREPRO_MODEL", "vertex_ai/gemini-3.5-flash"))
    timeout: float = field(default_factory=lambda: float(os.environ.get("FACTORREPRO_LLM_TIMEOUT", 90)))
    retries: int = field(default_factory=lambda: int(os.environ.get("FACTORREPRO_LLM_RETRIES", 3)))
    # time.monotonic() value set by the orchestrator: no attempt or backoff wait goes past it.
    deadline: float | None = None
    min_attempt_s: float = 15.0   # don't start an attempt with less time than this left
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
                rec.attempts = attempt + 1
                left = self._time_left()
                if left is not None and left < self.min_attempt_s:
                    raise LLMError(f"model call skipped ({purpose}): only {max(left, 0):.0f}s of the time "
                                   f"budget left" + (f" after {attempt} rate-limited attempt(s)" if attempt else ""))
                try:
                    resp = litellm.completion(
                        model=self.model,
                        messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
                        response_format={"type": "json_object"},
                        timeout=self.timeout if left is None else max(1.0, min(self.timeout, left)),
                        num_retries=0,  # retries happen here, where they are timed and recorded
                        drop_params=True,  # drop any parameter the model does not support instead of failing
                        **kwargs,
                    )
                    break
                except Exception as e:
                    rate_limited = is_rate_limited(e)
                    if not is_transient(e):
                        raise
                    provider = "Vertex AI" if self.model.startswith("vertex_ai/") else self.model
                    if attempt == retries:
                        if rate_limited:
                            raise LLMError(
                                f"{provider} returned HTTP 429 during {purpose} after "
                                f"{attempt + 1} attempts. Wait a moment and try reading the paper again."
                            ) from e
                        raise
                    rec.retry_errors.append(short_error(e))
                    # Give provider capacity time to recover and stagger concurrent retries.
                    delay = min(2 ** (attempt + 1), 16) + random.uniform(0, 1)
                    left = self._time_left()
                    if left is not None and left - delay < self.min_attempt_s:
                        raise LLMError(
                            f"{provider} returned {'HTTP 429' if rate_limited else type(e).__name__} during "
                            f"{purpose} after {attempt + 1} attempt(s); stopped retrying to stay inside the "
                            f"time budget. Wait a moment and try reading the paper again."
                        ) from e
                    time.sleep(delay)
                    rec.retry_wait_s = round(rec.retry_wait_s + delay, 1)
            text = resp.choices[0].message.content or ""
            usage = getattr(resp, "usage", None)
            if usage is not None:
                rec.input_tokens = getattr(usage, "prompt_tokens", None)
                rec.output_tokens = getattr(usage, "completion_tokens", None)
            try:
                return parse_json_object(text)
            except LLMError as bad:
                # A malformed reply is usually a one-off: ask once more if the time budget allows.
                left = self._time_left()
                if left is not None and left < self.min_attempt_s:
                    raise
                rec.retry_errors.append(f"invalid JSON: {str(bad)[:80]}")
                rec.attempts += 1
                resp = litellm.completion(
                    model=self.model,
                    messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
                    response_format={"type": "json_object"},
                    timeout=self.timeout if left is None else max(1.0, min(self.timeout, left)),
                    num_retries=0, drop_params=True, **kwargs,
                )
                usage = getattr(resp, "usage", None)
                if usage is not None:
                    rec.input_tokens = (rec.input_tokens or 0) + (getattr(usage, "prompt_tokens", None) or 0)
                    rec.output_tokens = (rec.output_tokens or 0) + (getattr(usage, "completion_tokens", None) or 0)
                return parse_json_object(resp.choices[0].message.content or "")
        except LLMError as e:
            rec.ok, rec.error = False, str(e)
            raise
        except Exception as e:  # noqa: BLE001 - provider errors come in many types
            rec.ok, rec.error = False, f"{type(e).__name__}: {e}"
            raise LLMError(f"model call failed ({purpose}): {type(e).__name__}: {e}") from e
        finally:
            rec.seconds = round(time.monotonic() - t0, 3)
            self.calls.append(rec)

    def _time_left(self) -> float | None:
        return None if self.deadline is None else self.deadline - time.monotonic()


def default_llm() -> LLM:
    return LiteLLMClient()
