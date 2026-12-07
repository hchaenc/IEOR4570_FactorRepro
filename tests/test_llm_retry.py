"""Owner: B. Retries in LiteLLMClient: backoff on 429, recorded in CallRecord, never past the deadline.

No network: a stand-in `litellm` module is put in sys.modules and sleeping is replaced by a recorder.
"""

import sys
import time
import types

import pytest

from factorrepro.llm import LiteLLMClient, LLMError, is_transient
from factorrepro.orchestrator import _retry_notes


class RateLimitError(Exception):
    """Same class name as litellm's, which is what is_transient() looks at."""


def _reply(text='{"ok": true}'):
    msg = types.SimpleNamespace(content=text)
    usage = types.SimpleNamespace(prompt_tokens=10, completion_tokens=5)
    return types.SimpleNamespace(choices=[types.SimpleNamespace(message=msg)], usage=usage)


@pytest.fixture
def fake_litellm(monkeypatch):
    mod = types.ModuleType("litellm")
    mod.script = []      # items: Exception to raise, or a reply object
    mod.kwargs = []

    def completion(**kw):
        mod.kwargs.append(kw)
        item = mod.script.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    mod.completion = completion
    monkeypatch.setitem(sys.modules, "litellm", mod)
    return mod


@pytest.fixture
def waits(monkeypatch):
    slept = []
    monkeypatch.setattr("factorrepro.llm.time.sleep", slept.append)
    return slept


def _client(**kw):
    return LiteLLMClient(model="openai/test", timeout=90, retries=3, **kw)


def test_429_then_success_is_retried_and_recorded(fake_litellm, waits):
    fake_litellm.script = [RateLimitError("429 RESOURCE_EXHAUSTED"), RateLimitError("429"), _reply()]
    c = _client()
    assert c.json("s", "u", purpose="extract") == {"ok": True}
    rec = c.calls[-1]
    assert rec.ok and rec.attempts == 3 and len(waits) == 2
    assert rec.retry_errors == ["429 rate limit", "429 rate limit"]
    assert rec.retry_wait_s == pytest.approx(sum(waits), abs=0.1)
    assert all(k["num_retries"] == 0 for k in fake_litellm.kwargs)  # LiteLLM's own retries are off


def test_gives_up_after_retries(fake_litellm, waits):
    fake_litellm.script = [RateLimitError("429")] * 4
    c = _client()
    with pytest.raises(LLMError, match="after 4 attempts"):
        c.json("s", "u", purpose="critic")
    assert c.calls[-1].attempts == 4 and not c.calls[-1].ok and len(waits) == 3


def test_non_transient_error_is_not_retried(fake_litellm, waits):
    fake_litellm.script = [ValueError("bad request")]
    c = _client()
    with pytest.raises(LLMError, match="ValueError"):
        c.json("s", "u", purpose="extract")
    assert c.calls[-1].attempts == 1 and waits == []


def test_no_retry_wait_past_the_deadline(fake_litellm, waits):
    fake_litellm.script = [RateLimitError("429"), _reply()]
    c = _client(deadline=time.monotonic() + 18)  # first wait (2-3s) would leave < 15s
    c.min_attempt_s = 16.5
    with pytest.raises(LLMError, match="time budget"):
        c.json("s", "u", purpose="extract_final")
    assert waits == []


def test_attempt_timeout_is_capped_by_the_deadline(fake_litellm, waits):
    fake_litellm.script = [_reply()]
    c = _client(deadline=time.monotonic() + 40)
    c.json("s", "u", purpose="extract")
    assert fake_litellm.kwargs[0]["timeout"] <= 40


def test_no_attempt_when_too_little_time_left(fake_litellm, waits):
    c = _client(deadline=time.monotonic() + 5)
    with pytest.raises(LLMError, match="skipped"):
        c.json("s", "u", purpose="critic")
    assert fake_litellm.kwargs == []


def test_is_transient_recognises_vertex_429_text():
    assert is_transient(Exception('vertex_aiException - {"code": 429, "status": "RESOURCE_EXHAUSTED"}'))
    assert not is_transient(ValueError("schema mismatch"))


def test_retry_notes_show_up_in_the_trace(fake_litellm, waits):
    fake_litellm.script = [RateLimitError("429"), _reply()]
    c = _client()
    c.json("s", "u", purpose="critic")
    notes = _retry_notes(c.calls)
    assert len(notes) == 1 and notes[0]["agent"] == "Critic" and notes[0]["name"] == "model_retry"
    assert "2 attempts" in notes[0]["result"] and "429 rate limit" in notes[0]["result"]


def test_object_followed_by_a_stray_brace_is_accepted(fake_litellm, waits):
    fake_litellm.script = [_reply('{"action": "search", "query": "NYSE AMEX"}\n}')]
    assert _client().json("s", "u", purpose="extract") == {"action": "search", "query": "NYSE AMEX"}


def test_unparseable_reply_is_asked_once_more(fake_litellm, waits):
    fake_litellm.script = [_reply("not json at all {"), _reply('{"ok": true}')]
    c = _client()
    assert c.json("s", "u", purpose="extract") == {"ok": True}
    rec = c.calls[-1]
    assert rec.ok and rec.attempts == 2 and rec.retry_errors[0].startswith("invalid JSON")
    assert (rec.input_tokens, rec.output_tokens) == (20, 10)


def test_two_unparseable_replies_fail(fake_litellm, waits):
    fake_litellm.script = [_reply("nope"), _reply("still nope")]
    with pytest.raises(LLMError, match="no JSON object"):
        _client().json("s", "u", purpose="extract")
