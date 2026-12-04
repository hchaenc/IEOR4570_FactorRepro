from types import SimpleNamespace
from unittest.mock import Mock

import litellm
import pytest

from factorrepro.llm import LLMError, LiteLLMClient


def test_rate_limit_retries_the_same_call(monkeypatch):
    limited = litellm.RateLimitError("Resource exhausted", "gemini", "vertex_ai")
    response = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content='{"ok": true}'))])
    completion = Mock(side_effect=[limited, limited, response])
    sleep = Mock()
    monkeypatch.setenv("GOOGLE_CLOUD_PROJECT", "test-project")
    monkeypatch.setattr(litellm, "completion", completion)
    monkeypatch.setattr("factorrepro.llm.time.sleep", sleep)
    monkeypatch.setattr("factorrepro.llm.random.uniform", lambda *_: 0.5)
    client = LiteLLMClient(model="vertex_ai/gemini-3.5-flash", retries=3)

    assert client.json("Return JSON.", "Finish extraction.", "extract_final") == {"ok": True}
    assert completion.call_count == 3
    assert all(call == completion.call_args_list[0] for call in completion.call_args_list)
    assert completion.call_args.kwargs["num_retries"] == 0
    assert [call.args[0] for call in sleep.call_args_list] == [2.5, 4.5]
    assert len(client.calls) == 1 and client.calls[0].ok


@pytest.mark.parametrize("status, attempts, message", [
    (429, 2, "HTTP 429 during extract_final after 2 attempts"),
    (403, 1, "model call failed"),
])
def test_model_error_reporting(monkeypatch, status, attempts, message):
    class ProviderError(RuntimeError):
        status_code = status

    completion = Mock(side_effect=ProviderError("Provider error"))
    monkeypatch.setattr(litellm, "completion", completion)
    monkeypatch.setattr("factorrepro.llm.time.sleep", Mock())
    client = LiteLLMClient(model="test-model", retries=1)

    with pytest.raises(LLMError, match=message):
        client.json("Return JSON.", "Finish extraction.", "extract_final")
    assert completion.call_count == attempts
    assert len(client.calls) == 1 and not client.calls[0].ok
