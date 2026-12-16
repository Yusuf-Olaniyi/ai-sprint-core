from types import SimpleNamespace
from unittest.mock import Mock

import groq
import httpx
import pytest

from ai_sprint_core.errors import PermanentLLMError, TransientLLMError
from ai_sprint_core.providers import GroqChat

REQ = httpx.Request("POST", "https://api.groq.com/test")


def status_error(cls, code):
    return cls("error", response=httpx.Response(code, request=REQ), body=None)


def fake_response(content):
    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content))])


def make_chat(side_effect=None, return_value=None):
    client = Mock()
    client.chat.completions.create.side_effect = side_effect
    client.chat.completions.create.return_value = return_value
    return GroqChat(model="test-model", client=client)


def test_success_returns_content():
    chat = make_chat(return_value=fake_response('{"intent": "quiz", "confidence": 0.9}'))
    assert chat("prompt") == '{"intent": "quiz", "confidence": 0.9}'


def test_rate_limit_is_transient():
    chat = make_chat(side_effect=status_error(groq.RateLimitError, 429))
    with pytest.raises(TransientLLMError):
        chat("prompt")

def test_timeout_is_transient():
    chat = make_chat(side_effect=groq.APITimeoutError(request=REQ))
    with pytest.raises(TransientLLMError):
        chat("prompt")

def test_auth_error_is_permanent():
    chat = make_chat(side_effect=status_error(groq.APIStatusError, 401))
    with pytest.raises(PermanentLLMError):
        chat("prompt")

def test_empty_response_is_permanent():
    chat = make_chat(return_value=fake_response(""))
    with pytest.raises(PermanentLLMError):
        chat("prompt")

def test_response_format_passed_only_when_set():
    with_fmt = make_chat(return_value=fake_response("{}"))
    with_fmt.response_format = {"type": "json_object"}
    with_fmt("prompt")
    assert with_fmt.client.chat.completions.create.call_args.kwargs["response_format"] == {"type": "json_object"}

    without = make_chat(return_value=fake_response("{}"))
    without("prompt")
    assert "response_format" not in without.client.chat.completions.create.call_args.kwargs