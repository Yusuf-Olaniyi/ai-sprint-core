from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient

from ai_sprint_core.api import app, get_classifier
from ai_sprint_core.classify import IntentClassifier

VALID = '{"intent": "quiz", "confidence": 0.9}'


@pytest.fixture
def client_with_llm():
    """Returns a function that builds a test client whose classifier uses a given fake LLM."""
    def _make(llm):
        clf = IntentClassifier(llm=llm, sleep=lambda s: None)
        app.dependency_overrides[get_classifier] = lambda: clf
        return TestClient(app)

    yield _make
    app.dependency_overrides.clear()   # undo the override after each test


def test_health(client_with_llm):
    client = client_with_llm(Mock())
    assert client.get("/health").json() == {"status": "ok"}


def test_classify_success(client_with_llm):
    client = client_with_llm(Mock(return_value=VALID))
    resp = client.post("/classify", json={"message": "start quiz"})
    assert resp.status_code == 200
    assert resp.json() == {"intent": "quiz", "confidence": 0.9}

def test_empty_message_is_422(client_with_llm):
    llm = Mock()
    client = client_with_llm(llm)
    resp = client.post("/classify", json={"message": ""})
    assert resp.status_code == 422
    assert llm.call_count == 0


def test_whitespace_message_is_422(client_with_llm):
    llm = Mock()
    client = client_with_llm(llm)
    resp = client.post("/classify", json={"message": "   "})
    assert resp.status_code == 422
    assert llm.call_count == 0


def test_bad_llm_output_is_502(client_with_llm):
    client = client_with_llm(Mock(return_value="not json"))
    resp = client.post("/classify", json={"message": "hello"})
    assert resp.status_code == 502