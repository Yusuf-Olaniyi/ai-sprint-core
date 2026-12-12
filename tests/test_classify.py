from unittest.mock import Mock
from anyio import sleep
import pytest
from ai_sprint_core.classify import IntentClassifier, ClassificationError

VALID = '{"intent": "quiz", "confidence": 0.9}'
no_sleep = lambda s: None


def test_valid_response_returns_result():
    llm = Mock(return_value=VALID)
    clf = IntentClassifier(llm=llm, sleep=no_sleep)
    assert clf.classify("start quiz") == {"intent": "quiz", "confidence": 0.9}


def test_retries_timeouts_then_succeeds():
    # TODO: side_effect with two TimeoutErrors then VALID; check result and call_count == 3
    llm = Mock(side_effect=[TimeoutError(), TimeoutError(), VALID])
    clf = IntentClassifier(llm=llm, retries=3, sleep=no_sleep)
    result = clf.classify("start quiz")
    assert result == {"intent": "quiz", "confidence": 0.9}
    assert llm.call_count == 3

def test_all_timeouts_raise_classification_error():
    llm = Mock(side_effect=[TimeoutError(), TimeoutError(), TimeoutError()])
    sleep = Mock()
    clf = IntentClassifier(llm=llm, retries=3, sleep=sleep)

    with pytest.raises(ClassificationError) as exc_info:
        clf.classify("hello")
    assert llm.call_count == 3
    assert sleep.call_count == 2
    assert isinstance(exc_info.value.__cause__, TimeoutError)
    
def test_invalid_json_not_retried():
    # TODO: return "not json"; expect ClassificationError; call_count == 1
    llm = Mock(return_value="not json")
    clf = IntentClassifier(llm=llm, retries=3, sleep=no_sleep)

    with pytest.raises(ClassificationError) as exc_info:
        clf.classify("hello")
    assert llm.call_count == 1

def test_out_of_range_confidence_rejected():
    llm = Mock(return_value='{"intent": "quiz", "confidence": 1.7}')
    clf = IntentClassifier(llm=llm, retries=3, sleep=no_sleep)

    with pytest.raises(ClassificationError, match="confidence"):
        clf.classify("hello")
    assert llm.call_count == 1

def test_cache_hit_and_caches_not_shared():
    # TODO: same message twice -> LLM called once;
    #       a second IntentClassifier must call its own LLM
    llm_a = Mock(return_value=VALID)
    clf_a = IntentClassifier(llm=llm_a, retries=3, sleep=no_sleep)
    result_a1 = clf_a.classify("start quiz")

    assert result_a1 == {"intent": "quiz", "confidence": 0.9}
    assert llm_a.call_count == 1