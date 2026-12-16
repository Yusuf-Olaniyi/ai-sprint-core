from unittest.mock import Mock
import pytest
from ai_sprint_core.classify import IntentClassifier, ClassificationError
from ai_sprint_core.errors import TransientLLMError

VALID = '{"intent": "quiz", "confidence": 0.9}'
no_sleep = lambda s: None


def test_valid_response_returns_result():
    llm = Mock(return_value=VALID)
    clf = IntentClassifier(llm=llm, sleep=no_sleep)
    assert clf.classify("start quiz") == {"intent": "quiz", "confidence": 0.9}


def test_retries_timeouts_then_succeeds():
    llm = Mock(side_effect=[TransientLLMError("Timeout"), TransientLLMError("Timeout"), VALID])
    clf = IntentClassifier(llm=llm, retries=3, sleep=no_sleep)
    result = clf.classify("start quiz")
    assert result == {"intent": "quiz", "confidence": 0.9}
    assert llm.call_count == 3

def test_all_timeouts_raise_classification_error():
    llm = Mock(side_effect=[TransientLLMError("Timeout"), TransientLLMError("Timeout"), TransientLLMError("Timeout")])
    sleep = Mock()
    clf = IntentClassifier(llm=llm, retries=3, sleep=sleep)

    with pytest.raises(ClassificationError) as exc_info:
        clf.classify("hello")
    assert llm.call_count == 3
    assert sleep.call_count == 2
    assert isinstance(exc_info.value.__cause__, TransientLLMError)
    
def test_invalid_json_not_retried():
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
    llm_a = Mock(return_value=VALID)
    llm_b = Mock(return_value=VALID)
    clf_a = IntentClassifier(llm=llm_a, sleep=no_sleep)
    clf_b = IntentClassifier(llm=llm_b, sleep=no_sleep)

    clf_a.classify("start quiz")
    clf_a.classify("start quiz")
    clf_b.classify("start quiz")

    assert llm_a.call_count == 1   # second call served from cache
    assert llm_b.call_count == 1   # clf_b has its own cache

def test_zero_retries_rejected():
    with pytest.raises(ValueError):
        IntentClassifier(llm=Mock(), retries=0)


def test_non_object_json_rejected():
    llm = Mock(return_value='"my intent and confidence"')
    clf = IntentClassifier(llm=llm, sleep=no_sleep)
    with pytest.raises(ClassificationError):
        clf.classify("hello")


def test_boolean_confidence_rejected():
    llm = Mock(return_value='{"intent": "quiz", "confidence": true}')
    clf = IntentClassifier(llm=llm, sleep=no_sleep)
    with pytest.raises(ClassificationError, match="confidence"):
        clf.classify("hello")


def test_extra_keys_dropped_and_confidence_is_float():
    llm = Mock(return_value='{"intent": "quiz", "confidence": 1, "reasoning": "x"}')
    clf = IntentClassifier(llm=llm, sleep=no_sleep)
    result = clf.classify("hello")
    assert result == {"intent": "quiz", "confidence": 1.0}
    assert isinstance(result["confidence"], float)

@pytest.mark.parametrize("message", ["", "   ", "\n\t"])
def test_empty_message_rejected_without_llm_call(message):
    llm = Mock(return_value=VALID)
    clf = IntentClassifier(llm=llm, sleep=no_sleep)

    with pytest.raises(ClassificationError, match="Empty"):
        clf.classify(message)

    assert llm.call_count == 0