from unittest.mock import Mock
from ai_sprint_core.classify import IntentClassifier, ClassificationError

ok = Mock(return_value='{"intent": "quiz", "confidence": 0.9}')
clf = IntentClassifier(llm=ok, sleep=lambda s: print(f"  would sleep {s:.2f}s"))
print(clf.classify("start quiz"))
print(clf.classify("start quiz"), "| LLM calls:", ok.call_count)   # expect 1

flaky = Mock(side_effect=[TimeoutError(), TimeoutError(), TimeoutError()])
clf2 = IntentClassifier(llm=flaky, sleep=lambda s: print(f"  would sleep {s:.2f}s"))
try:
    clf2.classify("hello")
except ClassificationError as e:
    print("raised:", e, "| caused by:", repr(e.__cause__))