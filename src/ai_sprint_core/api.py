import os
from functools import lru_cache
from typing import Annotated

from dotenv import load_dotenv
from fastapi import Depends, FastAPI, HTTPException
from pydantic import BaseModel, StringConstraints

from ai_sprint_core.classify import (
    Classification,
    ClassificationError,
    IntentClassifier,
    classification_response_format,
)
from ai_sprint_core.providers import GroqChat

load_dotenv()
app = FastAPI(title="Pupil message intent classifier")

Message = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=1000)]

#test cache
class ClassifyRequest(BaseModel):
    message: Message

@lru_cache
def get_classifier() -> IntentClassifier:
    """Built once, on first use, then reused for every request."""
    model = os.environ.get("LLM_MODEL", "qwen/qwen3.8-27b")
    llm = GroqChat(model=model, response_format=classification_response_format())
    return IntentClassifier(llm=llm)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/classify", response_model=Classification)
def classify(req: ClassifyRequest, clf: IntentClassifier = Depends(get_classifier)):
    try:
        return clf.classify(req.message)
    except ClassificationError as e:
        raise HTTPException(status_code=502, detail=str(e)) from e
    