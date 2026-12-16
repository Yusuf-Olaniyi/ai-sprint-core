class LLMError(Exception):
    """Base class for errors from an LLM provider."""


class TransientLLMError(LLMError):
    """May succeed if retried: timeouts, rate limits, server errors."""


class PermanentLLMError(LLMError):
    """Will fail again if retried: bad key, bad request, empty response."""