import groq

from ai_sprint_core.errors import PermanentLLMError, TransientLLMError


class GroqChat:
    """An LLM function backed by Groq. Call it with a prompt; get text back."""

    def __init__(
        self,
        model: str,
        client: groq.Groq | None = None,
        timeout: float = 20.0,
        temperature: float = 0.0,
        response_format: dict | None = None,
    ) -> None:
        self.model = model
        self.temperature = temperature
        self.response_format = response_format
        # max_retries=0: the classifier owns retry policy, so retries aren't multiplied
        self.client = client or groq.Groq(timeout=timeout, max_retries=0)

    def __call__(self, prompt: str) -> str:
        kwargs = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": self.temperature,
        }
        # Only send response_format when one is configured; some models reject null
        if self.response_format is not None:
            kwargs["response_format"] = self.response_format

        try:
            resp = self.client.chat.completions.create(**kwargs)
        except (
            groq.APIConnectionError,   # includes APITimeoutError (a subclass)
            groq.RateLimitError,
            groq.InternalServerError,
        ) as e:
            raise TransientLLMError(f"{type(e).__name__}: {e}") from e
        except groq.APIStatusError as e:
            raise PermanentLLMError(f"HTTP {e.status_code}: {e}") from e

        content = resp.choices[0].message.content
        if not content:
            raise PermanentLLMError("Empty response from model")
        return content