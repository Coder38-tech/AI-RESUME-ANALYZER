import time
from typing import Type, TypeVar
from google import genai
from google.genai import errors, types
from pydantic import BaseModel

from app.core.config import settings
from app.core.exceptions import LLMError

T = TypeVar("T", bound=BaseModel)

MAX_RETRIES = 3
BASE_DELAY_SECONDS = 2.0
RETRYABLE_STATUS_CODES = {429, 500, 503, 504}


class GeminiClient:
    def __init__(self) -> None:
        if not settings.gemini_api_key:
            raise LLMError("GEMINI_API_KEY is missing. Check your .env file.")
        self.client = genai.Client(api_key=settings.gemini_api_key)
        self.model = settings.gemini_model

    def generate_structured(
        self,
        prompt: str,
        schema: Type[T],
        system_instruction: str = "",
        temperature: float = 0.0,
    ) -> T:
        config = types.GenerateContentConfig(
            system_instruction=system_instruction or None,
            temperature=temperature,
            response_mime_type="application/json",
            response_schema=schema,
        )

        last_exc: Exception | None = None
        for attempt in range(1, MAX_RETRIES + 1):
            try:
                response = self.client.models.generate_content(
                    model=self.model,
                    contents=prompt,
                    config=config,
                )
                if not response.text:
                    raise LLMError("Gemini returned an empty response.")
                return schema.model_validate_json(response.text)
            except errors.APIError as exc:
                last_exc = exc
                status_code = getattr(exc, "code", None)
                if status_code in RETRYABLE_STATUS_CODES and attempt < MAX_RETRIES:
                    delay = BASE_DELAY_SECONDS * (2 ** (attempt - 1))
                    time.sleep(delay)
                    continue
                raise LLMError(f"Gemini API call failed: {exc}") from exc
            except LLMError:
                raise
            except Exception as exc:
                raise LLMError(f"Gemini API call failed: {exc}") from exc

        raise LLMError(f"Gemini API call failed after {MAX_RETRIES} retries: {last_exc}")