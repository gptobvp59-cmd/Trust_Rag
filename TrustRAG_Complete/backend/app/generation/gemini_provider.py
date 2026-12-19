from typing import Optional
from backend.app.generation.llm_interface import LLMProvider, LLMResponse
from backend.app.utils.exceptions import ProviderUnavailableError


class GeminiProvider(LLMProvider):
    name = "gemini"

    def __init__(self, api_key: str, default_model: str = "gemini-3.5-flash-lite"):
        self.api_key = api_key
        self.default_model = default_model

    def generate(self, prompt: str, system_instruction: str = "", model: Optional[str] = None) -> LLMResponse:
        if not self.api_key:
            raise ProviderUnavailableError("GEMINI_API_KEY is not set.")
        try:
            from google import genai
            from google.genai import types
        except ImportError as exc:
            raise ProviderUnavailableError("google-genai package is not installed.") from exc

        try:
            client = genai.Client(api_key=self.api_key)
            target_model = model or self.default_model
            cfg = types.GenerateContentConfig(system_instruction=system_instruction) if system_instruction else None
            resp = client.models.generate_content(model=target_model, contents=prompt, config=cfg)
            return LLMResponse(text=(resp.text or "").strip(), provider=self.name, model=target_model)
        except Exception as exc:
            raise ProviderUnavailableError(f"Gemini request failed: {exc}") from exc

    def test_connection(self) -> tuple[bool, str]:
        if not self.api_key:
            return False, "GEMINI_API_KEY not configured."
        try:
            res = self.generate("Reply with OK.", "Be concise.")
            return True, f"Connected to Gemini ({res.model})"
        except Exception as exc:
            return False, str(exc)
