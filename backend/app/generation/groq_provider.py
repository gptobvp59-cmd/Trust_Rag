from typing import Optional
import httpx
from backend.app.generation.llm_interface import LLMProvider, LLMResponse
from backend.app.utils.exceptions import ProviderUnavailableError


class GroqProvider(LLMProvider):
    name = "groq"

    def __init__(self, api_key: str, default_model: str = "llama-3.1-8b-instant"):
        self.api_key = api_key
        self.default_model = default_model

    def generate(self, prompt: str, system_instruction: str = "", model: Optional[str] = None) -> LLMResponse:
        if not self.api_key:
            raise ProviderUnavailableError("GROQ_API_KEY is not set.")
        target = model or self.default_model
        with httpx.Client(timeout=45.0) as client:
            r = client.post(
                "https://api.groq.com/openai/v1/chat/completions",
                headers={"Authorization": f"Bearer {self.api_key}"},
                json={
                    "model": target,
                    "messages": [
                        {"role": "system", "content": system_instruction},
                        {"role": "user", "content": prompt},
                    ],
                    "temperature": 0.2,
                },
            )
            r.raise_for_status()
            data = r.json()
            text = data["choices"][0]["message"]["content"].strip()
            return LLMResponse(text=text, provider=self.name, model=target)

    def test_connection(self) -> tuple[bool, str]:
        if not self.api_key:
            return False, "GROQ_API_KEY not configured."
        try:
            res = self.generate("Reply with OK.", "Be concise.")
            return True, f"Connected to Groq ({res.model})"
        except Exception as exc:
            return False, str(exc)
