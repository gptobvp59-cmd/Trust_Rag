from typing import Optional
import httpx
from backend.app.generation.llm_interface import LLMProvider, LLMResponse
from backend.app.utils.exceptions import ProviderUnavailableError


class HuggingFaceProvider(LLMProvider):
    name = "huggingface"

    def __init__(self, api_token: str, default_model: str = "Qwen/Qwen2.5-1.5B-Instruct"):
        self.api_token = api_token
        self.default_model = default_model

    def generate(self, prompt: str, system_instruction: str = "", model: Optional[str] = None) -> LLMResponse:
        if not self.api_token:
            raise ProviderUnavailableError("HUGGINGFACE_API_TOKEN is not set.")
        target = model or self.default_model
        with httpx.Client(timeout=60.0) as client:
            r = client.post(
                f"https://api-inference.huggingface.co/models/{target}",
                headers={"Authorization": f"Bearer {self.api_token}"},
                json={"inputs": f"{system_instruction}\n\n{prompt}", "parameters": {"max_new_tokens": 512}},
            )
            r.raise_for_status()
            data = r.json()
            text = data[0].get("generated_text", "").strip() if isinstance(data, list) and data else ""
            return LLMResponse(text=text, provider=self.name, model=target)

    def test_connection(self) -> tuple[bool, str]:
        if not self.api_token:
            return False, "HUGGINGFACE_API_TOKEN not configured."
        try:
            res = self.generate("Reply with OK.", "Be concise.")
            return True, f"Connected to Hugging Face ({res.model})"
        except Exception as exc:
            return False, str(exc)
