from typing import Optional
import httpx
from backend.app.generation.llm_interface import LLMProvider, LLMResponse
from backend.app.utils.exceptions import ProviderUnavailableError


class OllamaProvider(LLMProvider):
    name = "ollama"

    def __init__(self, base_url: str = "http://localhost:11434", default_model: str = "qwen2.5:0.5b"):
        self.base_url = base_url.rstrip("/")
        self.default_model = default_model

    def generate(self, prompt: str, system_instruction: str = "", model: Optional[str] = None) -> LLMResponse:
        target = model or self.default_model
        try:
            with httpx.Client(timeout=60.0) as client:
                r = client.post(
                    f"{self.base_url}/api/chat",
                    json={
                        "model": target,
                        "stream": False,
                        "messages": [
                            {"role": "system", "content": system_instruction},
                            {"role": "user", "content": prompt},
                        ],
                    },
                )
                r.raise_for_status()
                data = r.json()
                return LLMResponse(
                    text=data.get("message", {}).get("content", "").strip(),
                    provider=self.name,
                    model=target,
                )
        except Exception as exc:
            raise ProviderUnavailableError(f"Ollama request failed: {exc}") from exc

    def test_connection(self) -> tuple[bool, str]:
        try:
            with httpx.Client(timeout=5.0) as client:
                r = client.get(f"{self.base_url}/api/tags")
                r.raise_for_status()
                models = [m.get("name") for m in r.json().get("models", [])]
                return True, f"Ollama reachable. Models: {', '.join(models) or 'none'}"
        except Exception as exc:
            return False, f"Ollama unreachable at {self.base_url}: {exc}"
