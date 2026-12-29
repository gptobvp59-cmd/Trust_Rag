from typing import List
from backend.app.generation.llm_interface import LLMProvider
from backend.app.generation.prompt_templates import SYSTEM_INSTRUCTION, build_correction_prompt
from backend.app.retrieval.hybrid_retriever import RetrievedChunk


class AnswerCorrector:
    def __init__(self, llm_provider: LLMProvider):
        self.llm_provider = llm_provider

    def regenerate(
        self,
        query: str,
        evidence: List[RetrievedChunk],
        supported_claims: List[str],
        rejected_claims: List[str],
        model: str | None = None,
    ) -> str:
        prompt = build_correction_prompt(query, evidence, supported_claims, rejected_claims)
        res = self.llm_provider.generate(prompt, system_instruction=SYSTEM_INSTRUCTION, model=model)
        return res.text
