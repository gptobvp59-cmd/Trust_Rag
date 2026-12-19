from typing import List
from backend.app.core.query_processor import KeywordExtractor


class QueryRewriter:
    @staticmethod
    def rewrite(original_query: str, unsupported_claims: List[str], keywords: List[str]) -> str:
        claim_kw = KeywordExtractor.extract(" ".join(unsupported_claims), max_keywords=5)
        merged = list(dict.fromkeys(keywords[:5] + claim_kw))
        return f"{original_query} {' '.join(merged)}".strip()
