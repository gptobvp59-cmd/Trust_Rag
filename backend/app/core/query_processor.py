import re
from dataclasses import dataclass
from typing import List, Optional

STOPWORDS = {
    "the", "a", "an", "is", "are", "was", "were", "be", "been", "being",
    "have", "has", "had", "do", "does", "did", "will", "would", "shall", "should",
    "can", "could", "may", "might", "must", "to", "of", "in", "for", "on", "with",
    "at", "by", "from", "as", "into", "through", "during", "before", "after",
    "about", "between", "under", "what", "which", "who", "whom", "whose", "where",
    "when", "why", "how", "and", "or", "but", "if", "then", "than", "that", "this",
}


@dataclass
class ProcessedQuery:
    original_query: str
    normalized_query: str
    keywords: List[str]
    main_topic: str
    requires_multi_doc: bool
    expanded_queries: List[str]
    route: str


class QueryValidator:
    @staticmethod
    def validate(query: str) -> str:
        cleaned = (query or "").strip()
        if len(cleaned) < 3:
            raise ValueError("Query must contain at least 3 characters.")
        if len(cleaned) > 4000:
            raise ValueError("Query exceeds 4000 characters.")
        return cleaned


class QueryNormalizer:
    @staticmethod
    def normalize(query: str) -> str:
        return re.sub(r"\s+", " ", query).strip()


class KeywordExtractor:
    @staticmethod
    def extract(query: str, max_keywords: int = 12) -> List[str]:
        tokens = re.sub(r"[^a-z0-9\s-]", " ", query.lower()).split()
        seen = []
        for t in tokens:
            if len(t) > 2 and t not in STOPWORDS and t not in seen:
                seen.append(t)
        return seen[:max_keywords]


class QueryExpander:
    @staticmethod
    def expand(normalized: str, keywords: List[str], context: Optional[str] = None) -> List[str]:
        queries = [normalized]
        if len(keywords) >= 2:
            queries.append(" ".join(keywords))
        if context:
            ctx_kw = KeywordExtractor.extract(context, max_keywords=3)
            if ctx_kw:
                queries.append(f"{normalized} {' '.join(ctx_kw)}")
        return list(dict.fromkeys(queries))


class QueryRouter:
    MULTI_DOC_SIGNALS = (
        "compare", "contrast", "difference", "between", "across", "both",
        "relationship", "combine", "synthesis", "multiple", "versus", "vs",
    )

    @classmethod
    def route(cls, normalized: str) -> tuple[bool, str]:
        lower = normalized.lower()
        requires_multi = any(sig in lower for sig in cls.MULTI_DOC_SIGNALS)
        if any(w in lower for w in ("compare", "versus", "difference")):
            return requires_multi, "comparative_analysis"
        if requires_multi:
            return True, "multi_doc_synthesis"
        return False, "single_doc_factual"


class QueryProcessor:
    def process(self, raw_query: str, context: Optional[str] = None) -> ProcessedQuery:
        validated = QueryValidator.validate(raw_query)
        normalized = QueryNormalizer.normalize(validated)
        keywords = KeywordExtractor.extract(normalized)
        requires_multi, route = QueryRouter.route(normalized)
        expanded = QueryExpander.expand(normalized, keywords, context)
        topic = ", ".join(keywords[:3]) if keywords else "general"
        return ProcessedQuery(
            original_query=raw_query,
            normalized_query=normalized,
            keywords=keywords,
            main_topic=topic,
            requires_multi_doc=requires_multi,
            expanded_queries=expanded,
            route=route,
        )
