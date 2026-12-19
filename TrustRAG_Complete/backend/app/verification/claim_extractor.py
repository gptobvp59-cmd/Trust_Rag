import re
from typing import List


class ClaimExtractor:
    @staticmethod
    def extract(answer_text: str) -> List[str]:
        cleaned = re.sub(r"\[Source\s*\d+[^\]]*\]", "", answer_text)
        cleaned = re.sub(r"\s+", " ", cleaned).strip()
        if not cleaned:
            return []
        sentences = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"'])", cleaned)
        claims = []
        for s in sentences:
            s = s.strip()
            if len(s) < 12:
                continue
            if re.match(r"^(i cannot|there is insufficient|based on the provided)", s.lower()):
                continue
            claims.append(s)
        return claims
