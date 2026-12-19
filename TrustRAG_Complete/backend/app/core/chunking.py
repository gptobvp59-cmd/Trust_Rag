from dataclasses import dataclass
from typing import List
from backend.app.utils.helpers import estimate_tokens


@dataclass
class PageText:
    page_number: int
    text: str


@dataclass
class TextChunk:
    chunk_index: int
    page_number: int
    chunk_text: str
    token_count: int


def chunk_pages(
    pages: List[PageText], chunk_size: int = 500, chunk_overlap: int = 100
) -> List[TextChunk]:
    safe_size = max(80, min(2000, chunk_size))
    safe_overlap = max(0, min(safe_size - 20, chunk_overlap))
    words_per_chunk = max(40, int(safe_size / 1.33))
    overlap_words = max(0, int(safe_overlap / 1.33))
    step = max(20, words_per_chunk - overlap_words)

    chunks: List[TextChunk] = []
    idx = 0
    for page in pages:
        words = page.text.strip().split()
        if not words:
            continue
        if len(words) <= words_per_chunk:
            text = " ".join(words)
            chunks.append(
                TextChunk(
                    chunk_index=idx,
                    page_number=page.page_number,
                    chunk_text=text,
                    token_count=estimate_tokens(text),
                )
            )
            idx += 1
            continue

        start = 0
        while start < len(words):
            slice_words = words[start : start + words_per_chunk]
            if not slice_words:
                break
            text = " ".join(slice_words)
            chunks.append(
                TextChunk(
                    chunk_index=idx,
                    page_number=page.page_number,
                    chunk_text=text,
                    token_count=estimate_tokens(text),
                )
            )
            idx += 1
            if start + words_per_chunk >= len(words):
                break
            start += step
    return chunks
