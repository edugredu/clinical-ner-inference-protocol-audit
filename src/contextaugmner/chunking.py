from __future__ import annotations

from dataclasses import dataclass

from .models import Entity


@dataclass(frozen=True)
class TextChunk:
    doc_id: str
    chunk_id: str
    text: str
    start_char: int
    end_char: int



def chunk_text(
    doc_id: str,
    text: str,
    max_chars: int = 1800,
    overlap_chars: int = 200,
) -> list[TextChunk]:
    if max_chars <= 0:
        raise ValueError("max_chars must be positive")
    if overlap_chars < 0:
        raise ValueError("overlap_chars cannot be negative")
    if overlap_chars >= max_chars:
        raise ValueError("overlap_chars must be smaller than max_chars")

    chunks: list[TextChunk] = []
    start = 0
    index = 0
    text_len = len(text)

    while start < text_len:
        end = min(start + max_chars, text_len)
        chunks.append(
            TextChunk(
                doc_id=doc_id,
                chunk_id=f"{doc_id}::c{index}",
                text=text[start:end],
                start_char=start,
                end_char=end,
            )
        )
        if end >= text_len:
            break
        start = end - overlap_chars
        index += 1

    return chunks



def to_document_offsets(entity: Entity, chunk: TextChunk) -> Entity:
    return Entity(
        start=entity.start + chunk.start_char,
        end=entity.end + chunk.start_char,
        text=entity.text,
        type=entity.type,
        rationale=entity.rationale,
    )



def normalize_text_for_match(text: str) -> str:
    return " ".join(text.split())



def span_text_matches(source_text: str, entity: Entity, normalize: bool = False) -> bool:
    if entity.start < 0 or entity.end < entity.start or entity.end > len(source_text):
        return False
    sliced = source_text[entity.start : entity.end]
    if normalize:
        return normalize_text_for_match(sliced) == normalize_text_for_match(entity.text)
    return sliced == entity.text
