from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True, order=True)
class Entity:
    start: int
    end: int
    text: str
    type: str
    rationale: str = ""

    def as_key(self) -> tuple[int, int, str]:
        return (self.start, self.end, self.type)

    def to_dict(self) -> dict[str, Any]:
        return {
            "start": self.start,
            "end": self.end,
            "text": self.text,
            "type": self.type,
            "rationale": self.rationale,
        }

    @staticmethod
    def from_dict(obj: dict[str, Any]) -> "Entity":
        return Entity(
            start=int(obj["start"]),
            end=int(obj["end"]),
            text=str(obj["text"]),
            type=str(obj["type"]),
            rationale=str(obj.get("rationale", "")),
        )


@dataclass
class DocumentRecord:
    doc_id: str
    text: str
    entities: list[Entity] = field(default_factory=list)

    def sorted_entities(self) -> list[Entity]:
        return sorted(self.entities, key=lambda e: (e.start, e.end, e.type))

    def to_dict(self) -> dict[str, Any]:
        return {
            "doc_id": self.doc_id,
            "text": self.text,
            "entities": [ent.to_dict() for ent in self.sorted_entities()],
        }

    @staticmethod
    def from_dict(obj: dict[str, Any]) -> "DocumentRecord":
        entities = [Entity.from_dict(x) for x in obj.get("entities", [])]
        return DocumentRecord(
            doc_id=str(obj["doc_id"]),
            text=str(obj["text"]),
            entities=entities,
        )
