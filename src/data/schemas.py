"""Shared data schemas and deterministic JSONL serialization helpers for Aloca."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable


@dataclass
class AlocaSample:
    """Unified representation of a train, route, test, OOD, or mixed sample."""

    id: str
    domain: str
    split: str
    group_id: str
    prompt: str
    system_prompt: str = ""
    reference: Any = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "AlocaSample":
        return cls(
            id=str(data["id"]),
            domain=str(data["domain"]),
            split=str(data["split"]),
            group_id=str(data["group_id"]),
            prompt=str(data["prompt"]),
            system_prompt=str(data.get("system_prompt", "")),
            reference=data.get("reference"),
            metadata=dict(data.get("metadata", {})),
        )


def write_jsonl(path: Path, records: Iterable[AlocaSample | dict[str, Any]]) -> int:
    """Write records as UTF-8 JSONL, creating parent directories if needed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8") as fh:
        for rec in records:
            payload = rec.to_dict() if isinstance(rec, AlocaSample) else rec
            fh.write(json.dumps(payload, ensure_ascii=False) + "\n")
            count += 1
    return count


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    """Read UTF-8 JSONL file into a list of dictionaries."""
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def normalize_text(text: str) -> str:
    """Lowercase and collapse whitespace for deterministic deduplication and hashing."""
    return re.sub(r"\s+", " ", (text or "").strip().lower())


def sha256_text(text: str) -> str:
    """Return hex SHA-256 digest of UTF-8 text."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Return hex SHA-256 digest of a file."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(chunk_size):
            h.update(chunk)
    return h.hexdigest()
