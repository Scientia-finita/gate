# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0

"""Deterministic canonical JSON serialization and SHA-256 proof provenance."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True, slots=True)
class LeanCertificateRef:
    """Reference to a machine-checked Lean 4 theorem with zero sorry axioms."""

    module: str
    theorem: str
    uses_classical_choice: bool = False


@dataclass(frozen=True, slots=True)
class ArtifactProvenance:
    """Cryptographic and hardware envelope attached to every published result JSON."""

    schema_version: str
    generator: str
    hardware_tier: str
    lean_certificates: tuple[LeanCertificateRef, ...]
    payload_sha256: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def canonical_json(data: Any) -> str:
    """Serialize JSON with deterministic key ordering and compact separators."""
    return json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def sha256_json(data: Any) -> str:
    return sha256_bytes(canonical_json(data).encode("utf-8"))


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(65536):
            digest.update(chunk)
    return digest.hexdigest()
