# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0

"""Structure-aware scientific Markdown table chunking and multilingual PII masking
with exact ISO-13616 IBAN mod-97 verification and roundtrip placeholder survival audit.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass

_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+|[^\w\s]", re.UNICODE)
_HEADING_RE = re.compile(r"^\s{0,3}(#{1,6})\s+(.+?)\s*$")
_TABLE_SEP_RE = re.compile(r"^\s*\|?\s*:?-{2,}:?\s*(?:\|\s*:?-{2,}:?\s*)+\|?\s*$")

_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,24}\b")
_IBAN_CANDIDATE_RE = re.compile(
    r"\b[A-Z]{2}\d{2}(?:[\s-]?[A-Z0-9]{2,4}){2,8}(?:[\s-]?[A-Z0-9]{1,4})?\b"
)

_NAME_WORD = r"[^\W\d_][^\W\d_'-]{1,28}"
_HONORIFICS = (
    "(?:Prof\\.\\s+Dr\\.|Dr\\.\\s+med\\.|Dr\\.\\s+rer\\.\\s+nat\\.|Prof\\.|Dr\\.|"
    "Mr\\.|Mrs\\.|Ms\\.|Herr|Frau|Mme\\.?|M\\.|Say\u0131n|Ing\\.)"
)
_TITLED_PERSON_RE = re.compile(
    rf"(?<!\w){_HONORIFICS}\s+{_NAME_WORD}(?:\s+{_NAME_WORD}){{0,2}}",
    re.UNICODE,
)
_LABELED_PERSON_RE = re.compile(
    rf"\b(?:Author|Kontakt|Contact|Patient|Investigator|Pr\u00fcfer|Bearbeiter|Name)"
    rf"\s*:\s*({_NAME_WORD}(?:\s+{_NAME_WORD}){{1,2}})",
    re.UNICODE,
)
_BARE_FULLNAME_RE = re.compile(
    r"\b([A-Z\u00c4\u00d6\u00dc\u00c7\u011e\u0130\u015e\u00c9\u00c8\u00ca\u00c1\u00c0\u00c2][\w'-]{1,24})"
    r"\s+([A-Z\u00c4\u00d6\u00dc\u00c7\u011e\u0130\u015e\u00c9\u00c8\u00ca\u00c1\u00c0\u00c2][\w'-]{1,24})\b",
    re.UNICODE,
)

_SCIENTIFIC_NON_PERSON_WORDS = frozenset(
    {
        "Absolute",
        "Acoustic",
        "Artifact",
        "Base",
        "Battery",
        "Bekenstein",
        "Biot",
        "Boltzmann",
        "Boundary",
        "Buckingham",
        "Canonical",
        "Causal",
        "Cellular",
        "Check",
        "Cloud",
        "Column",
        "Confidence",
        "Constructive",
        "Courant",
        "Cross",
        "Data",
        "Decision",
        "Defect",
        "Domain",
        "Energy",
        "Epistemic",
        "Exact",
        "Experiment",
        "Fast",
        "Figure",
        "Finite",
        "First",
        "Float",
        "Force",
        "Fourier",
        "Free",
        "Fresnel",
        "Gate",
        "Gauss",
        "GitHub",
        "Hard",
        "Heat",
        "High",
        "Input",
        "Interval",
        "Invariant",
        "Jordan",
        "Krylov",
        "Landauer",
        "Lattice",
        "Law",
        "Layer",
        "Lean",
        "Level",
        "Light",
        "Linear",
        "Loss",
        "Low",
        "Margolus",
        "Markdown",
        "Mass",
        "Matrix",
        "Maximum",
        "Mean",
        "Model",
        "Monte",
        "Navier",
        "Neural",
        "Normal",
        "Null",
        "Operator",
        "Output",
        "Paired",
        "Parameter",
        "Phase",
        "Physical",
        "Pi",
        "Power",
        "Precision",
        "Primary",
        "Problem",
        "Proof",
        "Pull",
        "Quantum",
        "Rate",
        "Rational",
        "Reduced",
        "Reference",
        "Relative",
        "Request",
        "Resource",
        "Row",
        "Rule",
        "Run",
        "Runge",
        "Sample",
        "Score",
        "Second",
        "Section",
        "Security",
        "Shannon",
        "Sign",
        "Solver",
        "Source",
        "Squared",
        "State",
        "Statistical",
        "Stefan",
        "Stokes",
        "Surrogate",
        "Table",
        "Tango",
        "Target",
        "Temperature",
        "Tenant",
        "Test",
        "Theorem",
        "Thermal",
        "Three",
        "Time",
        "Token",
        "Total",
        "Training",
        "Trinomial",
        "Unit",
        "Upper",
        "Value",
        "Vector",
        "Wave",
        "Wilson",
        "Worker",
        "Zero",
    }
)

_IBAN_COUNTRY_LENGTHS: dict[str, int] = {
    "AT": 20,
    "BE": 16,
    "CH": 21,
    "DE": 22,
    "DK": 18,
    "ES": 24,
    "FI": 18,
    "FR": 27,
    "GB": 22,
    "IE": 22,
    "IT": 27,
    "LU": 20,
    "NL": 18,
    "NO": 15,
    "PL": 28,
    "PT": 25,
    "SE": 24,
    "TR": 26,
}

_PLACEHOLDER_TOKEN_RE = re.compile(
    r"\[\s*(PERSON|EMAIL|IBAN)[\s_-]*(\d+)\s*\]"
    r"|(?<!\[)\b(PERSON|EMAIL|IBAN)[\s_-]+(\d+)\b(?!\])",
    re.IGNORECASE,
)


def estimate_tokens(text: str) -> int:
    """Deterministic lexical token count for budget-bounded Markdown chunking."""
    if not text.strip():
        return 0
    return len(_TOKEN_RE.findall(text))


@dataclass(frozen=True, slots=True)
class MarkdownChunk:
    """Structure-preserving Markdown chunk with table-continuation provenance."""

    index: int
    text: str
    token_count: int
    contains_table: bool
    is_table_continuation: bool
    section_heading: str


@dataclass(frozen=True, slots=True)
class _ParsedBlock:
    kind: str
    text: str
    section_heading: str
    header_lines: tuple[str, str] | None = None
    data_rows: tuple[str, ...] = ()


def _is_pipe_row(line: str) -> bool:
    stripped = line.strip()
    return bool(stripped) and "|" in stripped


def _parse_markdown_blocks(text: str) -> list[_ParsedBlock]:
    """Segment Markdown into headings, atomic pipe tables, fenced blocks, and prose."""
    lines = text.splitlines()
    blocks: list[_ParsedBlock] = []
    prose_buf: list[str] = []
    heading = ""
    idx = 0
    total = len(lines)

    def flush_prose() -> None:
        joined = "\n".join(prose_buf).strip()
        prose_buf.clear()
        if joined:
            blocks.append(_ParsedBlock(kind="prose", text=joined, section_heading=heading))

    while idx < total:
        line = lines[idx]
        heading_match = _HEADING_RE.match(line)
        if heading_match is not None:
            flush_prose()
            heading = heading_match.group(2).strip()
            prose_buf.append(line)
            idx += 1
            continue

        if (
            idx + 1 < total
            and _is_pipe_row(line)
            and _TABLE_SEP_RE.match(lines[idx + 1]) is not None
        ):
            flush_prose()
            header_pair = (line.rstrip(), lines[idx + 1].rstrip())
            idx += 2
            rows: list[str] = []
            while idx < total and _is_pipe_row(lines[idx]):
                rows.append(lines[idx].rstrip())
                idx += 1
            full_table = "\n".join([header_pair[0], header_pair[1], *rows])
            blocks.append(
                _ParsedBlock(
                    kind="table",
                    text=full_table,
                    section_heading=heading,
                    header_lines=header_pair,
                    data_rows=tuple(rows),
                )
            )
            continue

        if not line.strip():
            flush_prose()
        else:
            prose_buf.append(line)
        idx += 1

    flush_prose()
    return blocks


def _split_oversized_table(
    block: _ParsedBlock,
    token_budget: int,
) -> list[tuple[str, bool]]:
    """Split a large Markdown table across chunks while repeating its column headers."""
    assert block.header_lines is not None
    hdr_prefix = f"{block.header_lines[0]}\n{block.header_lines[1]}"
    if not block.data_rows:
        return [(hdr_prefix, False)]

    parts: list[tuple[str, bool]] = []
    current_rows: list[str] = []
    for row in block.data_rows:
        candidate = "\n".join([hdr_prefix, *current_rows, row])
        if current_rows and estimate_tokens(candidate) > token_budget:
            parts.append(("\n".join([hdr_prefix, *current_rows]), len(parts) > 0))
            current_rows = [row]
        else:
            current_rows.append(row)

    if current_rows:
        parts.append(("\n".join([hdr_prefix, *current_rows]), len(parts) > 0))
    return parts


def _split_oversized_prose(text: str, token_budget: int) -> list[str]:
    words = text.split()
    if not words:
        return []
    slices: list[str] = []
    cur: list[str] = []
    for word in words:
        candidate = " ".join([*cur, word])
        if cur and estimate_tokens(candidate) > token_budget:
            slices.append(" ".join(cur))
            cur = [word]
        else:
            cur.append(word)
    if cur:
        slices.append(" ".join(cur))
    return slices


class _ChunkAccumulator:
    """Packs structural blocks into token-bounded chunks without slicing intact tables."""

    def __init__(self, token_budget: int, initial_heading: str) -> None:
        self._budget = token_budget
        self._chunks: list[MarkdownChunk] = []
        self._buf_texts: list[str] = []
        self._buf_has_table = False
        self._buf_heading = initial_heading

    def _emit(
        self,
        body: str,
        *,
        has_table: bool,
        continuation: bool,
        heading: str,
    ) -> None:
        self._chunks.append(
            MarkdownChunk(
                index=len(self._chunks),
                text=body,
                token_count=estimate_tokens(body),
                contains_table=has_table,
                is_table_continuation=continuation,
                section_heading=heading,
            )
        )

    def flush(self) -> None:
        if not self._buf_texts:
            return
        combined = "\n\n".join(self._buf_texts)
        self._buf_texts.clear()
        self._emit(
            combined,
            has_table=self._buf_has_table,
            continuation=False,
            heading=self._buf_heading,
        )
        self._buf_has_table = False

    def _buffer_block(self, text: str, heading: str, *, is_table: bool) -> None:
        tentative = "\n\n".join([*self._buf_texts, text])
        if self._buf_texts and estimate_tokens(tentative) > self._budget:
            self.flush()
        if not self._buf_texts:
            self._buf_heading = heading
        self._buf_texts.append(text)
        if is_table:
            self._buf_has_table = True

    def add_block(self, block: _ParsedBlock) -> None:
        block_tokens = estimate_tokens(block.text)
        if block.kind == "table":
            if block_tokens <= self._budget:
                self._buffer_block(block.text, block.section_heading, is_table=True)
                return
            self.flush()
            for tbl_text, is_cont in _split_oversized_table(block, self._budget):
                self._emit(
                    tbl_text,
                    has_table=True,
                    continuation=is_cont,
                    heading=block.section_heading,
                )
            return

        if block_tokens <= self._budget:
            self._buffer_block(block.text, block.section_heading, is_table=False)
            return
        self.flush()
        for piece in _split_oversized_prose(block.text, self._budget):
            self._emit(
                piece,
                has_table=False,
                continuation=False,
                heading=block.section_heading,
            )

    def finish(self) -> list[MarkdownChunk]:
        self.flush()
        return self._chunks


def chunk_scientific_markdown(text: str, token_budget: int = 256) -> list[MarkdownChunk]:
    """Chunk scientific Markdown keeping tables intact and repeating headers on splits."""
    if token_budget < 4:
        msg = f"token_budget must be >= 4, got {token_budget}"
        raise ValueError(msg)
    blocks = _parse_markdown_blocks(text)
    if not blocks:
        return []
    acc = _ChunkAccumulator(token_budget, blocks[0].section_heading)
    for block in blocks:
        acc.add_block(block)
    return acc.finish()


def is_valid_iban(candidate: str) -> bool:
    """Verify exact ISO-13616 / ISO-7064 Mod-97-10 IBAN structure and checksum."""
    compact = re.sub(r"[\s-]+", "", candidate).upper()
    if not 15 <= len(compact) <= 34:
        return False
    country = compact[:2]
    check_digits = compact[2:4]
    if not (country.isalpha() and check_digits.isdigit() and compact.isalnum()):
        return False
    expected_len = _IBAN_COUNTRY_LENGTHS.get(country)
    if expected_len is not None and len(compact) != expected_len:
        return False

    rearranged = compact[4:] + compact[:4]
    digits_buf: list[str] = []
    for ch in rearranged:
        if ch.isdigit():
            digits_buf.append(ch)
        elif "A" <= ch <= "Z":
            digits_buf.append(str(ord(ch) - 55))
        else:
            return False
    remainder = 0
    for digit_ch in "".join(digits_buf):
        remainder = (remainder * 10 + (ord(digit_ch) - 48)) % 97
    return remainder == 1


@dataclass(frozen=True, slots=True)
class _DetectedSpan:
    start: int
    end: int
    kind: str
    raw_value: str


def _is_plausible_bare_person(first: str, second: str) -> bool:
    if first in _SCIENTIFIC_NON_PERSON_WORDS or second in _SCIENTIFIC_NON_PERSON_WORDS:
        return False
    if any(ch.isdigit() for ch in first) or any(ch.isdigit() for ch in second):
        return False
    return first[0].isupper() and second[0].isupper() and (not first.isupper())


def _collect_pii_spans(text: str) -> list[_DetectedSpan]:
    candidates: list[_DetectedSpan] = []

    for match in _IBAN_CANDIDATE_RE.finditer(text):
        val = match.group(0).strip()
        if is_valid_iban(val):
            candidates.append(_DetectedSpan(match.start(), match.end(), "IBAN", match.group(0)))

    for match in _EMAIL_RE.finditer(text):
        candidates.append(_DetectedSpan(match.start(), match.end(), "EMAIL", match.group(0)))

    for match in _TITLED_PERSON_RE.finditer(text):
        candidates.append(_DetectedSpan(match.start(), match.end(), "PERSON", match.group(0)))

    for match in _LABELED_PERSON_RE.finditer(text):
        candidates.append(_DetectedSpan(match.start(1), match.end(1), "PERSON", match.group(1)))

    for match in _BARE_FULLNAME_RE.finditer(text):
        if _is_plausible_bare_person(match.group(1), match.group(2)):
            candidates.append(_DetectedSpan(match.start(), match.end(), "PERSON", match.group(0)))

    priority = {"IBAN": 0, "EMAIL": 1, "PERSON": 2}
    ordered = sorted(
        candidates,
        key=lambda sp: (sp.start, priority[sp.kind], -(sp.end - sp.start)),
    )
    accepted: list[_DetectedSpan] = []
    cursor = -1
    for span in ordered:
        if span.start >= cursor:
            accepted.append(span)
            cursor = span.end
    return accepted


@dataclass(frozen=True, slots=True)
class MaskingResult:
    """Masked text alongside deterministic placeholder-to-original PII mapping."""

    masked_text: str
    mapping: dict[str, str]
    counts_by_type: dict[str, int]


def mask_pii(text: str) -> MaskingResult:
    """Replace emails, Mod-97-verified IBANs, and multilingual names with placeholders."""
    spans = _collect_pii_spans(text)
    mapping: dict[str, str] = {}
    reverse_lookup: dict[tuple[str, str], str] = {}
    counts: dict[str, int] = {"PERSON": 0, "EMAIL": 0, "IBAN": 0}

    pieces: list[str] = []
    last_end = 0
    for span in spans:
        pieces.append(text[last_end : span.start])
        dedup_key = (span.kind, span.raw_value)
        placeholder = reverse_lookup.get(dedup_key)
        if placeholder is None:
            counts[span.kind] += 1
            placeholder = f"[{span.kind}_{counts[span.kind]}]"
            reverse_lookup[dedup_key] = placeholder
            mapping[placeholder] = span.raw_value
        pieces.append(placeholder)
        last_end = span.end

    pieces.append(text[last_end:])
    return MaskingResult(
        masked_text="".join(pieces),
        mapping=mapping,
        counts_by_type=counts,
    )


@dataclass(frozen=True, slots=True)
class RoundtripReport:
    """Audit report for LLM output placeholder restoration and mutation detection."""

    unmasked_text: str
    exact_placeholders: tuple[str, ...]
    altered_placeholders: tuple[str, ...]
    invented_placeholders: tuple[str, ...]
    missing_placeholders: tuple[str, ...]
    exact_survival_rate: float
    clean_roundtrip: bool


def unmask_roundtrip(model_output: str, mapping: Mapping[str, str]) -> RoundtripReport:
    """Restore mapped PII placeholders while auditing exact, altered, and invented tags."""
    exact_seen: list[str] = []
    altered_seen: list[str] = []
    invented_seen: list[str] = []
    matched_canonical: set[str] = set()

    def _replace(match: re.Match[str]) -> str:
        raw_token = match.group(0)
        kind = (match.group(1) or match.group(3) or "").upper()
        num = match.group(2) or match.group(4) or ""
        canonical = f"[{kind}_{int(num)}]"

        if canonical not in mapping:
            if raw_token not in invented_seen:
                invented_seen.append(raw_token)
            return raw_token

        matched_canonical.add(canonical)
        if raw_token == canonical:
            if canonical not in exact_seen:
                exact_seen.append(canonical)
        elif raw_token not in altered_seen:
            altered_seen.append(raw_token)
        return mapping[canonical]

    restored = _PLACEHOLDER_TOKEN_RE.sub(_replace, model_output)
    missing = tuple(key for key in mapping if key not in matched_canonical)
    survival = len(exact_seen) / len(mapping) if mapping else 1.0
    clean = not altered_seen and not invented_seen and not missing
    return RoundtripReport(
        unmasked_text=restored,
        exact_placeholders=tuple(exact_seen),
        altered_placeholders=tuple(altered_seen),
        invented_placeholders=tuple(invented_seen),
        missing_placeholders=missing,
        exact_survival_rate=survival,
        clean_roundtrip=clean,
    )


__all__ = [
    "MarkdownChunk",
    "MaskingResult",
    "RoundtripReport",
    "chunk_scientific_markdown",
    "estimate_tokens",
    "is_valid_iban",
    "mask_pii",
    "unmask_roundtrip",
]
