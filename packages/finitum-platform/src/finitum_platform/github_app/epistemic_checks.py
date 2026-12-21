# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0

"""Constructive epistemic gate checks for Pull Requests and Check Suites.

Evaluates four orthogonal pillars of FINITUM across modified PR files:
1. Machine-checked Lean 4 soundness (zero ``sorry``, ``admit``, or raw ``axiom``).
2. Deterministic SHA-256 artifact provenance matching ``finitum_core.provenance``.
3. Exact finite-sample binomial/sign-test power and Tango non-inferiority bounds.
4. Thermodynamic & IEEE-754 finite-precision invariant preservation.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from typing import Any, Literal

from finitum_core import canonical_json, sha256_json

Conclusion = Literal["success", "failure", "neutral"]
AnnotationLevel = Literal["notice", "warning", "failure"]

_LEAN_HOLE_RE = re.compile(r"\b(sorry|admit)\b")
_LEAN_AXIOM_RE = re.compile(r"^\s*axiom\s+([A-Za-z0-9_']+)")
_MIN_STATISTICAL_POWER = 0.80
_ALPHA_TWO_SIDED = 0.05
_MAX_GITHUB_ANNOTATIONS = 50


@dataclass(frozen=True, slots=True)
class ChangedFileSnapshot:
    """Text snapshot of an added or modified repository file in a Pull Request."""

    path: str
    content: str


@dataclass(frozen=True, slots=True)
class CheckAnnotation:
    """Inline GitHub Check Run file/line annotation."""

    path: str
    line: int
    level: AnnotationLevel
    title: str
    message: str

    def to_github_dict(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "start_line": self.line,
            "end_line": self.line,
            "annotation_level": self.level,
            "title": self.title,
            "message": self.message,
        }


@dataclass(frozen=True, slots=True)
class GateEvaluationReport:
    """Complete epistemic Check Run outcome ready for the GitHub Checks API."""

    conclusion: Conclusion
    title: str
    summary_markdown: str
    annotations: tuple[CheckAnnotation, ...]
    checked_lean_files: int
    checked_result_files: int


def _strip_lean_line(raw_line: str, depth: int) -> tuple[str, int]:
    """Strip ``--`` and nested ``/- ... -/`` comments from one line."""
    buf: list[str] = []
    idx = 0
    length = len(raw_line)
    while idx < length:
        pair = raw_line[idx : idx + 2]
        if pair == "/-":
            depth += 1
            idx += 2
        elif pair == "-/" and depth > 0:
            depth -= 1
            idx += 2
        elif depth == 0 and pair == "--":
            break
        else:
            if depth == 0:
                buf.append(raw_line[idx])
            idx += 1
    return "".join(buf), depth


def _strip_lean_comments(source: str) -> list[str]:
    """Strip ``--`` line comments and nested ``/- ... -/`` block comments, preserving lines."""
    lines_out: list[str] = []
    depth = 0
    for raw_line in source.splitlines():
        clean, depth = _strip_lean_line(raw_line, depth)
        lines_out.append(clean)
    return lines_out


def audit_lean_file(snapshot: ChangedFileSnapshot) -> list[CheckAnnotation]:
    """Flag any ``sorry``, ``admit``, or unverified ``axiom`` in a Lean 4 source file."""
    annotations: list[CheckAnnotation] = []
    for line_no, clean_line in enumerate(_strip_lean_comments(snapshot.content), start=1):
        for match in _LEAN_HOLE_RE.finditer(clean_line):
            token = match.group(1)
            annotations.append(
                CheckAnnotation(
                    path=snapshot.path,
                    line=line_no,
                    level="failure",
                    title=f"Forbidden Lean 4 '{token}' proof hole",
                    message=(
                        f"FINITUM requires constructive machine-checked proofs; "
                        f"'{token}' leaves an unproven obligation."
                    ),
                )
            )
        axiom_match = _LEAN_AXIOM_RE.match(clean_line)
        if axiom_match is not None:
            axiom_name = axiom_match.group(1)
            annotations.append(
                CheckAnnotation(
                    path=snapshot.path,
                    line=line_no,
                    level="failure",
                    title=f"Unverified Lean 4 axiom '{axiom_name}'",
                    message=(
                        f"Custom 'axiom {axiom_name}' bypasses constructive verification; "
                        "prove as a theorem or pass explicit hypothesis."
                    ),
                )
            )
    return annotations


def exact_sign_test_power(
    n_decisive: int,
    alt_win_prob: float,
    alpha: float = _ALPHA_TWO_SIDED,
) -> float:
    """Exact finite-sample two-sided binomial sign-test power without normal approximations."""
    if n_decisive <= 0 or not (0.0 < alt_win_prob < 1.0):
        return 0.0
    half_alpha = alpha / 2.0
    cumulative_null = 0.0
    lower_crit = -1
    for k in range(n_decisive + 1):
        prob_null = math.comb(n_decisive, k) * (0.5**n_decisive)
        if cumulative_null + prob_null <= half_alpha + 1e-15:
            cumulative_null += prob_null
            lower_crit = k
        else:
            break
    if lower_crit < 0:
        return 0.0
    upper_crit = n_decisive - lower_crit
    q_prob = 1.0 - alt_win_prob
    power = sum(
        math.comb(n_decisive, k) * (alt_win_prob**k) * (q_prob ** (n_decisive - k))
        for k in range(n_decisive + 1)
        if k <= lower_crit or k >= upper_crit
    )
    return min(1.0, power)


def _check_provenance_envelope(path: str, doc: dict[str, Any]) -> list[CheckAnnotation]:
    """Verify SHA-256 payload provenance when ``provenance`` and ``payload`` keys exist."""
    if "provenance" not in doc or "payload" not in doc:
        return []
    prov = doc["provenance"]
    if not isinstance(prov, dict):
        return [
            CheckAnnotation(
                path=path,
                line=1,
                level="failure",
                title="Malformed ArtifactProvenance block",
                message="'provenance' must be a JSON object with payload_sha256.",
            )
        ]
    recorded_sha = str(prov.get("payload_sha256", ""))
    computed_sha = sha256_json(doc["payload"])
    if recorded_sha != computed_sha:
        return [
            CheckAnnotation(
                path=path,
                line=1,
                level="failure",
                title="Cryptographic SHA-256 provenance mismatch",
                message=(
                    f"Recorded payload_sha256 ({recorded_sha[:12]}...) does not match "
                    f"canonical payload SHA-256 ({computed_sha[:12]}...)."
                ),
            )
        ]
    return []


def _check_statistical_gate(path: str, metrics: dict[str, Any]) -> list[CheckAnnotation]:
    """Verify exact finite-sample statistical power and Tango non-inferiority bounds."""
    issues: list[CheckAnnotation] = []
    inconclusive = bool(metrics.get("inconclusive", False))

    if "wins" in metrics and "losses" in metrics and not inconclusive:
        n_decisive = int(metrics["wins"]) + int(metrics["losses"])
        alt_p = float(metrics.get("alt_win_prob", 0.70))
        power = exact_sign_test_power(n_decisive, alt_p)
        if power < _MIN_STATISTICAL_POWER:
            issues.append(
                CheckAnnotation(
                    path=path,
                    line=1,
                    level="failure",
                    title="Underpowered finite-sample claim",
                    message=(
                        f"Exact sign-test power is {power:.3f} (< {_MIN_STATISTICAL_POWER:.2f}) "
                        f"for n_decisive={n_decisive} at p={alt_p:.2f}; mark inconclusive=true "
                        "or collect sufficient observations."
                    ),
                )
            )

    if "tango_ci_lower" in metrics and "non_inferiority_margin" in metrics and not inconclusive:
        ci_lower = float(metrics["tango_ci_lower"])
        margin = abs(float(metrics["non_inferiority_margin"]))
        if ci_lower < -margin:
            issues.append(
                CheckAnnotation(
                    path=path,
                    line=1,
                    level="failure",
                    title="Tango non-inferiority gate failed",
                    message=(
                        f"Tango 95% CI lower bound ({ci_lower:.4f}) violates "
                        f"non-inferiority margin (-{margin:.4f})."
                    ),
                )
            )
    return issues


def _check_physical_invariants(path: str, metrics: dict[str, Any]) -> list[CheckAnnotation]:
    """Verify Second-Law, monotonicity, zero-untrusted-surrogate, and float32 stagnation guards."""
    issues: list[CheckAnnotation] = []
    if metrics.get("second_law_satisfied") is False:
        issues.append(
            CheckAnnotation(
                path=path,
                line=1,
                level="failure",
                title="Thermodynamic Second-Law / Landauer violation",
                message="Candidate reported second_law_satisfied=false.",
            )
        )
    if float(metrics.get("monotonicity_violation_rate", 0.0)) > 0.0:
        rate = float(metrics["monotonicity_violation_rate"])
        issues.append(
            CheckAnnotation(
                path=path,
                line=1,
                level="failure",
                title="Physical monotonicity invariant broken",
                message=f"monotonicity_violation_rate={rate:.4f} exceeds 0.0 tolerance.",
            )
        )
    if int(metrics.get("untrusted_surrogate_escapes", 0)) > 0:
        escapes = int(metrics["untrusted_surrogate_escapes"])
        issues.append(
            CheckAnnotation(
                path=path,
                line=1,
                level="failure",
                title="Untrusted surrogate prediction escaped fallback gate",
                message=f"Detected {escapes} untrusted surrogate outputs (must be strictly 0).",
            )
        )
    if metrics.get("float32_stagnation_unrepaired") is True:
        issues.append(
            CheckAnnotation(
                path=path,
                line=1,
                level="failure",
                title="Unrepaired IEEE-754 float32 stagnation deadzone",
                message="Solver stagnated in float32 without shifted-coordinate/defect repair.",
            )
        )
    return issues


def audit_result_json(snapshot: ChangedFileSnapshot) -> list[CheckAnnotation]:
    """Parse and validate a ``results/*.json`` epistemic artifact."""
    try:
        doc = json.loads(snapshot.content)
    except json.JSONDecodeError as exc:
        return [
            CheckAnnotation(
                path=snapshot.path,
                line=max(1, exc.lineno),
                level="failure",
                title="Invalid JSON in results artifact",
                message=f"JSON parse error: {exc.msg}",
            )
        ]
    if not isinstance(doc, dict):
        return []
    payload = doc.get("payload", doc)
    metrics = payload if isinstance(payload, dict) else {}
    return [
        *_check_provenance_envelope(snapshot.path, doc),
        *_check_statistical_gate(snapshot.path, metrics),
        *_check_physical_invariants(snapshot.path, metrics),
    ]


def _is_result_json_path(path: str) -> bool:
    normalized = path.replace("\\", "/")
    return normalized.endswith(".json") and (
        normalized.startswith("results/") or "/results/" in normalized
    )


def evaluate_changed_files(files: list[ChangedFileSnapshot]) -> GateEvaluationReport:
    """Run all four FINITUM epistemic pillars across changed PR files."""
    annotations: list[CheckAnnotation] = []
    lean_count = 0
    result_count = 0

    for item in files:
        if item.path.endswith(".lean"):
            lean_count += 1
            annotations.extend(audit_lean_file(item))
        elif _is_result_json_path(item.path):
            result_count += 1
            annotations.extend(audit_result_json(item))

    failures = [a for a in annotations if a.level == "failure"]
    if failures:
        conclusion: Conclusion = "failure"
        title = f"Blocked: {len(failures)} epistemic invariant violation(s)"
    elif lean_count == 0 and result_count == 0:
        conclusion = "success"
        title = "Verified (no Lean proofs or result traces modified)"
    else:
        conclusion = "success"
        title = f"Certified: {lean_count} Lean file(s), {result_count} result trace(s)"

    summary = _render_markdown_summary(
        lean_count=lean_count,
        result_count=result_count,
        failures=failures,
    )
    return GateEvaluationReport(
        conclusion=conclusion,
        title=title,
        summary_markdown=summary,
        annotations=tuple(annotations[:_MAX_GITHUB_ANNOTATIONS]),
        checked_lean_files=lean_count,
        checked_result_files=result_count,
    )


def _pillar_status(failures: list[CheckAnnotation], keywords: tuple[str, ...]) -> str:
    return "Violation" if any(any(k in a.title for k in keywords) for a in failures) else "Pass"


def _render_markdown_summary(
    *,
    lean_count: int,
    result_count: int,
    failures: list[CheckAnnotation],
) -> str:
    status_badge = "PASSED" if not failures else "BLOCKED"
    lean_status = "Violation" if any(a.path.endswith(".lean") for a in failures) else "Pass"
    prov_status = _pillar_status(failures, ("SHA-256", "Provenance"))
    stat_status = _pillar_status(failures, ("Underpowered", "Tango"))
    phys_status = _pillar_status(
        failures,
        ("Second-Law", "monotonicity", "surrogate", "float32"),
    )
    lines = [
        f"### FINITUM Constructive Epistemic Gate: `{status_badge}`",
        "",
        "| Epistemic Pillar | Inspected | Status |",
        "| :--- | :---: | :--- |",
        f"| **1. Lean 4 Constructive Proofs (`0 sorry`)** | `{lean_count}` | {lean_status} |",
        f"| **2. SHA-256 Canonical Provenance** | `{result_count}` | {prov_status} |",
        f"| **3. Exact Finite-Sample Power & Tango CI** | `{result_count}` | {stat_status} |",
        f"| **4. Thermodynamic & IEEE-754 Guards** | `{result_count}` | {phys_status} |",
    ]
    if failures:
        lines.extend(["", "#### Actionable Violations"])
        for item in failures[:10]:
            lines.append(f"- **`{item.path}:{item.line}`**: *{item.title}*: {item.message}")
    return "\n".join(lines)


__all__ = [
    "AnnotationLevel",
    "ChangedFileSnapshot",
    "CheckAnnotation",
    "Conclusion",
    "GateEvaluationReport",
    "audit_lean_file",
    "audit_result_json",
    "canonical_json",
    "evaluate_changed_files",
    "exact_sign_test_power",
    "sha256_json",
]
