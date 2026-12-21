# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0

"""Tango (1998) paired score intervals, Wilson intervals, and three-way epistemic gating.

A candidate scientific surrogate or compressed model must never be promoted solely because
a small benchmark showed zero disagreements or low mean-squared error. ``decide_promotion``
combines four orthogonal epistemic and physical gates over the severity lattice
``"ship" < "cannot_tell" < "hold"``:

1. **Tango (1998) paired score non-inferiority interval** for ``Delta = (lost - gained) / total``:
   ``upper <= max_allowed_loss -> "ship"``, ``lower > max_allowed_loss -> "hold"``,
   and straddling ``lower <= max_allowed_loss < upper -> "cannot_tell"``.
2. **Finite-sample adequacy & power**: enforces both the exact sign-test information floor
   and the Hanley-Lippman-Hand Rule of Three (plus exact trinomial power when a pilot
   discordance rate is supplied), ensuring tiny samples such as ``total=5, lost=0, gained=0``
   always return ``"cannot_tell"`` rather than ``"ship"``.
3. **Zero-tolerance physical invariant gate**: any Second-Law, monotonicity, conservation,
   or causal-cone failure (``invariant_failures > 0``) immediately triggers ``"hold"``.
4. **Hardware & Landauer resource envelope**: minimum speedup, peak memory/VRAM ceiling, and
   irreversible bit-erasure ceiling audited via :func:`finitum_core.landauer_heat_joules`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from statistics import NormalDist
from typing import Literal

from finitum_core import LeanCertificateRef, landauer_heat_joules
from finitum_gate.power import critical_losses, paired_power, sign_test_pvalue

type Verdict = Literal["ship", "hold", "cannot_tell"]

_VERDICT_SEVERITY: dict[Verdict, int] = {
    "ship": 0,
    "cannot_tell": 1,
    "hold": 2,
}

_ZERO_VARIANCE_TOL: float = 1e-15
_TANGO_BRACKET_EPS: float = 1e-15
_TANGO_BISECTION_STEPS: int = 80

TANGO_GATE_CERTIFICATES: tuple[LeanCertificateRef, ...] = (
    LeanCertificateRef(
        module="Finitum.Statistics",
        theorem="rule_of_three_zero_loss_bound",
    ),
    LeanCertificateRef(
        module="Finitum.Precision",
        theorem="landauer_erasure_nonneg",
    ),
)


@dataclass(frozen=True, slots=True)
class ResourceEnvelope:
    """Hardware latency, memory, and Landauer bit-erasure ceilings for promotion."""

    min_speedup: float = 1.0
    max_memory_mb: float | None = None
    max_erased_bits: float | None = None


@dataclass(frozen=True, slots=True)
class GateCheck:
    """Single criterion verdict inside :class:`GateDecision`."""

    name: str
    verdict: Verdict
    summary: str


@dataclass(frozen=True, slots=True)
class GateDecision:
    """Three-way epistemic promotion verdict with exact interval and thermodynamic provenance."""

    verdict: Verdict
    loss_point_estimate: float
    tango_ci: tuple[float, float]
    rule_of_three_upper: float
    sign_pvalue: float
    invariant_failures: int
    invariant_wilson_ci: tuple[float, float]
    achieved_power: float | None
    landauer_min_joules_at_300k: float | None
    checks: tuple[GateCheck, ...]
    lean_certificates: tuple[LeanCertificateRef, ...]

    @property
    def reasons(self) -> tuple[str, ...]:
        return tuple(check.summary for check in self.checks)


def _validate_confidence(confidence: float) -> float:
    if not (math.isfinite(confidence) and 0.0 < confidence < 1.0):
        msg = f"confidence must lie strictly in (0, 1), got {confidence}"
        raise ValueError(msg)
    return NormalDist().inv_cdf(1.0 - (1.0 - confidence) / 2.0)


def wilson_interval(
    successes: int,
    total: int,
    confidence: float = 0.95,
) -> tuple[float, float]:
    """Compute the Wilson (1927) score interval for a binomial proportion in ``[0, 1]``."""
    if total <= 0 or not 0 <= successes <= total:
        msg = f"Invalid binomial counts: successes={successes}, total={total}"
        raise ValueError(msg)
    z = _validate_confidence(confidence)
    z2 = z * z
    p_hat = successes / total
    denom = 1.0 + z2 / total
    center = (p_hat + z2 / (2.0 * total)) / denom
    radicand = p_hat * (1.0 - p_hat) / total + z2 / (4.0 * total * total)
    half_width = z * math.sqrt(max(0.0, radicand)) / denom
    lower = 0.0 if successes == 0 else max(0.0, center - half_width)
    upper = 1.0 if successes == total else min(1.0, center + half_width)
    return lower, upper


def _tango_score_statistic(delta: float, lost: int, gained: int, total: int) -> float:
    """Evaluate Tango's (1998) constrained ML score statistic at null shift ``delta``."""
    quad_a = 2.0 * total
    quad_b = 2.0 * total * delta - (lost + gained) - (lost - gained) * delta
    quad_c = -gained * delta * (1.0 - delta)
    discriminant = max(0.0, quad_b * quad_b - 4.0 * quad_a * quad_c)
    q_mle = (-quad_b + math.sqrt(discriminant)) / (2.0 * quad_a)
    q_mle = min(max(q_mle, 0.0, -delta), 0.5 * (1.0 - delta))
    variance = (2.0 * q_mle + delta - delta * delta) / total
    diff = (lost - gained) / total - delta
    if variance <= 0.0:
        return 0.0 if abs(diff) < _ZERO_VARIANCE_TOL else math.copysign(math.inf, diff)
    return diff / math.sqrt(variance)


def _solve_tango_root(target_z: float, lost: int, gained: int, total: int) -> float:
    lo = -1.0 + _TANGO_BRACKET_EPS
    hi = 1.0 - _TANGO_BRACKET_EPS
    if _tango_score_statistic(lo, lost, gained, total) < target_z:
        return -1.0
    if _tango_score_statistic(hi, lost, gained, total) > target_z:
        return 1.0
    for _ in range(_TANGO_BISECTION_STEPS):
        mid = 0.5 * (lo + hi)
        if _tango_score_statistic(mid, lost, gained, total) > target_z:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def paired_loss_interval(
    lost: int,
    gained: int,
    total: int,
    confidence: float = 0.95,
) -> tuple[float, float]:
    """Compute Tango's (1998) asymptotic score confidence interval for ``(lost - gained) / total``.

    Positive values denote net candidate degradation relative to baseline; negative values
    denote net candidate improvement. Remains wide and informative even when ``lost == gained == 0``
    on finite samples.
    """
    if total <= 0 or lost < 0 or gained < 0 or lost + gained > total:
        msg = f"Invalid paired counts: lost={lost}, gained={gained}, total={total}"
        raise ValueError(msg)
    z = _validate_confidence(confidence)
    lower = _solve_tango_root(z, lost, gained, total)
    upper = _solve_tango_root(-z, lost, gained, total)
    return max(-1.0, min(lower, upper)), min(1.0, max(lower, upper))


def _evaluate_tango_bound(
    tango_ci: tuple[float, float],
    max_allowed_loss: float,
) -> GateCheck:
    lower, upper = tango_ci
    if lower > max_allowed_loss:
        return GateCheck(
            name="tango_non_inferiority",
            verdict="hold",
            summary=(
                f"Tango lower bound {lower:.4f} exceeds max_allowed_loss {max_allowed_loss:.4f} "
                f"(CI [{lower:.4f}, {upper:.4f}])."
            ),
        )
    if upper <= max_allowed_loss:
        return GateCheck(
            name="tango_non_inferiority",
            verdict="ship",
            summary=(
                f"Tango upper bound {upper:.4f} is within max_allowed_loss {max_allowed_loss:.4f} "
                f"(CI [{lower:.4f}, {upper:.4f}])."
            ),
        )
    return GateCheck(
        name="tango_non_inferiority",
        verdict="cannot_tell",
        summary=(
            f"Tango CI [{lower:.4f}, {upper:.4f}] straddles max_allowed_loss "
            f"{max_allowed_loss:.4f}; more paired evaluations are required."
        ),
    )


def _evaluate_sample_adequacy(
    total: int,
    max_allowed_loss: float,
    alpha: float,
    pilot_differ_rate: float | None,
    min_power: float,
) -> tuple[GateCheck, float, float | None]:
    rule_of_three = -math.log(alpha) / total
    if critical_losses(total, alpha=alpha) is None:
        return (
            GateCheck(
                name="sample_adequacy",
                verdict="cannot_tell",
                summary=(
                    f"Sample size total={total} is below the exact sign-test information floor "
                    f"at alpha={alpha:.3g} (Rule-of-Three bound {rule_of_three:.4f})."
                ),
            ),
            rule_of_three,
            0.0 if pilot_differ_rate is not None else None,
        )

    if max_allowed_loss > 0.0 and rule_of_three > max_allowed_loss:
        min_n = math.ceil(-math.log(alpha) / max_allowed_loss)
        return (
            GateCheck(
                name="sample_adequacy",
                verdict="cannot_tell",
                summary=(
                    f"Rule-of-Three bound {rule_of_three:.4f} exceeds max_allowed_loss "
                    f"{max_allowed_loss:.4f}; need at least {min_n} paired items."
                ),
            ),
            rule_of_three,
            None,
        )

    if pilot_differ_rate is None:
        return (
            GateCheck(
                name="sample_adequacy",
                verdict="ship",
                summary=(
                    f"Sample size total={total} satisfies Rule-of-Three upper bound "
                    f"{rule_of_three:.4f}."
                ),
            ),
            rule_of_three,
            None,
        )

    eff_loss = min(max_allowed_loss, pilot_differ_rate)
    pwr = paired_power(total, pilot_differ_rate, eff_loss, alpha=alpha)
    if pwr < min_power:
        return (
            GateCheck(
                name="sample_adequacy",
                verdict="cannot_tell",
                summary=(
                    f"Exact trinomial power {pwr:.3f} at total={total} is below target "
                    f"min_power={min_power:.2f}."
                ),
            ),
            rule_of_three,
            pwr,
        )
    return (
        GateCheck(
            name="sample_adequacy",
            verdict="ship",
            summary=f"Exact trinomial power {pwr:.3f} meets target min_power={min_power:.2f}.",
        ),
        rule_of_three,
        pwr,
    )


def _evaluate_invariants(
    invariant_failures: int,
    invariant_total: int,
    confidence: float,
) -> tuple[GateCheck, tuple[float, float]]:
    wilson_ci = wilson_interval(invariant_failures, invariant_total, confidence=confidence)
    if invariant_failures > 0:
        return (
            GateCheck(
                name="physical_invariants",
                verdict="hold",
                summary=(
                    f"Zero-tolerance physical gate blocked {invariant_failures}/{invariant_total} "
                    f"invariant violations (Wilson CI [{wilson_ci[0]:.4f}, {wilson_ci[1]:.4f}])."
                ),
            ),
            wilson_ci,
        )
    return (
        GateCheck(
            name="physical_invariants",
            verdict="ship",
            summary=(
                f"0/{invariant_total} physical invariant violations "
                f"(Wilson upper bound {wilson_ci[1]:.4f})."
            ),
        ),
        wilson_ci,
    )


def _evaluate_resources(
    speedup: float | None,
    min_speedup: float,
    peak_memory_mb: float | None,
    max_memory_mb: float | None,
    erased_bits: float | None,
    max_erased_bits: float | None,
) -> tuple[GateCheck, float | None]:
    violations: list[str] = []
    if speedup is not None and speedup < min_speedup:
        violations.append(f"speedup {speedup:.2f}x < min_speedup {min_speedup:.2f}x")
    if peak_memory_mb is not None and max_memory_mb is not None and peak_memory_mb > max_memory_mb:
        violations.append(
            f"peak_memory_mb {peak_memory_mb:.1f} > max_memory_mb {max_memory_mb:.1f}"
        )

    heat_j: float | None = None
    if erased_bits is not None:
        heat_j = landauer_heat_joules(erased_bits, 300.0)
        if max_erased_bits is not None and erased_bits > max_erased_bits:
            violations.append(
                f"erased_bits {erased_bits:.2f} > max_erased_bits {max_erased_bits:.2f}"
            )

    if violations:
        return (
            GateCheck(
                name="resource_envelope",
                verdict="hold",
                summary="Resource envelope violated: " + "; ".join(violations) + ".",
            ),
            heat_j,
        )
    return (
        GateCheck(
            name="resource_envelope",
            verdict="ship",
            summary="Hardware latency, memory, and Landauer bit-erasure limits satisfied.",
        ),
        heat_j,
    )


def decide_promotion(
    lost: int,
    gained: int,
    total: int,
    max_allowed_loss: float = 0.02,
    *,
    confidence: float = 0.95,
    invariant_failures: int = 0,
    invariant_total: int | None = None,
    pilot_differ_rate: float | None = None,
    min_power: float = 0.80,
    speedup: float | None = None,
    min_speedup: float = 1.0,
    peak_memory_mb: float | None = None,
    max_memory_mb: float | None = None,
    erased_bits: float | None = None,
    max_erased_bits: float | None = None,
    envelope: ResourceEnvelope | None = None,
) -> GateDecision:
    """Produce a three-way promotion decision (``"ship"``, ``"hold"``, ``"cannot_tell"``)."""
    if not (math.isfinite(max_allowed_loss) and 0.0 <= max_allowed_loss < 1.0):
        msg = f"max_allowed_loss must lie in [0, 1), got {max_allowed_loss}"
        raise ValueError(msg)
    if not (math.isfinite(min_power) and 0.0 < min_power < 1.0):
        msg = f"min_power must lie strictly in (0, 1), got {min_power}"
        raise ValueError(msg)

    tango_ci = paired_loss_interval(lost, gained, total, confidence=confidence)
    inv_n = total if invariant_total is None else invariant_total
    if inv_n <= 0 or not 0 <= invariant_failures <= inv_n:
        msg = f"Invalid invariant counts: failures={invariant_failures}, total={inv_n}"
        raise ValueError(msg)

    eff_min_speedup = envelope.min_speedup if envelope is not None else min_speedup
    eff_max_mem = (
        max_memory_mb
        if max_memory_mb is not None
        else (envelope.max_memory_mb if envelope is not None else None)
    )
    eff_max_bits = (
        max_erased_bits
        if max_erased_bits is not None
        else (envelope.max_erased_bits if envelope is not None else None)
    )

    alpha = 1.0 - confidence
    tango_check = _evaluate_tango_bound(tango_ci, max_allowed_loss)
    adequacy_check, rule_of_three, pwr = _evaluate_sample_adequacy(
        total,
        max_allowed_loss,
        alpha,
        pilot_differ_rate,
        min_power,
    )
    inv_check, inv_wilson = _evaluate_invariants(invariant_failures, inv_n, confidence)
    res_check, heat_j = _evaluate_resources(
        speedup,
        eff_min_speedup,
        peak_memory_mb,
        eff_max_mem,
        erased_bits,
        eff_max_bits,
    )

    checks = (tango_check, adequacy_check, inv_check, res_check)
    overall = max((c.verdict for c in checks), key=lambda v: _VERDICT_SEVERITY[v])
    return GateDecision(
        verdict=overall,
        loss_point_estimate=(lost - gained) / total,
        tango_ci=tango_ci,
        rule_of_three_upper=rule_of_three,
        sign_pvalue=sign_test_pvalue(lost, gained),
        invariant_failures=invariant_failures,
        invariant_wilson_ci=inv_wilson,
        achieved_power=pwr,
        landauer_min_joules_at_300k=heat_j,
        checks=checks,
        lean_certificates=TANGO_GATE_CERTIFICATES,
    )
