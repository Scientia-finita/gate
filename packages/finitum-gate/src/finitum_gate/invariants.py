# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0

"""Runtime domain-box guards, Second-Law physical invariants, and zero-untrusted fallback.

Every approximate surrogate or symbolically discovered law in ``finitum`` is valid only on
a bounded training hyperrectangle (:class:`BoxEnvelope`) and must obey constructive physical
laws on every call:

* **Maximum principle / state bounds** (:func:`check_within_bounds`),
* **Second-Law cooling / dissipation monotonicity** (:func:`check_monotone_nonincreasing`),
* **First-Law energy / mass conservation** (:func:`check_energy_conservation`),
* **Finite-speed causal light-cone propagation** (:func:`check_causal_cone`).

:class:`CertifiedPredictor` wraps an approximate ``surrogate_fn`` alongside an exact
``reference_solver_fn``. Whenever an input lies outside :class:`BoxEnvelope` or a surrogate
prediction fails any invariant (including ``NaN`` / ``Inf`` corruption or runtime arithmetic
exceptions), :class:`CertifiedPredictor` automatically falls back to ``reference_solver_fn``,
tags ``source = "exact_solver_fallback"`` with an exact reason code, records thread-safe
telemetry (:class:`SafeCallStats`), and attaches :class:`~finitum_core.LeanCertificateRef`
proof provenance.
"""

from __future__ import annotations

import math
import threading
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal, cast

from finitum_core import LeanCertificateRef, sha256_json

type PredictionSource = Literal["surrogate", "exact_solver_fallback"]
type FallbackReason = Literal["out_of_box", "invariant_violation", "surrogate_exception"]
type BoxInput = Mapping[str, float] | Sequence[float]

DEFAULT_INVARIANT_CERTIFICATES: tuple[LeanCertificateRef, ...] = (
    LeanCertificateRef(
        module="Finitum.CausalCone",
        theorem="causal_cone_finite_speed",
    ),
    LeanCertificateRef(
        module="Finitum.Gate",
        theorem="certified_fallback_zero_untrusted",
    ),
)


class PhysicalInvariantError(RuntimeError):
    """Raised if even the exact reference solver violates a mandatory physical invariant."""


@dataclass(frozen=True, slots=True)
class InvariantCheckResult:
    """Result of evaluating a pure-Python physical or thermodynamic invariant."""

    name: str
    passed: bool
    violation_margin: float
    detail: str

    def __bool__(self) -> bool:
        return self.passed


type InvariantFn[InT, OutT] = Callable[[InT, OutT], InvariantCheckResult | bool]


class BoxEnvelope:
    """Axis-aligned hyperrectangle certifying the training support of a surrogate model."""

    __slots__ = ("_bounds",)

    def __init__(self, bounds: Mapping[str, tuple[float, float]]) -> None:
        if not bounds:
            msg = "BoxEnvelope requires at least one named coordinate bound"
            raise ValueError(msg)
        validated: dict[str, tuple[float, float]] = {}
        for name, pair in bounds.items():
            lo_f = float(pair[0])
            hi_f = float(pair[1])
            if not (math.isfinite(lo_f) and math.isfinite(hi_f)) or lo_f > hi_f:
                msg = f"Invalid finite box interval [{lo_f}, {hi_f}] for {name!r}"
                raise ValueError(msg)
            validated[name] = (lo_f, hi_f)
        self._bounds = validated

    @property
    def bounds(self) -> dict[str, tuple[float, float]]:
        return dict(self._bounds)

    @property
    def dimension_names(self) -> tuple[str, ...]:
        return tuple(self._bounds)

    def inside(self, inputs: BoxInput) -> tuple[bool, list[str]]:
        """Check whether ``inputs`` lies inside ``[lo_i, hi_i]`` on every axis."""
        if isinstance(inputs, Mapping):
            return self._inside_mapping(inputs)
        return self._inside_sequence(inputs)

    def _inside_mapping(self, inputs: Mapping[str, float]) -> tuple[bool, list[str]]:
        outside: list[str] = []
        for name, (lo, hi) in self._bounds.items():
            if name not in inputs:
                outside.append(name)
                continue
            val = float(inputs[name])
            if not math.isfinite(val) or val < lo or val > hi:
                outside.append(name)
        return len(outside) == 0, outside

    def _inside_sequence(self, inputs: Sequence[float]) -> tuple[bool, list[str]]:
        if len(inputs) != len(self._bounds):
            msg = f"Expected {len(self._bounds)} coordinates, got {len(inputs)}"
            raise ValueError(msg)
        outside: list[str] = []
        for (name, (lo, hi)), raw_val in zip(self._bounds.items(), inputs, strict=True):
            val = float(raw_val)
            if not math.isfinite(val) or val < lo or val > hi:
                outside.append(name)
        return len(outside) == 0, outside


def _validate_nonneg_tol(tol: float, name: str = "tol") -> None:
    if not math.isfinite(tol) or tol < 0.0:
        msg = f"{name} must be finite and non-negative, got {tol}"
        raise ValueError(msg)


def _as_float_list(values: Sequence[float] | float) -> list[float]:
    if isinstance(values, (int, float)):
        return [float(values)]
    return [float(x) for x in values]


def check_within_bounds(
    values: Sequence[float] | float,
    lower: float,
    upper: float,
    *,
    tol: float = 0.0,
) -> InvariantCheckResult:
    """Verify maximum-principle state bounds ``lower - tol <= v <= upper + tol``."""
    if not (math.isfinite(lower) and math.isfinite(upper)) or lower > upper:
        msg = f"Invalid bounds lower={lower}, upper={upper}"
        raise ValueError(msg)
    _validate_nonneg_tol(tol)

    seq = _as_float_list(values)
    if not seq:
        return InvariantCheckResult(
            "within_bounds", passed=True, violation_margin=0.0, detail="empty"
        )
    if not all(math.isfinite(v) for v in seq):
        return InvariantCheckResult(
            "within_bounds",
            passed=False,
            violation_margin=math.inf,
            detail="non-finite value detected",
        )

    max_excess = max(max(lower - v, v - upper, 0.0) for v in seq)
    passed = max_excess <= tol
    return InvariantCheckResult(
        name="within_bounds",
        passed=passed,
        violation_margin=max_excess,
        detail=f"max_bound_excess={max_excess:.6g} (tol={tol:.6g})",
    )


def check_monotone_nonincreasing(
    series: Sequence[float],
    *,
    tol: float = 0.0,
) -> InvariantCheckResult:
    """Verify Second-Law cooling / free-energy monotonicity ``series[i + 1] - series[i] <= tol``."""
    _validate_nonneg_tol(tol)
    seq = [float(x) for x in series]
    if not all(math.isfinite(v) for v in seq):
        return InvariantCheckResult(
            "monotone_nonincreasing",
            passed=False,
            violation_margin=math.inf,
            detail="non-finite value in trajectory",
        )
    if len(seq) < 2:
        return InvariantCheckResult(
            "monotone_nonincreasing",
            passed=True,
            violation_margin=0.0,
            detail="trivial length < 2",
        )

    max_rise = max(0.0, *(seq[idx + 1] - seq[idx] for idx in range(len(seq) - 1)))
    passed = max_rise <= tol
    return InvariantCheckResult(
        name="monotone_nonincreasing",
        passed=passed,
        violation_margin=max_rise,
        detail=f"max_step_increase={max_rise:.6g} (tol={tol:.6g})",
    )


def check_energy_conservation(
    initial_energy: float,
    stored_energy: float,
    boundary_flux_out: float = 0.0,
    *,
    reference_scale: float | None = None,
    rel_tol: float = 0.02,
    abs_tol: float = 1e-9,
) -> InvariantCheckResult:
    """Verify First-Law balance ``|E_init - E_stored - Q_out| <= max(abs_tol, rel_tol * scale)``."""
    _validate_nonneg_tol(rel_tol, "rel_tol")
    _validate_nonneg_tol(abs_tol, "abs_tol")
    scale = (
        float(reference_scale)
        if reference_scale is not None
        else max(abs(float(initial_energy)), 1.0)
    )
    if not math.isfinite(scale) or scale <= 0.0:
        msg = f"reference_scale must be finite and strictly positive, got {reference_scale}"
        raise ValueError(msg)

    terms = (float(initial_energy), float(stored_energy), float(boundary_flux_out))
    if not all(math.isfinite(x) for x in terms):
        return InvariantCheckResult(
            "energy_conservation",
            passed=False,
            violation_margin=math.inf,
            detail="non-finite energy term",
        )

    residual = abs(terms[0] - terms[1] - terms[2])
    if residual <= abs_tol:
        return InvariantCheckResult(
            "energy_conservation",
            passed=True,
            violation_margin=0.0,
            detail=f"abs_residual={residual:.6g} <= abs_tol={abs_tol:.6g}",
        )
    rel_residual = residual / scale
    passed = rel_residual <= rel_tol
    return InvariantCheckResult(
        name="energy_conservation",
        passed=passed,
        violation_margin=rel_residual,
        detail=f"rel_residual={rel_residual:.6g} (rel_tol={rel_tol:.6g})",
    )


def _active_causal_distances(
    distances: list[float],
    support_values: Sequence[float] | None,
    zero_tol: float,
) -> list[float] | None:
    if support_values is None:
        return [abs(d) for d in distances]
    sup = [float(s) for s in support_values]
    if len(sup) != len(distances):
        msg = f"support_values length {len(sup)} != distances length {len(distances)}"
        raise ValueError(msg)
    if not all(math.isfinite(s) for s in sup):
        return None
    return [abs(d) for d, s in zip(distances, sup, strict=True) if abs(s) > zero_tol]


def check_causal_cone(
    perturbation_distances: Sequence[float] | float,
    elapsed_steps: float,
    max_speed: float = 1.0,
    *,
    support_values: Sequence[float] | None = None,
    zero_tol: float = 1e-12,
    radius_tol: float = 0.0,
) -> InvariantCheckResult:
    """Verify finite-speed causal cone ``|x - x_0| <= max_speed * elapsed_steps + radius_tol``."""
    _validate_nonneg_tol(elapsed_steps, "elapsed_steps")
    _validate_nonneg_tol(max_speed, "max_speed")
    _validate_nonneg_tol(zero_tol, "zero_tol")
    _validate_nonneg_tol(radius_tol, "radius_tol")

    dists = _as_float_list(perturbation_distances)
    if not all(math.isfinite(d) for d in dists):
        return InvariantCheckResult(
            "causal_cone",
            passed=False,
            violation_margin=math.inf,
            detail="non-finite perturbation distance",
        )

    active = _active_causal_distances(dists, support_values, zero_tol)
    if active is None:
        return InvariantCheckResult(
            "causal_cone",
            passed=False,
            violation_margin=math.inf,
            detail="non-finite support amplitude",
        )

    cone_radius = max_speed * elapsed_steps
    max_overrun = max((d - cone_radius for d in active), default=0.0)
    excess = max(0.0, max_overrun)
    passed = excess <= radius_tol
    return InvariantCheckResult(
        name="causal_cone",
        passed=passed,
        violation_margin=excess,
        detail=f"cone_excess={excess:.6g} over radius={cone_radius:.6g}",
    )


@dataclass(frozen=True, slots=True)
class SafeCallStats:
    """Immutable telemetry snapshot proving zero untrusted surrogate outputs."""

    total_calls: int
    surrogate_accepts: int
    exact_fallbacks: int
    out_of_box_fallbacks: int
    invariant_fallbacks: int
    surrogate_error_fallbacks: int
    untrusted_outputs_returned: int = 0

    @property
    def fallback_rate(self) -> float:
        return 0.0 if self.total_calls == 0 else self.exact_fallbacks / self.total_calls


@dataclass(frozen=True, slots=True)
class CertifiedPrediction[OutT]:
    """Verified prediction envelope linking runtime fallback telemetry to Lean 4 certificates."""

    output: OutT
    source: PredictionSource
    fallback_reason: FallbackReason | None
    out_of_box_dims: tuple[str, ...]
    failed_invariants: tuple[str, ...]
    lean_certificates: tuple[LeanCertificateRef, ...]
    certificate_digest_sha256: str


def _normalize_checkers[InT, OutT](
    checks: Sequence[InvariantFn[InT, OutT]] | Mapping[str, InvariantFn[InT, OutT]],
) -> tuple[tuple[str, InvariantFn[InT, OutT]], ...]:
    if isinstance(checks, Mapping):
        return tuple((name, fn) for name, fn in checks.items())
    named: list[tuple[str, InvariantFn[InT, OutT]]] = []
    for idx, fn in enumerate(checks):
        raw_name = getattr(fn, "__name__", "")
        label = raw_name if raw_name and raw_name != "<lambda>" else f"invariant_{idx}"
        named.append((label, fn))
    return tuple(named)


def _default_project_input[InT](inputs: InT, expected_dim: int) -> BoxInput:
    if isinstance(inputs, Mapping):
        return cast("Mapping[str, float]", inputs)
    if isinstance(inputs, Sequence) and not isinstance(inputs, (str, bytes, bytearray)):
        return cast("Sequence[float]", inputs)
    if isinstance(inputs, (int, float)) and expected_dim == 1:
        return (float(inputs),)
    msg = (
        f"Cannot project input of type {type(inputs).__name__} onto BoxEnvelope; "
        "supply an explicit input_projector callable."
    )
    raise TypeError(msg)


class CertifiedPredictor[InT, OutT]:
    """Zero-untrusted-output runtime guard wrapping ``surrogate_fn`` and ``reference_solver_fn``."""

    def __init__(
        self,
        *,
        surrogate_fn: Callable[[InT], OutT],
        reference_solver_fn: Callable[[InT], OutT],
        box: BoxEnvelope,
        invariant_checks: Sequence[InvariantFn[InT, OutT]] | Mapping[str, InvariantFn[InT, OutT]],
        input_projector: Callable[[InT], BoxInput] | None = None,
        lean_certificates: tuple[LeanCertificateRef, ...] = DEFAULT_INVARIANT_CERTIFICATES,
        verify_reference: bool = True,
    ) -> None:
        self._surrogate_fn = surrogate_fn
        self._reference_solver_fn = reference_solver_fn
        self._box = box
        self._checks = _normalize_checkers(invariant_checks)
        self._input_projector = input_projector
        self._lean_certificates = lean_certificates
        self._verify_reference = verify_reference
        self._cert_digest = sha256_json(
            [
                {
                    "module": cert.module,
                    "theorem": cert.theorem,
                    "uses_classical_choice": cert.uses_classical_choice,
                }
                for cert in lean_certificates
            ]
        )
        self._lock = threading.Lock()
        self._total_calls = 0
        self._surrogate_accepts = 0
        self._out_of_box_fallbacks = 0
        self._invariant_fallbacks = 0
        self._surrogate_error_fallbacks = 0

    @property
    def box(self) -> BoxEnvelope:
        return self._box

    @property
    def lean_certificates(self) -> tuple[LeanCertificateRef, ...]:
        return self._lean_certificates

    def stats(self) -> SafeCallStats:
        """Return a thread-safe snapshot of runtime surrogate vs fallback counts."""
        with self._lock:
            fallbacks = (
                self._out_of_box_fallbacks
                + self._invariant_fallbacks
                + self._surrogate_error_fallbacks
            )
            return SafeCallStats(
                total_calls=self._total_calls,
                surrogate_accepts=self._surrogate_accepts,
                exact_fallbacks=fallbacks,
                out_of_box_fallbacks=self._out_of_box_fallbacks,
                invariant_fallbacks=self._invariant_fallbacks,
                surrogate_error_fallbacks=self._surrogate_error_fallbacks,
                untrusted_outputs_returned=0,
            )

    def _evaluate_invariants(self, inputs: InT, output: OutT) -> tuple[str, ...]:
        failed: list[str] = []
        for fallback_label, check_fn in self._checks:
            outcome = check_fn(inputs, output)
            if isinstance(outcome, InvariantCheckResult):
                if not outcome.passed:
                    label = (
                        outcome.name if fallback_label.startswith("invariant_") else fallback_label
                    )
                    failed.append(label)
            elif not outcome:
                failed.append(fallback_label)
        return tuple(failed)

    def _run_verified_reference(self, inputs: InT) -> OutT:
        exact_out = self._reference_solver_fn(inputs)
        if self._verify_reference:
            ref_failures = self._evaluate_invariants(inputs, exact_out)
            if ref_failures:
                msg = f"Reference solver violated physical invariants: {', '.join(ref_failures)}"
                raise PhysicalInvariantError(msg)
        return exact_out

    def _record_outcome(self, reason: FallbackReason | None) -> None:
        with self._lock:
            self._total_calls += 1
            if reason is None:
                self._surrogate_accepts += 1
            elif reason == "out_of_box":
                self._out_of_box_fallbacks += 1
            elif reason == "invariant_violation":
                self._invariant_fallbacks += 1
            else:
                self._surrogate_error_fallbacks += 1

    def _wrap(
        self,
        output: OutT,
        source: PredictionSource,
        reason: FallbackReason | None,
        out_of_box_dims: tuple[str, ...],
        failed_invariants: tuple[str, ...],
    ) -> CertifiedPrediction[OutT]:
        self._record_outcome(reason)
        return CertifiedPrediction(
            output=output,
            source=source,
            fallback_reason=reason,
            out_of_box_dims=out_of_box_dims,
            failed_invariants=failed_invariants,
            lean_certificates=self._lean_certificates,
            certificate_digest_sha256=self._cert_digest,
        )

    def predict(self, inputs: InT) -> CertifiedPrediction[OutT]:
        """Evaluate ``inputs`` with guaranteed domain-box and physical-invariant certification."""
        projected = (
            self._input_projector(inputs)
            if self._input_projector is not None
            else _default_project_input(inputs, len(self._box.dimension_names))
        )
        in_box, outside_dims = self._box.inside(projected)
        if not in_box:
            exact = self._run_verified_reference(inputs)
            return self._wrap(
                exact,
                "exact_solver_fallback",
                "out_of_box",
                tuple(outside_dims),
                (),
            )

        try:
            surrogate_out = self._surrogate_fn(inputs)
        except (ArithmeticError, LookupError, RuntimeError, TypeError, ValueError):
            exact = self._run_verified_reference(inputs)
            return self._wrap(
                exact,
                "exact_solver_fallback",
                "surrogate_exception",
                (),
                (),
            )

        failed = self._evaluate_invariants(inputs, surrogate_out)
        if failed:
            exact = self._run_verified_reference(inputs)
            return self._wrap(
                exact,
                "exact_solver_fallback",
                "invariant_violation",
                (),
                failed,
            )

        return self._wrap(surrogate_out, "surrogate", None, (), ())

    def __call__(self, inputs: InT) -> CertifiedPrediction[OutT]:
        return self.predict(inputs)

    def audit_metadata(self) -> dict[str, Any]:
        """Return deterministic dictionary summary suitable for MCP/HTTP introspection."""
        snap = self.stats()
        return {
            "training_box": self._box.bounds,
            "invariant_names": [name for name, _ in self._checks],
            "certificate_digest_sha256": self._cert_digest,
            "stats": {
                "total_calls": snap.total_calls,
                "surrogate_accepts": snap.surrogate_accepts,
                "exact_fallbacks": snap.exact_fallbacks,
                "out_of_box_fallbacks": snap.out_of_box_fallbacks,
                "invariant_fallbacks": snap.invariant_fallbacks,
                "surrogate_error_fallbacks": snap.surrogate_error_fallbacks,
                "untrusted_outputs_returned": snap.untrusted_outputs_returned,
                "fallback_rate": snap.fallback_rate,
            },
        }
