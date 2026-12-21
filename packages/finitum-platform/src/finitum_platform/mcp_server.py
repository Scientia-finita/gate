# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0

"""Stateless MCP v2 JSON-RPC 2.0 scientific tool server backed by ``finitum_core``
and ``finitum_gate.CertifiedPredictor`` with zero untrusted surrogate outputs.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from fractions import Fraction
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from finitum_core import (
    BF16,
    FP16,
    FP32,
    FP64,
    TF32,
    Dimension,
    FloatFormat,
    QuantitySpec,
    analyze_addition,
    buckingham_pi_basis,
    sha256_json,
)
from finitum_gate import (
    BoxEnvelope,
    BoxInput,
    CertifiedPredictor,
    InvariantCheckResult,
    SafeCallStats,
    check_causal_cone,
    check_energy_conservation,
    check_monotone_nonincreasing,
    check_within_bounds,
    decide_promotion,
)

MCP_PROTOCOL_VERSION = "2025-03-26"

_FLOAT_FORMATS: dict[str, FloatFormat] = {
    "binary64": FP64,
    "binary32": FP32,
    "tensorfloat32": TF32,
    "bfloat16": BF16,
    "binary16": FP16,
}

type FormatName = Literal["binary64", "binary32", "tensorfloat32", "bfloat16", "binary16"]


def _ensure_finite(val: float) -> float:
    if not math.isfinite(val):
        msg = "Floating-point argument must be finite (NaN/Inf forbidden)."
        raise ValueError(msg)
    return val


class PrecisionAuditArgs(BaseModel):
    """Validated inputs for ``check_precision_stagnation``."""

    model_config = ConfigDict(extra="forbid")

    background: float
    perturbation: float
    format_name: FormatName = "binary32"

    @field_validator("background", "perturbation")
    @classmethod
    def _check_finite(cls, value: float) -> float:
        return _ensure_finite(value)


class QuantityDimensionArgs(BaseModel):
    """Single physical quantity with exact integer/rational SI dimension exponents."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1, max_length=64)
    length: int | str = 0
    mass: int | str = 0
    time: int | str = 0
    temperature: int | str = 0
    current: int | str = 0
    amount: int | str = 0
    luminosity: int | str = 0


class BuckinghamPiArgs(BaseModel):
    """Validated inputs for ``derive_buckingham_pi``."""

    model_config = ConfigDict(extra="forbid")

    quantities: list[QuantityDimensionArgs] = Field(min_length=1, max_length=32)
    values: dict[str, float] | None = None

    @field_validator("values")
    @classmethod
    def _check_values_finite(cls, mapping: dict[str, float] | None) -> dict[str, float] | None:
        if mapping is not None:
            for val in mapping.values():
                _ensure_finite(val)
        return mapping


class SurrogateEvalArgs(BaseModel):
    """Validated inputs for ``evaluate_certified_surrogate``."""

    model_config = ConfigDict(extra="forbid")

    initial_temp: float
    ambient_temp: float = 300.0
    diffusivity: float = 0.25
    dt: float = 0.1
    steps: int = Field(default=6, ge=1, le=64)
    max_wave_speed: float = Field(default=1.0, gt=0.0)
    candidate_trajectory: list[float] | None = None
    candidate_flux_out: float | None = None
    perturbation_distances: list[float] | None = None
    candidate_support: list[float] | None = None

    @field_validator("initial_temp", "ambient_temp", "diffusivity", "dt", "max_wave_speed")
    @classmethod
    def _check_scalars_finite(cls, value: float) -> float:
        return _ensure_finite(value)

    @field_validator("candidate_flux_out")
    @classmethod
    def _check_optional_flux(cls, value: float | None) -> float | None:
        return None if value is None else _ensure_finite(value)


class PromotionGateArgs(BaseModel):
    """Validated inputs for ``evaluate_promotion_gate``."""

    model_config = ConfigDict(extra="forbid")

    lost: int = Field(ge=0)
    gained: int = Field(ge=0)
    total: int = Field(ge=1)
    max_allowed_loss: float = Field(default=0.02, ge=0.0, lt=1.0)
    confidence: float = Field(default=0.95, gt=0.0, lt=1.0)
    invariant_failures: int = Field(default=0, ge=0)
    pilot_differ_rate: float | None = Field(default=None, gt=0.0, le=1.0)
    min_power: float = Field(default=0.80, gt=0.0, lt=1.0)
    speedup: float | None = None
    min_speedup: float = Field(default=1.0, gt=0.0)
    peak_memory_mb: float | None = None
    max_memory_mb: float | None = None
    erased_bits: float | None = Field(default=None, ge=0.0)
    max_erased_bits: float | None = Field(default=None, ge=0.0)


@dataclass(frozen=True, slots=True)
class ThermalQuery:
    """Normalized physical query projected onto :class:`CertifiedPredictor`."""

    initial_temp: float
    ambient_temp: float
    diffusivity: float
    dt: float
    steps: int
    max_wave_speed: float
    candidate_trajectory: tuple[float, ...] | None
    candidate_flux_out: float | None
    perturbation_distances: tuple[float, ...] | None
    candidate_support: tuple[float, ...] | None = None


@dataclass(frozen=True, slots=True)
class ThermalPrediction:
    """Trajectory and energy-balance state certified against thermodynamic laws."""

    trajectory: tuple[float, ...]
    stored_energy: float
    boundary_flux_out: float
    spatial_support: tuple[float, ...] = ()


_THERMAL_TRAINING_BOX = BoxEnvelope(
    {
        "initial_temp": (250.0, 1200.0),
        "ambient_temp": (200.0, 400.0),
        "diffusivity": (0.01, 2.0),
        "dt": (0.001, 1.0),
    }
)


def _project_thermal_query(query: ThermalQuery) -> BoxInput:
    return {
        "initial_temp": query.initial_temp,
        "ambient_temp": query.ambient_temp,
        "diffusivity": query.diffusivity,
        "dt": query.dt,
    }


def _causal_exact_support(query: ThermalQuery, amplitude: float) -> tuple[float, ...]:
    if query.perturbation_distances is None:
        return ()
    cone_radius = query.max_wave_speed * float(query.steps) * max(0.0, query.dt)
    return tuple(
        amplitude if abs(dist) <= cone_radius else 0.0 for dist in query.perturbation_distances
    )


def _exact_thermal_solver(query: ThermalQuery) -> ThermalPrediction:
    """Exact dissipative exponential relaxation reference solver."""
    rate = max(0.0, query.diffusivity)
    step_dt = max(0.0, query.dt)
    traj = tuple(
        query.ambient_temp
        + (query.initial_temp - query.ambient_temp) * math.exp(-rate * idx * step_dt)
        for idx in range(query.steps + 1)
    )
    final_temp = traj[-1]
    flux_out = query.initial_temp - final_temp
    support = _causal_exact_support(query, abs(final_temp - query.ambient_temp))
    return ThermalPrediction(
        trajectory=traj,
        stored_energy=final_temp,
        boundary_flux_out=flux_out,
        spatial_support=support,
    )


def _pade_thermal_surrogate(query: ThermalQuery) -> ThermalPrediction:
    """Fast rational Padé (1,1) surrogate or caller-supplied candidate trajectory."""
    if query.candidate_trajectory is not None:
        if len(query.candidate_trajectory) != query.steps + 1:
            msg = "candidate_trajectory length must equal steps + 1"
            raise ValueError(msg)
        final_val = query.candidate_trajectory[-1]
        flux = (
            query.candidate_flux_out
            if query.candidate_flux_out is not None
            else (query.initial_temp - final_val)
        )
        support = (
            query.candidate_support
            if query.candidate_support is not None
            else _causal_exact_support(query, abs(final_val - query.ambient_temp))
        )
        return ThermalPrediction(
            trajectory=query.candidate_trajectory,
            stored_energy=final_val,
            boundary_flux_out=flux,
            spatial_support=support,
        )

    z = query.diffusivity * query.dt
    factor = (1.0 - 0.5 * z) / (1.0 + 0.5 * z)
    traj = tuple(
        query.ambient_temp + (query.initial_temp - query.ambient_temp) * (factor**idx)
        for idx in range(query.steps + 1)
    )
    final_temp = traj[-1]
    support = (
        query.candidate_support
        if query.candidate_support is not None
        else _causal_exact_support(query, abs(final_temp - query.ambient_temp))
    )
    return ThermalPrediction(
        trajectory=traj,
        stored_energy=final_temp,
        boundary_flux_out=query.initial_temp - final_temp,
        spatial_support=support,
    )


def _check_thermal_bounds(query: ThermalQuery, pred: ThermalPrediction) -> InvariantCheckResult:
    lo = min(query.initial_temp, query.ambient_temp)
    hi = max(query.initial_temp, query.ambient_temp)
    return check_within_bounds(pred.trajectory, lo, hi, tol=1e-9)


def _check_second_law_dissipation(
    query: ThermalQuery,
    pred: ThermalPrediction,
) -> InvariantCheckResult:
    lyapunov_excess = [abs(temp - query.ambient_temp) for temp in pred.trajectory]
    monotone_lyapunov = check_monotone_nonincreasing(lyapunov_excess, tol=1e-9)
    if not monotone_lyapunov.passed:
        return monotone_lyapunov
    if query.initial_temp >= query.ambient_temp:
        return check_monotone_nonincreasing(pred.trajectory, tol=1e-9)
    negated = [-temp for temp in pred.trajectory]
    return check_monotone_nonincreasing(negated, tol=1e-9)


def _check_first_law_balance(
    query: ThermalQuery,
    pred: ThermalPrediction,
) -> InvariantCheckResult:
    return check_energy_conservation(
        initial_energy=query.initial_temp,
        stored_energy=pred.stored_energy,
        boundary_flux_out=pred.boundary_flux_out,
        rel_tol=0.01,
        abs_tol=1e-8,
    )


def _check_causal_propagation(
    query: ThermalQuery,
    pred: ThermalPrediction,
) -> InvariantCheckResult:
    if query.perturbation_distances is None:
        return InvariantCheckResult(
            name="causal_cone",
            passed=True,
            violation_margin=0.0,
            detail="local point trajectory",
        )
    if len(query.perturbation_distances) != len(pred.spatial_support):
        return InvariantCheckResult(
            name="causal_cone",
            passed=False,
            violation_margin=math.inf,
            detail="spatial_support length mismatch",
        )
    return check_causal_cone(
        query.perturbation_distances,
        elapsed_steps=float(query.steps) * max(0.0, query.dt),
        max_speed=query.max_wave_speed,
        support_values=pred.spatial_support,
    )


def build_default_certified_predictor() -> CertifiedPredictor[ThermalQuery, ThermalPrediction]:
    """Construct the certified dissipative surrogate guard with exact fallback."""
    return CertifiedPredictor(
        surrogate_fn=_pade_thermal_surrogate,
        reference_solver_fn=_exact_thermal_solver,
        box=_THERMAL_TRAINING_BOX,
        invariant_checks={
            "maximum_principle_bounds": _check_thermal_bounds,
            "second_law_monotonicity": _check_second_law_dissipation,
            "first_law_conservation": _check_first_law_balance,
            "causal_light_cone": _check_causal_propagation,
        },
        input_projector=_project_thermal_query,
    )


def execute_precision_audit(args: PrecisionAuditArgs) -> dict[str, Any]:
    fmt = _FLOAT_FORMATS[args.format_name]
    diag = analyze_addition(args.background, args.perturbation, fmt=fmt)
    payload: dict[str, Any] = {
        "format_name": diag.format_name,
        "significand_bits": diag.significand_bits,
        "ulp_rational": f"{diag.ulp.numerator}/{diag.ulp.denominator}",
        "ulp_float": float(diag.ulp),
        "half_ulp_float": float(diag.half_ulp),
        "stagnates": diag.stagnates,
        "retained_perturbation_bits": diag.retained_perturbation_bits,
        "erased_bits_vs_fp64": diag.erased_bits_vs_fp64,
        "landauer_min_joules_at_300k": diag.landauer_min_joules_at_300k,
    }
    payload["provenance_sha256"] = sha256_json(payload)
    return payload


def execute_buckingham_pi(args: BuckinghamPiArgs) -> dict[str, Any]:
    specs = [
        QuantitySpec(
            name=item.name,
            dimension=Dimension(
                length=Fraction(item.length),
                mass=Fraction(item.mass),
                time=Fraction(item.time),
                temperature=Fraction(item.temperature),
                current=Fraction(item.current),
                amount=Fraction(item.amount),
                luminosity=Fraction(item.luminosity),
            ),
        )
        for item in args.quantities
    ]
    groups = buckingham_pi_basis(specs)
    serialized: list[dict[str, Any]] = []
    for grp in groups:
        entry: dict[str, Any] = {
            "exponents": grp.exponents,
            "monomial": grp.format_monomial(),
        }
        if args.values is not None and all(name in args.values for name in grp.exponents):
            entry["value"] = grp.evaluate(args.values)
        serialized.append(entry)
    payload: dict[str, Any] = {"pi_groups": serialized, "count": len(serialized)}
    payload["provenance_sha256"] = sha256_json(payload)
    return payload


def execute_certified_surrogate(
    args: SurrogateEvalArgs,
    predictor: CertifiedPredictor[ThermalQuery, ThermalPrediction],
) -> dict[str, Any]:
    query = ThermalQuery(
        initial_temp=args.initial_temp,
        ambient_temp=args.ambient_temp,
        diffusivity=args.diffusivity,
        dt=args.dt,
        steps=args.steps,
        max_wave_speed=args.max_wave_speed,
        candidate_trajectory=(
            None if args.candidate_trajectory is None else tuple(args.candidate_trajectory)
        ),
        candidate_flux_out=args.candidate_flux_out,
        perturbation_distances=(
            None if args.perturbation_distances is None else tuple(args.perturbation_distances)
        ),
        candidate_support=(
            None if args.candidate_support is None else tuple(args.candidate_support)
        ),
    )
    cert = predictor.predict(query)
    stats = predictor.stats()
    return {
        "trajectory": list(cert.output.trajectory),
        "stored_energy": cert.output.stored_energy,
        "boundary_flux_out": cert.output.boundary_flux_out,
        "source": cert.source,
        "fallback_reason": cert.fallback_reason,
        "out_of_box_dims": list(cert.out_of_box_dims),
        "failed_invariants": list(cert.failed_invariants),
        "certificate_digest_sha256": cert.certificate_digest_sha256,
        "lean_certificates": [
            {
                "module": ref.module,
                "theorem": ref.theorem,
                "uses_classical_choice": ref.uses_classical_choice,
            }
            for ref in cert.lean_certificates
        ],
        "untrusted_outputs_returned": stats.untrusted_outputs_returned,
    }


def execute_promotion_gate(args: PromotionGateArgs) -> dict[str, Any]:
    decision = decide_promotion(
        lost=args.lost,
        gained=args.gained,
        total=args.total,
        max_allowed_loss=args.max_allowed_loss,
        confidence=args.confidence,
        invariant_failures=args.invariant_failures,
        pilot_differ_rate=args.pilot_differ_rate,
        min_power=args.min_power,
        speedup=args.speedup,
        min_speedup=args.min_speedup,
        peak_memory_mb=args.peak_memory_mb,
        max_memory_mb=args.max_memory_mb,
        erased_bits=args.erased_bits,
        max_erased_bits=args.max_erased_bits,
    )
    payload: dict[str, Any] = {
        "verdict": decision.verdict,
        "loss_point_estimate": decision.loss_point_estimate,
        "tango_ci": [decision.tango_ci[0], decision.tango_ci[1]],
        "rule_of_three_upper": decision.rule_of_three_upper,
        "sign_pvalue": decision.sign_pvalue,
        "invariant_failures": decision.invariant_failures,
        "invariant_wilson_ci": [
            decision.invariant_wilson_ci[0],
            decision.invariant_wilson_ci[1],
        ],
        "achieved_power": decision.achieved_power,
        "landauer_min_joules_at_300k": decision.landauer_min_joules_at_300k,
        "checks": [
            {"name": chk.name, "verdict": chk.verdict, "summary": chk.summary}
            for chk in decision.checks
        ],
        "lean_certificates": [
            {
                "module": ref.module,
                "theorem": ref.theorem,
                "uses_classical_choice": ref.uses_classical_choice,
            }
            for ref in decision.lean_certificates
        ],
    }
    payload["provenance_sha256"] = sha256_json(payload)
    return payload


def _tool_descriptor(
    name: str,
    description: str,
    schema: dict[str, Any],
) -> dict[str, Any]:
    return {
        "name": name,
        "description": description,
        "inputSchema": schema,
        "annotations": {
            "readOnlyHint": True,
            "idempotentHint": True,
            "destructiveHint": False,
            "openWorldHint": False,
        },
    }


def _jsonrpc_error(req_id: Any, code: int, message: str) -> dict[str, Any]:
    return {
        "jsonrpc": "2.0",
        "id": req_id,
        "error": {"code": code, "message": message},
    }


def _mcp_tool_result(payload: dict[str, Any], *, is_error: bool = False) -> dict[str, Any]:
    return {
        "content": [
            {
                "type": "text",
                "text": json.dumps(payload, sort_keys=True),
            }
        ],
        "structuredContent": payload,
        "isError": is_error,
    }


class StatelessMcpServer:
    """Stateless MCP v2 JSON-RPC 2.0 handler with certified physical fallback."""

    def __init__(
        self,
        predictor: CertifiedPredictor[ThermalQuery, ThermalPrediction] | None = None,
    ) -> None:
        self._predictor = predictor or build_default_certified_predictor()
        self._tools = (
            _tool_descriptor(
                "check_precision_stagnation",
                "Audit exact IEEE-754 addition stagnation deadzones and Landauer erasure heat.",
                PrecisionAuditArgs.model_json_schema(),
            ),
            _tool_descriptor(
                "derive_buckingham_pi",
                "Derive exact rational Buckingham Pi dimensionless groups over Q via RREF.",
                BuckinghamPiArgs.model_json_schema(),
            ),
            _tool_descriptor(
                "evaluate_certified_surrogate",
                "Evaluate dissipative thermal surrogate with BoxEnvelope + Second-Law fallback.",
                SurrogateEvalArgs.model_json_schema(),
            ),
            _tool_descriptor(
                "evaluate_promotion_gate",
                "Compute three-way Tango (1998) + exact trinomial power promotion verdict.",
                PromotionGateArgs.model_json_schema(),
            ),
        )

    @property
    def predictor(self) -> CertifiedPredictor[ThermalQuery, ThermalPrediction]:
        return self._predictor

    def stats(self) -> SafeCallStats:
        return self._predictor.stats()

    def _dispatch_tool(self, tool_name: str, raw_args: dict[str, Any]) -> dict[str, Any]:
        if tool_name == "check_precision_stagnation":
            return execute_precision_audit(PrecisionAuditArgs.model_validate(raw_args))
        if tool_name == "derive_buckingham_pi":
            return execute_buckingham_pi(BuckinghamPiArgs.model_validate(raw_args))
        if tool_name == "evaluate_certified_surrogate":
            parsed = SurrogateEvalArgs.model_validate(raw_args)
            return execute_certified_surrogate(parsed, self._predictor)
        if tool_name == "evaluate_promotion_gate":
            return execute_promotion_gate(PromotionGateArgs.model_validate(raw_args))
        msg = f"Unknown MCP tool: {tool_name!r}"
        raise KeyError(msg)

    def _handle_tools_call(self, req_id: Any, params: Any) -> dict[str, Any]:
        if not isinstance(params, dict):
            return _jsonrpc_error(req_id, -32602, "Invalid params: expected JSON object.")
        tool_name = params.get("name")
        raw_args = params.get("arguments", {})
        if not isinstance(tool_name, str) or not tool_name:
            return _jsonrpc_error(req_id, -32602, "Invalid params: missing tool 'name'.")
        if not isinstance(raw_args, dict):
            return _jsonrpc_error(
                req_id,
                -32602,
                "Invalid params: tool 'arguments' must be a JSON object.",
            )
        try:
            structured = self._dispatch_tool(tool_name, raw_args)
        except KeyError as exc:
            return _jsonrpc_error(req_id, -32602, str(exc))
        except (ValidationError, ValueError) as exc:
            err_payload = {
                "error": str(exc),
                "tool": tool_name,
                "untrusted_outputs_returned": 0,
            }
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": _mcp_tool_result(err_payload, is_error=True),
            }
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": _mcp_tool_result(structured, is_error=False),
        }

    def _dispatch_rpc_method(
        self,
        req_id: Any,
        method: str,
        params: Any,
    ) -> dict[str, Any]:
        if method == "initialize":
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "protocolVersion": MCP_PROTOCOL_VERSION,
                    "capabilities": {"tools": {"listChanged": False}},
                    "serverInfo": {"name": "finitum-mcp-v2", "version": "0.1.0"},
                },
            }
        if method == "ping":
            return {"jsonrpc": "2.0", "id": req_id, "result": {}}
        if method == "tools/list":
            return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": list(self._tools)}}
        if method == "tools/call":
            return self._handle_tools_call(req_id, params)
        return _jsonrpc_error(req_id, -32601, f"Method not found: {method}")

    def handle_request(self, request_obj: Any) -> dict[str, Any] | None:
        """Process one decoded JSON-RPC 2.0 request or notification statelessly."""
        if not isinstance(request_obj, dict) or request_obj.get("jsonrpc") != "2.0":
            return _jsonrpc_error(None, -32600, "Invalid JSON-RPC 2.0 request envelope.")
        method = request_obj.get("method")
        if not isinstance(method, str) or not method:
            return _jsonrpc_error(request_obj.get("id"), -32600, "Missing JSON-RPC method.")
        if "id" not in request_obj:
            return None
        return self._dispatch_rpc_method(request_obj.get("id"), method, request_obj.get("params"))

    def handle_json_bytes(self, raw_body: bytes) -> dict[str, Any] | None:
        """Decode raw UTF-8 JSON bytes and dispatch through :meth:`handle_request`."""
        try:
            decoded = json.loads(raw_body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            return _jsonrpc_error(None, -32700, f"Parse error: {exc}")
        return self.handle_request(decoded)


__all__ = [
    "MCP_PROTOCOL_VERSION",
    "BuckinghamPiArgs",
    "FormatName",
    "PrecisionAuditArgs",
    "PromotionGateArgs",
    "QuantityDimensionArgs",
    "StatelessMcpServer",
    "SurrogateEvalArgs",
    "ThermalPrediction",
    "ThermalQuery",
    "build_default_certified_predictor",
    "execute_buckingham_pi",
    "execute_certified_surrogate",
    "execute_precision_audit",
    "execute_promotion_gate",
]
