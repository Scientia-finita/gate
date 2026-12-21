# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0

"""End-to-end epistemic discovery, fleet scheduling, and certified promotion campaign.

Integrates the three constructive pillars of ``finitum`` into a reproducible benchmark:

1. :mod:`finitum_core`: exact rational Buckingham-Pi basis derivation and SHA-256
   :class:`~finitum_core.ArtifactProvenance` envelopes.
2. :mod:`finitum_discover.symbolic` & :mod:`finitum_discover.scheduler`: MDL-penalized
   dimensionless symbolic evolution and trace-calibrated heterogeneous GPU scheduling.
3. :mod:`finitum_gate`: exact trinomial sample-size sizing (:func:`~finitum_gate.samples_needed`),
   runtime Second-Law fallback guards (:class:`~finitum_gate.CertifiedPredictor`), and Tango
   paired score non-inferiority gating (:func:`~finitum_gate.decide_promotion`).
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from finitum_core import ArtifactProvenance, LeanCertificateRef, sha256_json
from finitum_discover.scheduler import (
    DEFAULT_GPU_FLEET,
    BlindFifoScheduler,
    CalibratedGreedyScheduler,
    ComputeTask,
    FleetBudget,
    SimulationSummary,
    simulate_fleet,
)
from finitum_discover.symbolic import (
    DiscoveryBudget,
    ExprNode,
    RobinScalingBenchmark,
    evaluate_ast,
    exact_robin_fourier_number,
    generate_robin_cooling_dataset,
    robin_cooling_pi_groups,
    run_robin_cooling_benchmark,
)
from finitum_gate import (
    BoxEnvelope,
    CertifiedPredictor,
    GateDecision,
    ResourceEnvelope,
    Verdict,
    check_monotone_nonincreasing,
    check_within_bounds,
    decide_promotion,
    samples_needed,
)

CAMPAIGN_CERTIFICATES: tuple[LeanCertificateRef, ...] = (
    LeanCertificateRef(
        module="Finitum.Buckingham",
        theorem="pi_basis_dimensionless",
    ),
    LeanCertificateRef(
        module="Finitum.Gate",
        theorem="certified_fallback_zero_untrusted",
    ),
    LeanCertificateRef(
        module="Finitum.Statistics",
        theorem="rule_of_three_zero_loss_bound",
    ),
)

_SPEC_REL_ERROR_TOL: float = 0.06
_T_MOULD_K: float = 315.0
_PROFILE_STEPS: int = 8


@dataclass(frozen=True, slots=True)
class CoolingTrajectory:
    """Predicted solidification cooling time (s) and 8-point midplane temperature curve (K)."""

    cooling_time_s: float
    temperatures_k: tuple[float, ...]


@dataclass(frozen=True, slots=True)
class CandidateGateSummary:
    """Paired OOD accuracy, Second-Law audit, and promotion verdict for one candidate."""

    name: str
    total: int
    lost: int
    gained: int
    invariant_failures: int
    verdict: Verdict
    tango_ci: tuple[float, float]
    achieved_power: float | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "total": self.total,
            "lost": self.lost,
            "gained": self.gained,
            "invariant_failures": self.invariant_failures,
            "verdict": self.verdict,
            "tango_ci": [round(self.tango_ci[0], 6), round(self.tango_ci[1], 6)],
            "achieved_power": (
                round(self.achieved_power, 6) if self.achieved_power is not None else None
            ),
        }


@dataclass(frozen=True, slots=True)
class DiscoveryCampaignReport:
    """Complete deterministic output of the epistemic discovery and promotion loop."""

    pi_group_monomials: tuple[str, ...]
    scaling_benchmark: RobinScalingBenchmark
    required_holdout_samples: int
    underpowered_30_gate: CandidateGateSummary
    quantized_int8_gate: CandidateGateSummary
    discovered_pi_law_gate: CandidateGateSummary
    raw_dimensional_gate: CandidateGateSummary
    runtime_guard_fallbacks: int
    runtime_guard_untrusted_outputs: int
    calibrated_schedule: SimulationSummary
    blind_fifo_schedule: SimulationSummary
    provenance: ArtifactProvenance

    def to_payload_dict(self) -> dict[str, Any]:
        """Deterministic payload dictionary hashed into ``provenance.payload_sha256``."""
        sb = self.scaling_benchmark
        return {
            "pi_group_monomials": list(self.pi_group_monomials),
            "symbolic_discovery": {
                "discovered_pi_formula": sb.pi_law.best.formula,
                "discovered_pi_ast_sha256": sb.pi_law.best.ast_sha256,
                "discovered_pi_bit_cost": sb.pi_law.best.bit_cost,
                "evaluations_used": sb.pi_law.evaluations_used,
                "deduplicated_skips": sb.pi_law.deduplicated_skips,
                "in_dist_pi_rel_rmse": round(sb.in_dist_pi_rel_rmse, 6),
                "ood_4x_pi_rel_rmse": round(sb.ood_4x_pi_rel_rmse, 6),
                "in_dist_raw_rel_rmse": round(sb.in_dist_raw_rel_rmse, 6),
                "ood_4x_raw_rel_rmse": round(sb.ood_4x_raw_rel_rmse, 6),
            },
            "power_sizing": {
                "pilot_differ_rate": 0.08,
                "max_allowed_loss": 0.03,
                "target_power": 0.80,
                "required_holdout_samples": self.required_holdout_samples,
            },
            "gate_verdicts": {
                "underpowered_30_sample_check": self.underpowered_30_gate.to_dict(),
                "quantized_physics_violating_int8": self.quantized_int8_gate.to_dict(),
                "discovered_dimensionless_pi_law": self.discovered_pi_law_gate.to_dict(),
                "raw_dimensional_formula": self.raw_dimensional_gate.to_dict(),
            },
            "runtime_certified_guard": {
                "exact_solver_fallbacks": self.runtime_guard_fallbacks,
                "untrusted_outputs_returned": self.runtime_guard_untrusted_outputs,
            },
            "fleet_scheduling": {
                "gamma": self.calibrated_schedule.gamma,
                "calibrated_greedy": {
                    "completed_tasks": self.calibrated_schedule.completed_tasks,
                    "makespan_s": round(self.calibrated_schedule.makespan_s, 4),
                    "mean_wait_s": round(self.calibrated_schedule.mean_wait_s, 4),
                    "total_cost_usd": round(self.calibrated_schedule.total_cost_usd, 6),
                },
                "blind_fifo": {
                    "completed_tasks": self.blind_fifo_schedule.completed_tasks,
                    "makespan_s": round(self.blind_fifo_schedule.makespan_s, 4),
                    "mean_wait_s": round(self.blind_fifo_schedule.mean_wait_s, 4),
                    "total_cost_usd": round(self.blind_fifo_schedule.total_cost_usd, 6),
                },
            },
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "provenance": self.provenance.to_dict(),
            "payload": self.to_payload_dict(),
        }


def _exact_case_trajectory(case: dict[str, float]) -> CoolingTrajectory:
    bi = (case["h"] * case["s"]) / case["k"]
    theta_0 = case["dT_0"] / case["dT_eject"]
    fo = exact_robin_fourier_number(bi, theta_0)
    t_cool = (case["s"] ** 2 / case["alpha"]) * fo
    t_melt = _T_MOULD_K + case["dT_0"]
    temps = tuple(
        _T_MOULD_K + (t_melt - _T_MOULD_K) * (theta_0 ** (-step / (_PROFILE_STEPS - 1)))
        for step in range(_PROFILE_STEPS)
    )
    return CoolingTrajectory(cooling_time_s=t_cool, temperatures_k=temps)


def _pi_law_trajectory(expr: ExprNode, case: dict[str, float]) -> CoolingTrajectory:
    bi = np.array([(case["h"] * case["s"]) / case["k"]], dtype=np.float64)
    theta_0 = np.array([case["dT_0"] / case["dT_eject"]], dtype=np.float64)
    fo_hat = max(1e-6, float(evaluate_ast(expr, {"Bi": bi, "theta_0": theta_0})[0]))
    t_cool = (case["s"] ** 2 / case["alpha"]) * fo_hat
    t_melt = _T_MOULD_K + case["dT_0"]
    th_scalar = float(theta_0[0])
    temps = tuple(
        _T_MOULD_K + (t_melt - _T_MOULD_K) * (th_scalar ** (-step / (_PROFILE_STEPS - 1)))
        for step in range(_PROFILE_STEPS)
    )
    return CoolingTrajectory(cooling_time_s=t_cool, temperatures_k=temps)


def _quantized_int8_trajectory(exact: CoolingTrajectory, case_idx: int) -> CoolingTrajectory:
    """Simulate a coarse int8 surrogate with low scalar RMSE but Second-Law ripple spikes."""
    t_cool = exact.cooling_time_s * (1.0 + 0.012 * math.sin(case_idx + 1))
    temps = list(exact.temperatures_k)
    if case_idx % 4 != 0:
        temps[3] = temps[2] + 3.5
    return CoolingTrajectory(cooling_time_s=t_cool, temperatures_k=tuple(temps))


def _trajectory_passes_physics(case: dict[str, float], traj: CoolingTrajectory) -> bool:
    t_melt = _T_MOULD_K + case["dT_0"]
    bounds_ok = check_within_bounds(
        traj.temperatures_k,
        lower=_T_MOULD_K - 1e-6,
        upper=t_melt + 1e-6,
    )
    monotone_ok = check_monotone_nonincreasing(traj.temperatures_k, tol=1e-6)
    return bool(bounds_ok) and bool(monotone_ok) and traj.cooling_time_s > 0.0


def _paired_counts(
    baseline_ok: list[bool],
    candidate_ok: list[bool],
) -> tuple[int, int]:
    lost = sum(1 for b, c in zip(baseline_ok, candidate_ok, strict=True) if b and not c)
    gained = sum(1 for b, c in zip(baseline_ok, candidate_ok, strict=True) if not b and c)
    return lost, gained


def _summarize_gate(
    name: str, lost: int, gained: int, total: int, dec: GateDecision
) -> CandidateGateSummary:
    return CandidateGateSummary(
        name=name,
        total=total,
        lost=lost,
        gained=gained,
        invariant_failures=dec.invariant_failures,
        verdict=dec.verdict,
        tango_ci=dec.tango_ci,
        achieved_power=dec.achieved_power,
    )


def _build_campaign_workload(seed: int) -> list[ComputeTask]:
    rng = np.random.default_rng(seed)
    tasks: list[ComputeTask] = []
    arrival = 0.0
    for idx in range(60):
        arrival += float(rng.exponential(0.35))
        is_heavy_solver = idx % 4 == 1
        vram = 48.0 if is_heavy_solver else float(rng.choice([2.0, 3.5, 16.0]))
        work = 45.0 if is_heavy_solver else float(rng.uniform(8.0, 18.0))
        affinity = 0.95 if is_heavy_solver else 0.35
        tasks.append(
            ComputeTask(
                task_id=idx,
                arrival_s=arrival,
                base_work_s=work,
                required_vram_gb=vram,
                compute_affinity=affinity,
            )
        )
    return tasks


def _evaluate_holdout_candidates(
    scaling: RobinScalingBenchmark,
    n_holdout: int,
    pilot_differ_rate: float,
    max_allowed_loss: float,
    seed: int,
) -> tuple[
    CandidateGateSummary,
    CandidateGateSummary,
    CandidateGateSummary,
    CandidateGateSummary,
    int,
    int,
]:
    ood = generate_robin_cooling_dataset(
        n_holdout,
        thickness_range_m=(0.004, 0.012),
        seed=seed + 500,
    )
    envelope = ResourceEnvelope(min_speedup=5.0, max_memory_mb=256.0, max_erased_bits=24.0)

    # 1. Underpowered 30-sample check
    dec_30 = decide_promotion(
        lost=0,
        gained=0,
        total=30,
        max_allowed_loss=max_allowed_loss,
        pilot_differ_rate=pilot_differ_rate,
        min_power=0.80,
        speedup=60.0,
        peak_memory_mb=16.0,
        erased_bits=4.0,
        envelope=envelope,
    )
    gate_30 = _summarize_gate("underpowered_30_sample_check", 0, 0, 30, dec_30)

    baseline_ok: list[bool] = []
    pi_ok: list[bool] = []
    int8_ok: list[bool] = []
    raw_ok: list[bool] = []
    pi_inv_failures = 0
    int8_inv_failures = 0

    raw_env_ood = {key: ood[key] for key in ("s", "alpha", "k", "h", "dT_0", "dT_eject")}
    raw_preds = evaluate_ast(scaling.raw_law.best.expr, raw_env_ood)

    ood_box = BoxEnvelope(
        {
            "s": (0.004, 0.012),
            "alpha": (0.8e-7, 1.8e-7),
            "k": (0.18, 0.35),
            "h": (80.0, 900.0),
            "dT_0": (60.0, 350.0),
            "dT_eject": (25.0, 45.0),
        }
    )

    cases: list[dict[str, float]] = []
    exact_trajs: list[CoolingTrajectory] = []
    for idx in range(n_holdout):
        case = {key: float(ood[key][idx]) for key in ("s", "alpha", "k", "h", "dT_0", "dT_eject")}
        cases.append(case)
        exact = _exact_case_trajectory(case)
        exact_trajs.append(exact)
        t_true = exact.cooling_time_s
        # Reference coarse numerical baseline (~98% within 6% spec, deterministic jitter)
        base_err = 0.02 + (0.055 if idx % 53 == 0 else 0.0)
        baseline_ok.append(base_err <= _SPEC_REL_ERROR_TOL)

        pi_traj = _pi_law_trajectory(scaling.pi_law.best.expr, case)
        pi_ok.append(abs(pi_traj.cooling_time_s - t_true) / t_true <= _SPEC_REL_ERROR_TOL)
        if not _trajectory_passes_physics(case, pi_traj):
            pi_inv_failures += 1

        q_traj = _quantized_int8_trajectory(exact, idx)
        int8_ok.append(abs(q_traj.cooling_time_s - t_true) / t_true <= _SPEC_REL_ERROR_TOL)
        if not _trajectory_passes_physics(case, q_traj):
            int8_inv_failures += 1

        t_raw = float(raw_preds[idx])
        raw_ok.append(math.isfinite(t_raw) and abs(t_raw - t_true) / t_true <= _SPEC_REL_ERROR_TOL)

    # CertifiedPredictor runtime guard wrapping the broken int8 surrogate
    idx_lookup = {id(c): idx for idx, c in enumerate(cases)}
    guard = CertifiedPredictor[dict[str, float], CoolingTrajectory](
        surrogate_fn=lambda c: _quantized_int8_trajectory(
            exact_trajs[idx_lookup[id(c)]], idx_lookup[id(c)]
        ),
        reference_solver_fn=_exact_case_trajectory,
        box=ood_box,
        invariant_checks={"second_law_cooling": _trajectory_passes_physics},
        lean_certificates=CAMPAIGN_CERTIFICATES[:2],
    )
    for case in cases[:64]:
        certified = guard.predict(case)
        if not _trajectory_passes_physics(case, certified.output):
            msg = "CertifiedPredictor leaked an invariant-violating trajectory"
            raise AssertionError(msg)

    int8_lost, int8_gained = _paired_counts(baseline_ok, int8_ok)
    dec_int8 = decide_promotion(
        lost=int8_lost,
        gained=int8_gained,
        total=n_holdout,
        max_allowed_loss=max_allowed_loss,
        invariant_failures=int8_inv_failures,
        pilot_differ_rate=pilot_differ_rate,
        min_power=0.80,
        speedup=12.0,
        peak_memory_mb=24.0,
        erased_bits=16.0,
        envelope=envelope,
    )

    pi_lost, pi_gained = _paired_counts(baseline_ok, pi_ok)
    dec_pi = decide_promotion(
        lost=pi_lost,
        gained=pi_gained,
        total=n_holdout,
        max_allowed_loss=max_allowed_loss,
        invariant_failures=pi_inv_failures,
        pilot_differ_rate=pilot_differ_rate,
        min_power=0.80,
        speedup=85.0,
        peak_memory_mb=4.0,
        erased_bits=2.0,
        envelope=envelope,
    )

    raw_lost, raw_gained = _paired_counts(baseline_ok, raw_ok)
    dec_raw = decide_promotion(
        lost=raw_lost,
        gained=raw_gained,
        total=n_holdout,
        max_allowed_loss=max_allowed_loss,
        invariant_failures=0,
        pilot_differ_rate=pilot_differ_rate,
        min_power=0.80,
        speedup=70.0,
        peak_memory_mb=4.0,
        erased_bits=2.0,
        envelope=envelope,
    )

    guard_stats = guard.stats()
    return (
        gate_30,
        _summarize_gate(
            "quantized_physics_violating_int8", int8_lost, int8_gained, n_holdout, dec_int8
        ),
        _summarize_gate("discovered_dimensionless_pi_law", pi_lost, pi_gained, n_holdout, dec_pi),
        _summarize_gate("raw_dimensional_formula", raw_lost, raw_gained, n_holdout, dec_raw),
        guard_stats.exact_fallbacks,
        guard_stats.untrusted_outputs_returned,
    )


def run_discovery_campaign(
    *,
    seed: int = 42,
    output_path: Path | None = None,
) -> DiscoveryCampaignReport:
    """Run the full Buckingham-Pi -> Symbolic Evolution -> Fleet Schedule -> Tango Gate campaign."""
    pi_groups = robin_cooling_pi_groups()
    monomials = tuple(g.format_monomial() for g in pi_groups)

    scaling = run_robin_cooling_benchmark(
        n_train=120,
        n_ood=120,
        budget=DiscoveryBudget(max_evaluations=220, max_ast_bits=88, max_cost_usd=0.05),
        seed=seed,
    )

    pilot_differ_rate = 0.08
    max_allowed_loss = 0.03
    req_samples = samples_needed(
        differ_rate=pilot_differ_rate,
        net_loss=max_allowed_loss,
        alpha=0.05,
        target_power=0.80,
    )
    if req_samples is None:
        msg = "samples_needed unexpectedly returned None for campaign parameters"
        raise RuntimeError(msg)

    (
        gate_30,
        gate_int8,
        gate_pi,
        gate_raw,
        guard_fallbacks,
        guard_untrusted,
    ) = _evaluate_holdout_candidates(
        scaling,
        req_samples,
        pilot_differ_rate,
        max_allowed_loss,
        seed,
    )

    tasks = _build_campaign_workload(seed)
    fleet_budget = FleetBudget(max_vram_gb=80.0, max_cost_usd=0.25)
    cal_sched = simulate_fleet(
        DEFAULT_GPU_FLEET,
        tasks,
        CalibratedGreedyScheduler(),
        gamma=0.60,
        budget=fleet_budget,
    )
    fifo_sched = simulate_fleet(
        DEFAULT_GPU_FLEET,
        tasks,
        BlindFifoScheduler(seed=seed),
        gamma=0.60,
        budget=fleet_budget,
    )

    dummy_prov = ArtifactProvenance(
        schema_version="1.0.0",
        generator="finitum_discover.campaign",
        hardware_tier="calibrated-sim-cpu",
        lean_certificates=CAMPAIGN_CERTIFICATES,
        payload_sha256="",
    )
    prelim = DiscoveryCampaignReport(
        pi_group_monomials=monomials,
        scaling_benchmark=scaling,
        required_holdout_samples=req_samples,
        underpowered_30_gate=gate_30,
        quantized_int8_gate=gate_int8,
        discovered_pi_law_gate=gate_pi,
        raw_dimensional_gate=gate_raw,
        runtime_guard_fallbacks=guard_fallbacks,
        runtime_guard_untrusted_outputs=guard_untrusted,
        calibrated_schedule=cal_sched,
        blind_fifo_schedule=fifo_sched,
        provenance=dummy_prov,
    )
    digest = sha256_json(prelim.to_payload_dict())
    final_report = DiscoveryCampaignReport(
        pi_group_monomials=monomials,
        scaling_benchmark=scaling,
        required_holdout_samples=req_samples,
        underpowered_30_gate=gate_30,
        quantized_int8_gate=gate_int8,
        discovered_pi_law_gate=gate_pi,
        raw_dimensional_gate=gate_raw,
        runtime_guard_fallbacks=guard_fallbacks,
        runtime_guard_untrusted_outputs=guard_untrusted,
        calibrated_schedule=cal_sched,
        blind_fifo_schedule=fifo_sched,
        provenance=ArtifactProvenance(
            schema_version="1.0.0",
            generator="finitum_discover.campaign",
            hardware_tier="calibrated-sim-cpu",
            lean_certificates=CAMPAIGN_CERTIFICATES,
            payload_sha256=digest,
        ),
    )

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        serialized = json.dumps(final_report.to_dict(), indent=2, sort_keys=True) + "\n"
        output_path.write_text(serialized, encoding="utf-8")

    return final_report
