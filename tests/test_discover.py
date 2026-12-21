# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0

"""Unit and Hypothesis property tests for :mod:`finitum_discover`."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from finitum_core import sha256_json
from finitum_discover import (
    A100_80GB,
    DEFAULT_GPU_FLEET,
    L4_24GB,
    RTX_3050_4GB,
    BinaryOp,
    BlindFifoScheduler,
    CalibratedGreedyScheduler,
    ComputeTask,
    Const,
    DiscoveryBudget,
    ExprNode,
    FleetBudget,
    GpuTier,
    UnaryOp,
    Var,
    ast_bit_cost,
    ast_sha256,
    canonical_repr,
    erlang_c,
    evaluate_ast,
    evolve_dimensionless_law,
    exact_robin_fourier_number,
    format_expr,
    mmc_mean_wait,
    normalize_ast,
    pollaczek_khinchine_mean_wait,
    robin_cooling_pi_groups,
    run_discovery_campaign,
    run_robin_cooling_benchmark,
    simulate_fleet,
)


def test_ast_canonical_normalization_identities_and_sha256_dedup() -> None:
    """Commuting ops and algebraic identities collapse to identical SHA-256 AST digests."""
    bi = Var("Bi")
    th = Var("theta_0")

    comm_add_1 = BinaryOp("+", th, bi)
    comm_add_2 = BinaryOp("+", bi, th)
    assert ast_sha256(comm_add_1) == ast_sha256(comm_add_2)

    comm_mul_1 = BinaryOp("*", th, bi)
    comm_mul_2 = BinaryOp("*", bi, th)
    assert ast_sha256(comm_mul_1) == ast_sha256(comm_mul_2)

    assert normalize_ast(BinaryOp("+", bi, Const(0.0))) == bi
    assert normalize_ast(BinaryOp("+", Const(0.0), bi)) == bi
    assert normalize_ast(BinaryOp("-", bi, Const(0.0))) == bi
    assert normalize_ast(BinaryOp("-", bi, bi)) == Const(0.0)
    assert normalize_ast(BinaryOp("*", bi, Const(1.0))) == bi
    assert normalize_ast(BinaryOp("*", Const(1.0), bi)) == bi
    assert normalize_ast(BinaryOp("*", bi, Const(0.0))) == Const(0.0)
    assert normalize_ast(BinaryOp("/", bi, Const(1.0))) == bi
    assert normalize_ast(BinaryOp("/", Const(0.0), bi)) == Const(0.0)
    assert normalize_ast(BinaryOp("/", bi, bi)) == Const(1.0)
    assert normalize_ast(UnaryOp("log", UnaryOp("exp", bi))) == bi

    folded = normalize_ast(
        BinaryOp("+", UnaryOp("sqrt", Const(9.0)), UnaryOp("square", Const(2.0)))
    )
    assert folded == Const(7.0)
    assert canonical_repr(folded) == "(const 7)"
    assert "(Bi)^2" in format_expr(UnaryOp("square", bi))
    assert ast_bit_cost(Const(1.0)) < ast_bit_cost(Const(0.314159))


def _expr_strategy() -> st.SearchStrategy[ExprNode]:
    leaves: st.SearchStrategy[ExprNode] = st.one_of(
        st.sampled_from([Const(0.0), Const(1.0), Const(2.0), Const(0.5)]),
        st.sampled_from([Var("x"), Var("y")]),
    )
    return st.recursive(
        leaves,
        lambda children: st.one_of(
            st.builds(
                UnaryOp,
                st.sampled_from(["log", "exp", "sqrt", "square"]),
                children,
            ),
            st.builds(
                BinaryOp,
                st.sampled_from(["+", "-", "*", "/"]),
                children,
                children,
            ),
        ),
        max_leaves=8,
    )


@given(expr=_expr_strategy())
@settings(max_examples=100, deadline=None)
def test_property_ast_normalization_idempotent_and_semantically_equivalent(expr: ExprNode) -> None:
    """Normalization is idempotent and preserves values on positive well-conditioned inputs."""
    norm_1 = normalize_ast(expr)
    norm_2 = normalize_ast(norm_1)
    assert norm_1 == norm_2
    assert ast_sha256(norm_1) == ast_sha256(norm_2)

    env = {
        "x": np.array([1.7, 2.3, 3.1], dtype=np.float64),
        "y": np.array([1.2, 2.9, 4.4], dtype=np.float64),
    }
    v_raw = evaluate_ast(expr, env)
    v_norm = evaluate_ast(norm_1, env)
    finite_mask = np.isfinite(v_raw) & np.isfinite(v_norm)
    if np.any(finite_mask):
        np.testing.assert_allclose(v_raw[finite_mask], v_norm[finite_mask], rtol=1e-5, atol=1e-6)


def test_domain_singularities_and_budget_caps() -> None:
    """Domain singularities return NaN cleanly and DiscoveryBudget caps evaluations and USD."""
    env = {"x": np.array([-2.0, 0.0, 500.0], dtype=np.float64)}
    assert np.isnan(evaluate_ast(UnaryOp("log", Var("x")), env)[0])
    assert np.isnan(evaluate_ast(UnaryOp("sqrt", Var("x")), env)[0])
    assert np.isnan(evaluate_ast(BinaryOp("/", Const(1.0), Var("x")), env)[1])
    assert np.isnan(evaluate_ast(UnaryOp("exp", Var("x")), env)[2])

    x = np.linspace(1.5, 5.0, 30, dtype=np.float64)
    y = 2.0 * np.log(x)
    tight_usd_budget = DiscoveryBudget(
        max_evaluations=500,
        max_ast_bits=64,
        max_cost_usd=0.001,
        cost_per_eval_usd=0.00025,
    )
    res = evolve_dimensionless_law({"x": x}, y, budget=tight_usd_budget, seed=7)
    assert res.evaluations_used <= 4
    assert res.budget_spent_usd <= 0.001 + 1e-12
    assert res.best.bit_cost <= 64
    assert len(res.pareto_front) >= 1

    # Fallback constant branch when max_ast_bits allows only tiny Const leaf (8 bits)
    tiny_bits = DiscoveryBudget(max_evaluations=10, max_ast_bits=8, max_cost_usd=0.05)
    nan_env = {"x": np.array([-5.0, -3.0], dtype=np.float64)}
    res_const = evolve_dimensionless_law(
        nan_env,
        np.array([4.0, 4.0], dtype=np.float64),
        budget=tiny_bits,
        seed=1,
    )
    assert res_const.best.bit_cost <= 8


def test_robin_cooling_4x_ood_generalization_and_determinism() -> None:
    """Dimensionless Pi-law generalizes across 4x wall thickness scaling; raw law breaks down."""
    fo, bi, theta_0 = robin_cooling_pi_groups()
    assert fo.exponents == {"t_cool": 1, "alpha": 1, "s": -2}
    assert bi.exponents == {"h": 1, "s": 1, "k": -1}
    assert theta_0.exponents == {"dT_0": 1, "dT_eject": -1}

    bench_a = run_robin_cooling_benchmark(n_train=90, n_ood=90, seed=42)
    bench_b = run_robin_cooling_benchmark(n_train=90, n_ood=90, seed=42)
    assert bench_a.pi_law.best.ast_sha256 == bench_b.pi_law.best.ast_sha256
    assert bench_a.pi_law.deduplicated_skips > 0
    assert bench_a.ood_4x_pi_rel_rmse < 0.03
    assert bench_a.ood_4x_raw_rel_rmse > 0.30


def test_analytical_erlang_c_pollaczek_khinchine_and_littles_law() -> None:
    """Validate M/M/c Erlang-C, M/G/1 Pollaczek-Khinchine, M/D/1 half-wait, and Little's Law."""
    # M/M/1: Erlang-C equals rho = lam / mu
    assert abs(erlang_c(1, 0.65) - 0.65) < 1e-12
    assert erlang_c(3, 0.0) == 0.0
    assert erlang_c(2, 2.5) == 1.0

    # Exponential service S ~ Exp(mu): E[S] = 1/mu, E[S^2] = 2/mu^2 -> M/G/1 == M/M/1
    lam = 1.4
    mu = 2.0
    wq_mm1 = mmc_mean_wait(lam, mu, servers=1)
    wq_mg1_exp = pollaczek_khinchine_mean_wait(lam, 1.0 / mu, 2.0 / (mu * mu))
    assert abs(wq_mm1 - wq_mg1_exp) < 1e-12

    # Deterministic service M/D/1 has E[S^2] = E[S]^2 -> exactly 1/2 the wait of M/M/1
    wq_md1 = pollaczek_khinchine_mean_wait(lam, 1.0 / mu, 1.0 / (mu * mu))
    assert abs(wq_md1 - 0.5 * wq_mm1) < 1e-12
    assert mmc_mean_wait(0.0, 2.0, servers=2) == 0.0
    assert pollaczek_khinchine_mean_wait(0.0, 0.5, 0.5) == 0.0

    # Discrete-event M/M/2 simulation matches exact Erlang-C wait and Little's Law L = lambda * W
    rng = np.random.default_rng(123)
    n_jobs = 3500
    sim_lam = 1.2
    sim_mu = 1.0
    arrivals = np.cumsum(rng.exponential(1.0 / sim_lam, size=n_jobs))
    services = rng.exponential(1.0 / sim_mu, size=n_jobs)
    tasks = [
        ComputeTask(task_id=i, arrival_s=float(a), base_work_s=float(s), required_vram_gb=1.0)
        for i, (a, s) in enumerate(zip(arrivals, services, strict=True))
    ]
    two_servers = (
        GpuTier("unit_gpu", vram_gb=8.0, nominal_speedup=1.0, hourly_cost_usd=1.0, count=2),
    )
    summary = simulate_fleet(two_servers, tasks, BlindFifoScheduler(seed=0), gamma=1.0)
    exact_wq = mmc_mean_wait(sim_lam, sim_mu, servers=2)
    assert abs(summary.mean_wait_s - exact_wq) / exact_wq < 0.12

    emp_rate = n_jobs / summary.makespan_s
    littles_lhs = summary.time_avg_in_system
    littles_rhs = emp_rate * summary.mean_sojourn_s
    assert abs(littles_lhs - littles_rhs) / littles_rhs < 0.03


def test_calibrated_heterogeneous_scheduler_vs_blind_fifo_and_caps() -> None:
    """Verify gamma calibration shrinkage, VRAM/USD budget enforcement, and greedy advantage."""
    assert A100_80GB.calibrated_speed(0.0) == 1.0
    assert A100_80GB.calibrated_speed(1.0) == 18.0
    assert (
        RTX_3050_4GB.calibrated_speed(0.6)
        < L4_24GB.calibrated_speed(0.6)
        < A100_80GB.calibrated_speed(0.6)
    )
    assert A100_80GB.calibrated_speed(0.6) < A100_80GB.nominal_speedup

    rng = np.random.default_rng(99)
    tasks: list[ComputeTask] = []
    t_now = 0.0
    for idx in range(50):
        t_now += float(rng.exponential(0.3))
        is_heavy = idx % 4 == 1
        vram = 48.0 if is_heavy else 2.0
        work = 40.0 if is_heavy else 12.0
        affinity = 0.95 if is_heavy else 0.20
        tasks.append(ComputeTask(idx, t_now, work, vram, compute_affinity=affinity))

    cal = simulate_fleet(
        DEFAULT_GPU_FLEET,
        tasks,
        CalibratedGreedyScheduler(cost_weight_s_per_usd=600.0),
        gamma=0.6,
    )
    fifo = simulate_fleet(DEFAULT_GPU_FLEET, tasks, BlindFifoScheduler(seed=99), gamma=0.6)
    assert cal.completed_tasks == 50
    assert cal.mean_wait_s < fifo.mean_wait_s
    assert cal.makespan_s < fifo.makespan_s
    assert cal.total_cost_usd < fifo.total_cost_usd

    # Hard VRAM & USD ceiling pruning
    strict_budget = FleetBudget(max_vram_gb=24.0, max_cost_usd=0.01)
    capped = simulate_fleet(
        DEFAULT_GPU_FLEET, tasks, CalibratedGreedyScheduler(), gamma=0.6, budget=strict_budget
    )
    assert capped.total_cost_usd <= 0.01 + 1e-9
    assert capped.tier_task_counts["A100_80GB"] == 0
    assert capped.unscheduled_tasks > 0

    empty = simulate_fleet(DEFAULT_GPU_FLEET, [], CalibratedGreedyScheduler())
    assert empty.completed_tasks == 0


def test_discover_validation_errors() -> None:
    """Verify domain error checks across symbolic, queueing, and fleet simulation modules."""
    with pytest.raises(ValueError, match="max_evaluations"):
        DiscoveryBudget(max_evaluations=0)
    with pytest.raises(ValueError, match="max_cost_usd"):
        DiscoveryBudget(max_cost_usd=0.0)
    with pytest.raises(ValueError, match="at least one variable"):
        evolve_dimensionless_law({}, np.ones(4, dtype=np.float64))
    with pytest.raises(ValueError, match="biot > 0"):
        exact_robin_fourier_number(0.0, 2.0)

    with pytest.raises(ValueError, match="servers"):
        erlang_c(0, 0.5)
    with pytest.raises(ValueError, match="offered_load"):
        erlang_c(1, -0.1)
    with pytest.raises(ValueError, match="servers"):
        mmc_mean_wait(0.5, 1.0, servers=0)
    with pytest.raises(ValueError, match="arrival_rate"):
        mmc_mean_wait(-0.1, 1.0, servers=1)
    with pytest.raises(ValueError, match="service_rate"):
        mmc_mean_wait(0.5, 0.0, servers=1)
    with pytest.raises(ValueError, match="Unstable M/M/c"):
        mmc_mean_wait(3.0, 1.0, servers=2)
    with pytest.raises(ValueError, match="arrival_rate"):
        pollaczek_khinchine_mean_wait(-0.1, 1.0, 2.0)
    with pytest.raises(ValueError, match="mean_service"):
        pollaczek_khinchine_mean_wait(0.1, 0.0, 1.0)
    with pytest.raises(ValueError, match="Jensen"):
        pollaczek_khinchine_mean_wait(0.5, 2.0, 3.0)
    with pytest.raises(ValueError, match="Unstable M/G/1"):
        pollaczek_khinchine_mean_wait(0.6, 2.0, 5.0)
    with pytest.raises(ValueError, match="Invalid GPU tier"):
        GpuTier("bad", vram_gb=0.0, nominal_speedup=1.0, hourly_cost_usd=0.1)
    with pytest.raises(ValueError, match="count"):
        GpuTier("bad", vram_gb=8.0, nominal_speedup=1.0, hourly_cost_usd=0.1, count=0)
    with pytest.raises(ValueError, match="gamma"):
        L4_24GB.calibrated_speed(1.5)
    with pytest.raises(ValueError, match="Invalid ComputeTask"):
        ComputeTask(0, -1.0, 1.0, 1.0)
    with pytest.raises(ValueError, match="compute_affinity"):
        ComputeTask(0, 0.0, 1.0, 1.0, compute_affinity=2.0)
    with pytest.raises(ValueError, match="non-empty"):
        simulate_fleet([], [], CalibratedGreedyScheduler())
    with pytest.raises(ValueError, match="gamma"):
        simulate_fleet(DEFAULT_GPU_FLEET, [], CalibratedGreedyScheduler(), gamma=1.5)


def test_end_to_end_discovery_campaign_and_committed_artifact(tmp_path: Path) -> None:
    """Verify campaign verdicts and SHA-256 provenance of results/discovery_run.json."""
    out_file = tmp_path / "campaign.json"
    report = run_discovery_campaign(seed=42, output_path=out_file)

    assert report.underpowered_30_gate.verdict == "cannot_tell"
    assert report.quantized_int8_gate.verdict == "hold"
    assert report.quantized_int8_gate.invariant_failures > 0
    assert report.discovered_pi_law_gate.verdict == "ship"
    assert report.discovered_pi_law_gate.invariant_failures == 0
    assert report.raw_dimensional_gate.verdict == "hold"
    assert report.runtime_guard_untrusted_outputs == 0
    assert report.runtime_guard_fallbacks > 0

    saved = json.loads(out_file.read_text(encoding="utf-8"))
    assert sha256_json(saved["payload"]) == saved["provenance"]["payload_sha256"]

    repo_artifact = Path(__file__).resolve().parents[1] / "results" / "discovery_run.json"
    assert repo_artifact.is_file()
    committed = json.loads(repo_artifact.read_text(encoding="utf-8"))
    assert committed == saved
