# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0

"""Unit and Hypothesis property tests for :mod:`finitum_gate`."""

from __future__ import annotations

import math
from dataclasses import dataclass

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from finitum_core import LeanCertificateRef
from finitum_gate import (
    BoxEnvelope,
    CertifiedPredictor,
    InvariantCheckResult,
    PhysicalInvariantError,
    ResourceEnvelope,
    check_causal_cone,
    check_energy_conservation,
    check_monotone_nonincreasing,
    check_within_bounds,
    critical_losses,
    decide_promotion,
    minimum_detectable_loss,
    paired_loss_interval,
    paired_power,
    samples_needed,
    sign_test_pvalue,
    wilson_interval,
)


def test_spider_4bit_exact_power_and_sample_size_reproduction() -> None:
    """Reproduce exact Spider 4-bit numbers: 26.9% power at N=200 and N=668 for 80% power."""
    differ_rate = 85 / 1034
    net_loss = 33 / 1034

    assert critical_losses(85, alpha=0.05) == 53
    assert sign_test_pvalue(53, 32) < 0.05
    assert sign_test_pvalue(52, 33) >= 0.05

    power_at_200 = paired_power(200, differ_rate=differ_rate, net_loss=net_loss, alpha=0.05)
    assert abs(power_at_200 - 0.2689788) < 1e-5
    assert round(100.0 * power_at_200, 1) == 26.9

    required_n = samples_needed(
        differ_rate=differ_rate,
        net_loss=net_loss,
        alpha=0.05,
        target_power=0.80,
    )
    assert required_n == 668
    assert paired_power(668, differ_rate, net_loss, alpha=0.05) >= 0.80
    assert paired_power(667, differ_rate, net_loss, alpha=0.05) < 0.80


def test_sign_test_large_n_no_float_overflow_and_one_sided_identities() -> None:
    """Verify exact sign-test tails at N=10,000 never overflow float and obey symmetry."""
    p_even = sign_test_pvalue(5000, 5000)
    assert p_even == 1.0

    p_two = sign_test_pvalue(5100, 4900, alternative="two-sided")
    p_greater = sign_test_pvalue(5100, 4900, alternative="greater")
    p_less = sign_test_pvalue(4900, 5100, alternative="less")
    assert 0.04 < p_two < 0.05
    assert abs(p_two - 2.0 * p_greater) < 1e-12
    assert abs(p_greater - p_less) < 1e-12

    p_extreme = sign_test_pvalue(10_000, 0)
    assert 0.0 <= p_extreme < 1e-300
    assert critical_losses(10_000, alpha=0.05) == 5099
    assert critical_losses(5, alpha=0.05) is None
    assert critical_losses(6, alpha=0.05) == 6
    assert sign_test_pvalue(0, 0) == 1.0


def test_minimum_detectable_loss_and_impossible_regimes() -> None:
    """Verify minimum_detectable_loss bisection and unattainable sample/loss bounds."""
    differ_rate = 85 / 1034
    mdl_668 = minimum_detectable_loss(668, differ_rate, alpha=0.05, target_power=0.80)
    assert mdl_668 is not None
    assert abs(mdl_668 - 33 / 1034) < 1e-4

    # With only 5 items, even 100% loss among differing pairs cannot reach 80% power at alpha=0.05
    assert minimum_detectable_loss(5, differ_rate, alpha=0.05, target_power=0.80) is None

    # When target_power is tiny compared to null rejection probability, MDL collapses to 0.0
    assert minimum_detectable_loss(200, 0.5, alpha=0.20, target_power=0.05) == 0.0

    # Zero net loss at tiny differ_rate cannot reach 80% power within MAX_SAMPLES
    assert samples_needed(differ_rate=0.01, net_loss=0.0, alpha=0.05, target_power=0.80) is None


def test_power_input_validation_errors() -> None:
    """Verify strict domain validation on statistical power functions."""
    with pytest.raises(ValueError, match="non-negative"):
        sign_test_pvalue(-1, 2)
    with pytest.raises(ValueError, match="Unsupported alternative"):
        sign_test_pvalue(3, 1, alternative="bad")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="non-negative"):
        critical_losses(-3)
    with pytest.raises(ValueError, match="alpha"):
        critical_losses(10, alpha=1.0)
    with pytest.raises(ValueError, match="n_samples"):
        paired_power(0, 0.1, 0.05)
    with pytest.raises(ValueError, match="differ_rate"):
        paired_power(100, 0.0, 0.0)
    with pytest.raises(ValueError, match="net_loss"):
        paired_power(100, 0.1, 0.2)
    with pytest.raises(ValueError, match="target_power"):
        samples_needed(0.1, 0.05, target_power=1.0)
    with pytest.raises(ValueError, match="differ_rate"):
        minimum_detectable_loss(100, -0.1)


def test_tango_interval_properties_and_wilson_identity() -> None:
    """Verify Tango (1998) symmetry, boundary behavior, and zero-event Wilson equivalence."""
    # At (0, 0, total), Tango's upper bound equals Wilson's (0, total) upper bound z^2 / (N + z^2)
    tango_lo, tango_hi = paired_loss_interval(0, 0, 5, confidence=0.95)
    wilson_lo, wilson_hi = wilson_interval(0, 5, confidence=0.95)
    assert wilson_lo == 0.0
    assert abs(tango_hi - wilson_hi) < 1e-12
    assert abs(tango_lo + wilson_hi) < 1e-12
    assert tango_hi > 0.43

    # Antisymmetry under swapping lost <-> gained
    lo_a, hi_a = paired_loss_interval(59, 26, 1034, confidence=0.95)
    lo_b, hi_b = paired_loss_interval(26, 59, 1034, confidence=0.95)
    assert abs(lo_a + hi_b) < 1e-12
    assert abs(hi_a + lo_b) < 1e-12

    # Extreme all-loss and all-gain boundaries
    lo_all_lost, hi_all_lost = paired_loss_interval(10, 0, 10, confidence=0.95)
    assert hi_all_lost == 1.0
    assert 0.4 < lo_all_lost < 1.0
    lo_all_gained, hi_all_gained = paired_loss_interval(0, 10, 10, confidence=0.95)
    assert lo_all_gained == -1.0
    assert -1.0 < hi_all_gained < -0.4


@given(
    total=st.integers(min_value=10, max_value=500),
    lost=st.integers(min_value=0, max_value=40),
    extra_losses=st.integers(min_value=1, max_value=20),
    gained=st.integers(min_value=0, max_value=40),
)
@settings(max_examples=80, deadline=None)
def test_property_tango_interval_monotone_in_losses(
    total: int,
    lost: int,
    extra_losses: int,
    gained: int,
) -> None:
    """Increasing lost counts at fixed gained and total monotonically raises Tango bounds."""
    if lost + extra_losses + gained > total:
        return
    lo_1, hi_1 = paired_loss_interval(lost, gained, total, confidence=0.95)
    lo_2, hi_2 = paired_loss_interval(lost + extra_losses, gained, total, confidence=0.95)
    point_1 = (lost - gained) / total
    assert -1.0 <= lo_1 <= point_1 + 1e-12
    assert point_1 - 1e-12 <= hi_1 <= 1.0
    assert lo_2 >= lo_1 - 1e-12
    assert hi_2 >= hi_1 - 1e-12


def test_decide_promotion_epistemic_verdicts() -> None:
    """Verify three-way verdicts across underpowered, regressing, valid, and int8-broken models."""
    # 1. Tiny sample (total=5, lost=0, gained=0) MUST return cannot_tell, even for permissive margin
    tiny = decide_promotion(lost=0, gained=0, total=5, max_allowed_loss=0.02)
    assert tiny.verdict == "cannot_tell"
    assert (
        decide_promotion(lost=0, gained=0, total=5, max_allowed_loss=0.50).verdict == "cannot_tell"
    )

    # 2. Rule-of-Three sample inadequacy at N=80 for 2% loss margin (0.0375 > 0.02)
    rule_of_three_blocked = decide_promotion(lost=0, gained=0, total=80, max_allowed_loss=0.02)
    assert rule_of_three_blocked.verdict == "cannot_tell"

    # 3. Pilot discordance power inadequacy (Spider 4-bit at N=200 has 26.9% < 80% power)
    underpowered = decide_promotion(
        lost=1,
        gained=1,
        total=200,
        max_allowed_loss=33 / 1034,
        pilot_differ_rate=85 / 1034,
        min_power=0.80,
    )
    assert underpowered.verdict == "cannot_tell"
    assert underpowered.achieved_power is not None
    assert underpowered.achieved_power < 0.30

    # 4. Clear accuracy regression -> hold
    regressed = decide_promotion(lost=45, gained=5, total=500, max_allowed_loss=0.02)
    assert regressed.verdict == "hold"

    # 5. Straddling Tango interval -> cannot_tell (Spider 4-bit 59 lost, 26 gained vs 2% cap)
    straddling = decide_promotion(lost=59, gained=26, total=1034, max_allowed_loss=0.02)
    assert straddling.verdict == "cannot_tell"

    # 6. Well-powered non-inferior candidate meeting hardware & Landauer envelopes -> ship
    envelope = ResourceEnvelope(min_speedup=1.5, max_memory_mb=512.0, max_erased_bits=16.0)
    promoted = decide_promotion(
        lost=4,
        gained=6,
        total=1200,
        max_allowed_loss=0.02,
        pilot_differ_rate=0.05,
        min_power=0.80,
        speedup=4.2,
        peak_memory_mb=128.0,
        erased_bits=8.0,
        envelope=envelope,
    )
    assert promoted.verdict == "ship"
    assert promoted.achieved_power is not None
    assert promoted.achieved_power >= 0.80
    assert promoted.landauer_min_joules_at_300k is not None
    assert promoted.landauer_min_joules_at_300k > 0.0
    assert len(promoted.reasons) == 4
    assert len(promoted.lean_certificates) >= 1

    # 7. Low-RMSE int8 candidate that broke cooling monotonicity in 749/1,000 cases -> hold
    int8_broken = decide_promotion(
        lost=2,
        gained=3,
        total=1000,
        max_allowed_loss=0.02,
        invariant_failures=749,
        invariant_total=1000,
        speedup=3.8,
    )
    assert int8_broken.verdict == "hold"
    assert int8_broken.invariant_failures == 749
    assert int8_broken.invariant_wilson_ci[0] > 0.70

    # 8. Resource ceiling violation -> hold
    slow_high_erasure = decide_promotion(
        lost=0,
        gained=2,
        total=500,
        max_allowed_loss=0.02,
        speedup=0.8,
        min_speedup=1.2,
        peak_memory_mb=1024.0,
        max_memory_mb=512.0,
        erased_bits=32.0,
        max_erased_bits=12.0,
    )
    assert slow_high_erasure.verdict == "hold"


def test_tango_validation_errors() -> None:
    """Verify validation errors on invalid Tango, Wilson, and promotion inputs."""
    with pytest.raises(ValueError, match="Invalid binomial counts"):
        wilson_interval(6, 5)
    with pytest.raises(ValueError, match="confidence"):
        wilson_interval(1, 5, confidence=1.0)
    with pytest.raises(ValueError, match="Invalid paired counts"):
        paired_loss_interval(4, 3, 5)
    with pytest.raises(ValueError, match="max_allowed_loss"):
        decide_promotion(0, 0, 100, max_allowed_loss=-0.01)
    with pytest.raises(ValueError, match="min_power"):
        decide_promotion(0, 0, 100, min_power=0.0)
    with pytest.raises(ValueError, match="Invalid invariant counts"):
        decide_promotion(0, 0, 100, invariant_failures=5, invariant_total=3)


def test_composable_physical_invariants_and_box_envelope() -> None:
    """Verify BoxEnvelope and all four pure-Python physical invariant checkers."""
    box = BoxEnvelope({"melt_temp_k": (450.0, 570.0), "thickness_m": (0.001, 0.010)})
    assert box.dimension_names == ("melt_temp_k", "thickness_m")
    assert box.inside({"melt_temp_k": 500.0, "thickness_m": 0.004}) == (True, [])
    assert box.inside([500.0, 0.004]) == (True, [])
    assert box.inside({"melt_temp_k": 600.0}) == (False, ["melt_temp_k", "thickness_m"])
    assert box.inside([500.0, math.nan]) == (False, ["thickness_m"])

    b_ok = check_within_bounds([310.0, 400.0, 500.0], lower=300.0, upper=500.0)
    assert bool(b_ok) is True
    assert b_ok.violation_margin == 0.0
    assert bool(check_within_bounds([], lower=0.0, upper=1.0)) is True
    assert bool(check_within_bounds(math.nan, lower=0.0, upper=1.0)) is False
    assert bool(check_within_bounds([295.0], lower=300.0, upper=500.0, tol=1.0)) is False

    m_ok = check_monotone_nonincreasing([500.0, 460.0, 420.0, 380.0])
    assert bool(m_ok) is True
    assert bool(check_monotone_nonincreasing([500.0])) is True
    assert bool(check_monotone_nonincreasing([500.0, 505.0], tol=1.0)) is False
    assert bool(check_monotone_nonincreasing([500.0, math.inf])) is False

    e_ok = check_energy_conservation(1000.0, stored_energy=650.0, boundary_flux_out=350.0)
    assert bool(e_ok) is True
    e_rel = check_energy_conservation(
        1000.0,
        stored_energy=640.0,
        boundary_flux_out=350.0,
        reference_scale=1000.0,
        rel_tol=0.02,
    )
    assert bool(e_rel) is True
    assert bool(check_energy_conservation(1000.0, 200.0, 100.0, rel_tol=0.02)) is False
    assert bool(check_energy_conservation(1000.0, math.nan, 0.0)) is False

    c_ok = check_causal_cone(
        [0.0, 1.0, 2.0, 6.0],
        elapsed_steps=3.0,
        max_speed=1.0,
        support_values=[0.5, 0.2, 0.05, 0.0],
    )
    assert bool(c_ok) is True
    c_bad = check_causal_cone(
        [0.0, 6.0],
        elapsed_steps=3.0,
        max_speed=1.0,
        support_values=[0.5, 0.1],
    )
    assert bool(c_bad) is False
    assert c_bad.violation_margin == 3.0
    assert bool(check_causal_cone(math.inf, elapsed_steps=1.0)) is False
    assert bool(check_causal_cone([1.0], elapsed_steps=2.0, support_values=[math.nan])) is False


def test_invariant_and_box_validation_errors() -> None:
    """Verify domain errors on malformed box bounds and invariant tolerances."""
    with pytest.raises(ValueError, match="at least one"):
        BoxEnvelope({})
    with pytest.raises(ValueError, match="Invalid finite box"):
        BoxEnvelope({"x": (5.0, 2.0)})
    box = BoxEnvelope({"x": (0.0, 1.0), "y": (0.0, 1.0)})
    with pytest.raises(ValueError, match="Expected 2 coordinates"):
        box.inside([0.5])
    with pytest.raises(ValueError, match="Invalid bounds"):
        check_within_bounds([0.5], lower=2.0, upper=1.0)
    with pytest.raises(ValueError, match="non-negative"):
        check_monotone_nonincreasing([1.0, 0.5], tol=-0.1)
    with pytest.raises(ValueError, match="reference_scale"):
        check_energy_conservation(10.0, 10.0, reference_scale=0.0)
    with pytest.raises(ValueError, match="support_values length"):
        check_causal_cone([1.0, 2.0], elapsed_steps=2.0, support_values=[1.0])


@dataclass(frozen=True, slots=True)
class CoolingState:
    """Test state bundling temperature cooling trajectory, heat flux, and causal front."""

    temperatures_k: tuple[float, ...]
    stored_energy_j: float
    flux_out_j: float
    front_distance_m: float


def _exact_cooling_solver(params: dict[str, float]) -> CoolingState:
    t_melt = params["t_melt_k"]
    t_mould = params["t_mould_k"]
    dt = params["elapsed_s"]
    c_speed = 0.05
    temps = tuple(t_mould + (t_melt - t_mould) * math.exp(-0.25 * step) for step in range(5))
    e_init = 1000.0 * t_melt
    e_stored = 1000.0 * temps[-1]
    flux = e_init - e_stored
    front = min(0.5 * c_speed * dt, c_speed * dt)
    return CoolingState(
        temperatures_k=temps,
        stored_energy_j=e_stored,
        flux_out_j=flux,
        front_distance_m=front,
    )


def _cooling_invariants(
    params: dict[str, float],
    state: CoolingState,
) -> list[InvariantCheckResult]:
    return [
        check_within_bounds(
            state.temperatures_k,
            lower=params["t_mould_k"],
            upper=params["t_melt_k"],
            tol=1e-6,
        ),
        check_monotone_nonincreasing(state.temperatures_k, tol=1e-6),
        check_energy_conservation(
            1000.0 * params["t_melt_k"],
            state.stored_energy_j,
            state.flux_out_j,
            rel_tol=1e-4,
        ),
        check_causal_cone(
            state.front_distance_m, elapsed_steps=params["elapsed_s"], max_speed=0.05
        ),
    ]


def _corrupt_cooling_state(
    params: dict[str, float],
    base: CoolingState,
    mode: str,
) -> CoolingState:
    if mode == "clean":
        return base
    if mode == "second_law_warming":
        t = list(base.temperatures_k)
        t[2] = t[1] + 15.0
        return CoolingState(tuple(t), base.stored_energy_j, base.flux_out_j, base.front_distance_m)
    if mode == "bounds_overshoot":
        t = list(base.temperatures_k)
        t[0] = params["t_melt_k"] + 25.0
        return CoolingState(tuple(t), base.stored_energy_j, base.flux_out_j, base.front_distance_m)
    if mode == "energy_leak":
        return CoolingState(
            base.temperatures_k,
            base.stored_energy_j * 0.5,
            base.flux_out_j * 0.5,
            base.front_distance_m,
        )
    if mode == "superluminal_cone":
        return CoolingState(
            base.temperatures_k,
            base.stored_energy_j,
            base.flux_out_j,
            0.05 * params["elapsed_s"] + 1.0,
        )
    if mode == "nan_corruption":
        return CoolingState(
            (math.nan, *base.temperatures_k[1:]),
            base.stored_energy_j,
            base.flux_out_j,
            base.front_distance_m,
        )
    msg = "simulated surrogate arithmetic blowup"
    raise ArithmeticError(msg)


def _assert_certified_routing(
    in_box: bool,
    corruption_mode: str,
    source: str,
    fallback_reason: str | None,
    out_of_box_dims: tuple[str, ...],
    failed_invariants: tuple[str, ...],
) -> None:
    if not in_box:
        assert source == "exact_solver_fallback"
        assert fallback_reason == "out_of_box"
        assert len(out_of_box_dims) >= 1
    elif corruption_mode == "clean":
        assert source == "surrogate"
        assert fallback_reason is None
    elif corruption_mode == "raise_error":
        assert source == "exact_solver_fallback"
        assert fallback_reason == "surrogate_exception"
    else:
        assert source == "exact_solver_fallback"
        assert fallback_reason == "invariant_violation"
        assert len(failed_invariants) >= 1


@given(
    t_melt_k=st.floats(min_value=420.0, max_value=650.0, allow_nan=False, allow_infinity=False),
    t_mould_k=st.floats(min_value=280.0, max_value=380.0, allow_nan=False, allow_infinity=False),
    elapsed_s=st.floats(min_value=0.1, max_value=25.0, allow_nan=False, allow_infinity=False),
    corruption_mode=st.sampled_from(
        [
            "clean",
            "second_law_warming",
            "bounds_overshoot",
            "energy_leak",
            "superluminal_cone",
            "nan_corruption",
            "raise_error",
        ]
    ),
)
@settings(max_examples=120, deadline=None)
def test_property_certified_predictor_zero_untrusted_outputs(
    t_melt_k: float,
    t_mould_k: float,
    elapsed_s: float,
    corruption_mode: str,
) -> None:
    """CertifiedPredictor returns 0 invariant-violating or out-of-box surrogate answers."""
    box = BoxEnvelope(
        {
            "t_melt_k": (450.0, 580.0),
            "t_mould_k": (300.0, 360.0),
            "elapsed_s": (0.5, 15.0),
        }
    )

    predictor = CertifiedPredictor(
        surrogate_fn=lambda p: _corrupt_cooling_state(p, _exact_cooling_solver(p), corruption_mode),
        reference_solver_fn=_exact_cooling_solver,
        box=box,
        invariant_checks={
            "bounds": lambda p, s: _cooling_invariants(p, s)[0],
            "second_law": lambda p, s: _cooling_invariants(p, s)[1],
            "first_law": lambda p, s: _cooling_invariants(p, s)[2],
            "causal_cone": lambda p, s: _cooling_invariants(p, s)[3],
        },
        lean_certificates=(
            LeanCertificateRef(
                module="Finitum.Gate",
                theorem="certified_fallback_zero_untrusted",
            ),
        ),
    )

    params = {"t_melt_k": t_melt_k, "t_mould_k": t_mould_k, "elapsed_s": elapsed_s}
    pred = predictor(params)

    for inv in _cooling_invariants(params, pred.output):
        assert inv.passed is True

    in_box, _ = box.inside(params)
    _assert_certified_routing(
        in_box,
        corruption_mode,
        pred.source,
        pred.fallback_reason,
        pred.out_of_box_dims,
        pred.failed_invariants,
    )

    snap = predictor.stats()
    assert snap.total_calls == 1
    assert snap.untrusted_outputs_returned == 0


def test_certified_predictor_scalar_projection_audit_and_broken_reference() -> None:
    """Verify 1D scalar projection, sequence checkers, telemetry audit, and solver self-check."""
    box = BoxEnvelope({"x": (0.0, 10.0)})
    pred_guard = CertifiedPredictor[float, list[float]](
        surrogate_fn=lambda x: [x, x + 2.0],
        reference_solver_fn=lambda x: [x, 0.5 * x],
        box=box,
        invariant_checks=[
            lambda _x, y: check_monotone_nonincreasing(y),
            lambda _x, y: len(y) == 2,
        ],
    )
    assert pred_guard.box.bounds == {"x": (0.0, 10.0)}
    assert len(pred_guard.lean_certificates) >= 1
    assert pred_guard.stats().fallback_rate == 0.0

    r1 = pred_guard.predict(4.0)
    assert r1.source == "exact_solver_fallback"
    assert r1.fallback_reason == "invariant_violation"
    assert r1.failed_invariants == ("monotone_nonincreasing",)

    meta = pred_guard.audit_metadata()
    assert meta["stats"]["exact_fallbacks"] == 1
    assert meta["stats"]["fallback_rate"] == 1.0

    bad_solver_guard = CertifiedPredictor[float, list[float]](
        surrogate_fn=lambda x: [x, x + 1.0],
        reference_solver_fn=lambda x: [x, x + 5.0],
        box=box,
        invariant_checks=[lambda _x, y: y[1] <= y[0]],
    )
    with pytest.raises(PhysicalInvariantError, match="Reference solver violated"):
        bad_solver_guard.predict(2.0)

    multi_box = BoxEnvelope({"x": (0.0, 1.0), "y": (0.0, 1.0)})
    unprojected = CertifiedPredictor[object, float](
        surrogate_fn=lambda _o: 0.0,
        reference_solver_fn=lambda _o: 0.0,
        box=multi_box,
        invariant_checks=[lambda _o, v: v >= 0.0],
    )
    with pytest.raises(TypeError, match="input_projector"):
        unprojected.predict(object())

    seq_guard = CertifiedPredictor[tuple[float, float], float](
        surrogate_fn=lambda xy: xy[0] + xy[1],
        reference_solver_fn=lambda xy: xy[0] + xy[1],
        box=multi_box,
        invariant_checks=[lambda _xy, v: v >= 0.0],
    )
    assert seq_guard.predict((0.2, 0.3)).source == "surrogate"


def test_boundary_probabilities_and_no_pilot_promotion() -> None:
    """Exercise differ_rate=1.0, small-sample lower complement tail, and Wilson upper=1.0."""
    assert paired_power(20, differ_rate=1.0, net_loss=1.0, alpha=0.05) == 1.0
    assert sign_test_pvalue(2, 8, alternative="greater") > 0.95
    assert critical_losses(0, alpha=0.05) is None
    assert critical_losses(2, alpha=0.60) == 2
    assert wilson_interval(5, 5, confidence=0.95)[1] == 1.0

    no_pilot = decide_promotion(lost=1, gained=2, total=500, max_allowed_loss=0.02)
    assert no_pilot.verdict == "ship"
    assert no_pilot.achieved_power is None
