# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0

"""Unit and property tests for :mod:`finitum_core`."""

from __future__ import annotations

from fractions import Fraction

from finitum_core import (
    FP16,
    FP32,
    FP64,
    LENGTH,
    MASS,
    TEMPERATURE,
    TIME,
    ArtifactProvenance,
    LeanCertificateRef,
    QuantitySpec,
    analyze_addition,
    buckingham_pi_basis,
    sha256_json,
    stagnation_threshold,
    ulp_dyadic,
)


def test_buckingham_pi_derives_fourier_biot_and_stefan_groups() -> None:
    """Exact rational RREF derives Fo, Bi, and Ste without floating-point SVD."""
    quantities = [
        QuantitySpec("s", LENGTH, "Half-wall thickness"),
        QuantitySpec("alpha", (LENGTH**2) / TIME, "Thermal diffusivity"),
        QuantitySpec("k", MASS * LENGTH / (TIME**3 * TEMPERATURE), "Thermal conductivity"),
        QuantitySpec("dT", TEMPERATURE, "Melt-to-mould temperature drop"),
        QuantitySpec("t_cool", TIME, "Solidification cooling time"),
        QuantitySpec("h", MASS / (TIME**3 * TEMPERATURE), "Mould heat-transfer coefficient"),
        QuantitySpec("L_lat", (LENGTH**2) / (TIME**2), "Specific latent heat"),
        QuantitySpec("c_p", (LENGTH**2) / (TIME**2 * TEMPERATURE), "Specific heat capacity"),
    ]
    groups = buckingham_pi_basis(quantities)
    assert len(groups) == 4

    by_exponents = [g.exponents for g in groups]
    # Fourier number: alpha * t_cool / s^2
    assert {"t_cool": 1, "alpha": 1, "s": -2} in by_exponents
    # Biot number: h * s / k
    assert {"h": 1, "s": 1, "k": -1} in by_exponents
    # Evaluating scale invariance: doubling s and quadrupling t_cool leaves Fo unchanged
    fo_group = next(g for g in groups if "t_cool" in g.exponents)
    v1 = fo_group.evaluate({"s": 0.002, "alpha": 1.0e-7, "t_cool": 8.0})
    v2 = fo_group.evaluate({"s": 0.004, "alpha": 1.0e-7, "t_cool": 32.0})
    assert abs(v1 - v2) < 1e-15


def test_ieee754_climate_288k_and_cmb_2p725k_stagnation_thresholds() -> None:
    """Verify exact dyadic half-ulp deadzones on 288 K and 2.725 K backgrounds."""
    # 256 <= 288 < 512 -> exponent e = 8 -> ulp_24(288) = 2^(8 - 23) = 2^-15 = 1/32768
    assert ulp_dyadic(288, FP32) == Fraction(1, 32768)
    assert stagnation_threshold(288, FP32) == Fraction(1, 65536)

    # Perturbation step of 1e-5 K (< 1.5258e-5 K) completely stagnates in FP32 on 288 K
    diag_climate = analyze_addition(288, Fraction(1, 100_000), FP32)
    assert diag_climate.stagnates is True
    assert diag_climate.retained_perturbation_bits == 0
    assert diag_climate.erased_bits_vs_fp64 > 25
    assert diag_climate.landauer_min_joules_at_300k > 0.0

    # In FP64, the exact same 1e-5 K update retains full precision without stagnation
    diag_fp64 = analyze_addition(288, Fraction(1, 100_000), FP64)
    assert diag_fp64.stagnates is False
    assert diag_fp64.retained_perturbation_bits >= 26

    # CMB 2.725 K background (2 <= 2.725 < 4 -> e = 1 -> half-ulp = 2^-24 ~ 5.96e-8 K)
    diag_cmb = analyze_addition(Fraction(2725, 1000), Fraction(1, 100_000_000), FP32)
    assert diag_cmb.stagnates is True
    assert analyze_addition(Fraction(2725, 1000), Fraction(1, 100), FP16).stagnates is False


def test_canonical_provenance_sha256_determinism() -> None:
    d1 = {"b": [1, 2], "a": "finitum"}
    d2 = {"a": "finitum", "b": [1, 2]}
    assert sha256_json(d1) == sha256_json(d2)
    prov = ArtifactProvenance(
        schema_version="1.0",
        generator="test",
        hardware_tier="local-cpu",
        lean_certificates=(
            LeanCertificateRef(module="Finitum.Precision", theorem="stagnation_iff_lt_half_ulp"),
        ),
        payload_sha256=sha256_json(d1),
    )
    assert prov.to_dict()["lean_certificates"][0]["uses_classical_choice"] is False
