# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0

"""Exact dyadic finite-precision bounds and Landauer bit-erasure accounting.

Synthetic continuum calculus assumes addition B + delta preserves all information
for arbitrarily small delta != 0. On physical p-bit IEEE-754 hardware, whenever
|delta| < (1/2) * ulp_p(B) (away from downward power-of-two boundaries), round-to-
nearest-even collapses B (+) delta = B, erasing 100% of the physical perturbation.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction

# Exact SI 2019 redefinition of the Boltzmann constant k_B = 1.380649e-23 J/K
BOLTZMANN_J_PER_K: float = 1.380649e-23
LN2: float = math.log(2.0)


@dataclass(frozen=True, slots=True)
class FloatFormat:
    """Finite binary floating-point format with p significand bits (including hidden bit)."""

    name: str
    exponent_bits: int
    significand_bits: int

    @property
    def total_bits(self) -> int:
        return 1 + self.exponent_bits + (self.significand_bits - 1)


FP64 = FloatFormat("binary64", exponent_bits=11, significand_bits=53)
FP32 = FloatFormat("binary32", exponent_bits=8, significand_bits=24)
TF32 = FloatFormat("tensorfloat32", exponent_bits=8, significand_bits=11)
BF16 = FloatFormat("bfloat16", exponent_bits=8, significand_bits=8)
FP16 = FloatFormat("binary16", exponent_bits=5, significand_bits=11)


def _floor_log2_positive(value: Fraction) -> int:
    """Exact integer floor(log2(value)) for positive rational value > 0."""
    if value <= 0:
        msg = f"Expected strictly positive rational, got {value}"
        raise ValueError(msg)
    num, den = value.numerator, value.denominator
    # Shift until 2^e <= num/den < 2^(e+1)
    exp = num.bit_length() - den.bit_length()
    if exp >= 0:
        if (num >> exp) < den:
            exp -= 1
    elif (num << (-exp)) < den:
        exp -= 1
    return exp


def ulp_dyadic(background: float | Fraction, fmt: FloatFormat) -> Fraction:
    """Exact unit in the last place ulp_p(|B|) = 2^{floor(log2(|B|)) - (p - 1)} in Q."""
    q = abs(Fraction(background))
    if q == 0:
        min_normal_exp = 2 - (1 << (fmt.exponent_bits - 1))
        return Fraction(1, 1 << (-(min_normal_exp - (fmt.significand_bits - 1))))
    exp = _floor_log2_positive(q)
    shift = exp - (fmt.significand_bits - 1)
    return Fraction(1 << shift, 1) if shift >= 0 else Fraction(1, 1 << (-shift))


def stagnation_threshold(background: float | Fraction, fmt: FloatFormat) -> Fraction:
    """Exact half-ulp stagnation radius (1/2) * ulp_p(|B|) where B (+) delta == B."""
    return ulp_dyadic(background, fmt) / 2


def landauer_heat_joules(erased_bits: float, temperature_kelvin: float = 300.0) -> float:
    """Minimum thermodynamic heat dissipated by irreversibly erasing ``erased_bits`` bits."""
    if erased_bits < 0.0 or temperature_kelvin < 0.0:
        msg = "erased_bits and temperature_kelvin must be non-negative"
        raise ValueError(msg)
    return erased_bits * BOLTZMANN_J_PER_K * temperature_kelvin * LN2


@dataclass(frozen=True, slots=True)
class PrecisionDiagnostic:
    """Exact precision & information-loss audit for adding perturbation delta to background B."""

    format_name: str
    significand_bits: int
    ulp: Fraction
    half_ulp: Fraction
    stagnates: bool
    retained_perturbation_bits: int
    erased_bits_vs_fp64: int
    landauer_min_joules_at_300k: float


def analyze_addition(
    background: float | Fraction,
    perturbation: float | Fraction,
    fmt: FloatFormat = FP32,
) -> PrecisionDiagnostic:
    """Audit whether adding ``perturbation`` to ``background`` stagnates in ``fmt``."""
    b_q = abs(Fraction(background))
    d_q = abs(Fraction(perturbation))
    ulp = ulp_dyadic(b_q, fmt)
    half_ulp = ulp / 2
    stagnates = d_q > 0 and d_q < half_ulp

    if d_q == 0 or stagnates:
        retained = 0
    else:
        ratio = d_q / ulp
        retained = min(fmt.significand_bits, max(0, _floor_log2_positive(ratio) + 1))

    fp64_ulp = ulp_dyadic(b_q, FP64)
    if d_q == 0 or d_q < fp64_ulp / 2:
        fp64_retained = 0
    else:
        fp64_retained = min(
            FP64.significand_bits,
            max(0, _floor_log2_positive(d_q / fp64_ulp) + 1),
        )

    erased = max(0, fp64_retained - retained)
    return PrecisionDiagnostic(
        format_name=fmt.name,
        significand_bits=fmt.significand_bits,
        ulp=ulp,
        half_ulp=half_ulp,
        stagnates=stagnates,
        retained_perturbation_bits=retained,
        erased_bits_vs_fp64=erased,
        landauer_min_joules_at_300k=landauer_heat_joules(float(erased), 300.0),
    )
