# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0

"""Constructive SI dimensional algebra and exact rational Buckingham Pi solver.

Unlike continuum libraries that approximate nullspaces via floating-point SVD,
this module solves the dimensional matrix D over Q (exact fractions.Fraction)
via Gauss-Jordan Reduced Row Echelon Form (RREF). Every derived Pi-group has
exact rational/coprime-integer exponents with zero rounding error.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction
from functools import reduce
from math import gcd, lcm


@dataclass(frozen=True, slots=True)
class Dimension:
    """SI base-dimension exponent vector over exact rationals Q."""

    length: Fraction = Fraction(0)
    mass: Fraction = Fraction(0)
    time: Fraction = Fraction(0)
    temperature: Fraction = Fraction(0)
    current: Fraction = Fraction(0)
    amount: Fraction = Fraction(0)
    luminosity: Fraction = Fraction(0)

    def as_tuple(self) -> tuple[Fraction, ...]:
        return (
            self.length,
            self.mass,
            self.time,
            self.temperature,
            self.current,
            self.amount,
            self.luminosity,
        )

    @property
    def is_dimensionless(self) -> bool:
        return all(exp == 0 for exp in self.as_tuple())

    def __mul__(self, other: Dimension) -> Dimension:
        return Dimension(*(a + b for a, b in zip(self.as_tuple(), other.as_tuple(), strict=True)))

    def __truediv__(self, other: Dimension) -> Dimension:
        return Dimension(*(a - b for a, b in zip(self.as_tuple(), other.as_tuple(), strict=True)))

    def __pow__(self, power: int | Fraction) -> Dimension:
        p = Fraction(power)
        return Dimension(*(a * p for a in self.as_tuple()))


DIMENSIONLESS = Dimension()
LENGTH = Dimension(length=Fraction(1))
MASS = Dimension(mass=Fraction(1))
TIME = Dimension(time=Fraction(1))
TEMPERATURE = Dimension(temperature=Fraction(1))
CURRENT = Dimension(current=Fraction(1))


@dataclass(frozen=True, slots=True)
class QuantitySpec:
    """Named physical variable with an exact SI dimensional signature."""

    name: str
    dimension: Dimension
    description: str = ""


@dataclass(frozen=True, slots=True)
class PiGroup:
    """Dimensionless Buckingham Pi monomial prod_i q_i^{exponents[q_i]}."""

    exponents: dict[str, int]

    def evaluate(self, values: dict[str, float]) -> float:
        result = 1.0
        for name, exp in self.exponents.items():
            if exp != 0:
                val = values[name]
                if val <= 0.0 and exp < 0:
                    msg = f"Non-positive value {val} for negative exponent on {name!r}"
                    raise ValueError(msg)
                result *= float(val**exp)
        return result

    def format_monomial(self) -> str:
        numer: list[str] = []
        denom: list[str] = []
        for name, exp in self.exponents.items():
            if exp > 0:
                numer.append(name if exp == 1 else f"{name}^{exp}")
            elif exp < 0:
                abs_e = -exp
                denom.append(name if abs_e == 1 else f"{name}^{abs_e}")
        top = " * ".join(numer) if numer else "1"
        if not denom:
            return top
        bottom = " * ".join(denom)
        return f"({top}) / ({bottom})"


def _rref_rational(matrix: list[list[Fraction]]) -> tuple[list[list[Fraction]], list[int]]:
    """In-place Gauss-Jordan RREF over exact rationals Q."""
    rows = len(matrix)
    cols = len(matrix[0]) if rows else 0
    pivots: list[int] = []
    pivot_row = 0

    for col in range(cols):
        if pivot_row >= rows:
            break
        found = next((r for r in range(pivot_row, rows) if matrix[r][col] != 0), None)
        if found is None:
            continue
        matrix[pivot_row], matrix[found] = matrix[found], matrix[pivot_row]
        scale = matrix[pivot_row][col]
        matrix[pivot_row] = [val / scale for val in matrix[pivot_row]]
        for r in range(rows):
            if r != pivot_row and matrix[r][col] != 0:
                factor = matrix[r][col]
                matrix[r] = [
                    cur - factor * piv
                    for cur, piv in zip(matrix[r], matrix[pivot_row], strict=True)
                ]
        pivots.append(col)
        pivot_row += 1

    return matrix, pivots


def _primitive_integer_vector(vec: Sequence[Fraction]) -> list[int]:
    """Scale a non-zero rational vector to coprime integers preserving sign of free pivot."""
    denoms = [v.denominator for v in vec if v != 0]
    common_denom = reduce(lcm, denoms, 1)
    scaled = [int(v * common_denom) for v in vec]
    non_zero = [abs(x) for x in scaled if x != 0]
    common_div = reduce(gcd, non_zero) if non_zero else 1
    return [x // common_div for x in scaled]


def buckingham_pi_basis(quantities: Sequence[QuantitySpec]) -> list[PiGroup]:
    """Constructively compute a basis of dimensionless Pi groups over Q.

    Put repeating core scale variables first in ``quantities`` and target/response
    variables after them: each free variable produces exactly one canonical PiGroup
    whose exponent on that free variable is positive.
    """
    if not quantities:
        return []
    names = [q.name for q in quantities]
    if len(set(names)) != len(names):
        msg = "QuantitySpec names must be unique"
        raise ValueError(msg)

    m = len(quantities)
    matrix: list[list[Fraction]] = [
        [quantities[col].dimension.as_tuple()[row] for col in range(m)] for row in range(7)
    ]
    rref, pivots = _rref_rational(matrix)
    pivot_set = set(pivots)
    free_cols = [c for c in range(m) if c not in pivot_set]

    groups: list[PiGroup] = []
    for free_col in free_cols:
        raw = [Fraction(0)] * m
        raw[free_col] = Fraction(1)
        for row_idx, piv_col in enumerate(pivots):
            raw[piv_col] = -rref[row_idx][free_col]
        ints = _primitive_integer_vector(raw)
        if ints[free_col] < 0:
            ints = [-x for x in ints]
        exponents = {names[idx]: val for idx, val in enumerate(ints) if val != 0}
        # Constructive internal post-check: verify exact dimensionlessness in Q
        combined = DIMENSIONLESS
        for idx, val in enumerate(ints):
            if val != 0:
                combined = combined * (quantities[idx].dimension ** val)
        if not combined.is_dimensionless:
            msg = f"Internal dimensional homogeneity violation for {exponents}"
            raise AssertionError(msg)
        groups.append(PiGroup(exponents=exponents))

    return groups
