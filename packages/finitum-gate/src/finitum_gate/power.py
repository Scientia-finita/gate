# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0

"""Exact finite-sample paired sign-test p-values, trinomial power, and sample-size bounds.

When evaluating a compressed, quantized, or symbolic candidate model against a reference
baseline on the same finite benchmark of ``n_samples`` items, concordant outcomes carry zero
directional signal for the exact McNemar / binomial sign test. Instead, the discordant count
follows ``D ~ Binomial(n_samples, differ_rate)`` and, conditional on ``D = d``, losses follow
``L | D = d ~ Binomial(d, 0.5 + net_loss / (2 * differ_rate))``.

All tail probabilities and binomial walks operate in exact integer dyadics (for small ``d``)
or log-gamma peak-anchored multiplicative recurrences (for large ``d``) so ``N = 10,000``+
never overflows IEEE-754 ``binary64`` and executes in sub-millisecond time.
"""

from __future__ import annotations

import functools
import math
from collections.abc import Iterator
from typing import Literal

DEFAULT_ALPHA: float = 0.05
DEFAULT_TARGET_POWER: float = 0.80
MAX_SAMPLES: int = 100_000

_EXACT_DYADIC_CUTOFF: int = 512
_NEGLIGIBLE_TAIL: float = 1e-18
_LOSS_BISECTION_TOL: float = 1e-9

type SignTestAlternative = Literal["two-sided", "greater", "less"]


def _validate_alpha(alpha: float) -> None:
    if not (math.isfinite(alpha) and 0.0 < alpha < 1.0):
        msg = f"alpha must lie strictly in (0, 1), got {alpha}"
        raise ValueError(msg)


def _validate_target_power(target_power: float) -> None:
    if not (math.isfinite(target_power) and 0.0 < target_power < 1.0):
        msg = f"target_power must lie strictly in (0, 1), got {target_power}"
        raise ValueError(msg)


def _validate_n_samples(n_samples: int) -> None:
    if not 1 <= n_samples <= MAX_SAMPLES:
        msg = f"n_samples must lie in [1, {MAX_SAMPLES}], got {n_samples}"
        raise ValueError(msg)


def _validate_rates(differ_rate: float, net_loss: float) -> float:
    if not (math.isfinite(differ_rate) and 0.0 < differ_rate <= 1.0):
        msg = f"differ_rate must lie in (0, 1], got {differ_rate}"
        raise ValueError(msg)
    if not math.isfinite(net_loss) or net_loss < 0.0 or net_loss > differ_rate + 1e-12:
        msg = f"net_loss must lie in [0, differ_rate={differ_rate}], got {net_loss}"
        raise ValueError(msg)
    return min(net_loss, differ_rate)


def _walk_binomial_terms(
    n: int,
    p: float,
    start: int,
    step: int,
) -> Iterator[tuple[int, float]]:
    """Yield ``(k, P(X = k))`` walking monotonically away from the binomial mode."""
    if not 0 <= start <= n:
        return
    log_comb = math.lgamma(n + 1) - math.lgamma(start + 1) - math.lgamma(n - start + 1)
    prob = math.exp(log_comb + start * math.log(p) + (n - start) * math.log1p(-p))
    odds = p / (1.0 - p)
    k = start
    while True:
        yield k, prob
        nxt = k + step
        if not 0 <= nxt <= n:
            return
        ratio = ((n - k) / (k + 1)) * odds if step == 1 else (k / (n - k + 1)) / odds
        if ratio < 1.0 and prob * ratio / (1.0 - ratio) < _NEGLIGIBLE_TAIL:
            return
        k = nxt
        prob *= ratio


def _binomial_distribution(n: int, p: float) -> Iterator[tuple[int, float]]:
    """Yield non-negligible ``(k, P(X = k))`` terms of ``Binomial(n, p)``."""
    if p >= 1.0:
        yield n, 1.0
        return
    mode = math.floor((n + 1) * p)
    yield from _walk_binomial_terms(n, p, mode, 1)
    yield from _walk_binomial_terms(n, p, mode - 1, -1)


def _binomial_upper_tail(smallest: int, n: int, p: float) -> float:
    """Compute ``P(X >= smallest)`` for ``X ~ Binomial(n, p)`` without overflow."""
    if smallest <= 0:
        return 1.0
    if smallest > n or p <= 0.0:
        return 0.0
    if p >= 1.0:
        return 1.0
    mode = math.floor((n + 1) * p)
    if smallest >= mode:
        tail = math.fsum(prob for _, prob in _walk_binomial_terms(n, p, smallest, 1))
        return min(1.0, max(0.0, tail))
    lower = math.fsum(prob for _, prob in _walk_binomial_terms(n, p, smallest - 1, -1))
    return min(1.0, max(0.0, 1.0 - lower))


def _fair_coin_upper_tail(smallest: int, tosses: int) -> float:
    """Exact or log-scaled upper tail ``P(X >= smallest)`` for ``X ~ Binomial(tosses, 0.5)``."""
    if smallest <= 0:
        return 1.0
    if smallest > tosses:
        return 0.0
    if tosses <= _EXACT_DYADIC_CUTOFF:
        if smallest > tosses // 2:
            ways = sum(math.comb(tosses, k) for k in range(smallest, tosses + 1))
            return ways / (1 << tosses)
        complement = sum(math.comb(tosses, k) for k in range(smallest))
        return 1.0 - complement / (1 << tosses)
    return _binomial_upper_tail(smallest, tosses, 0.5)


def sign_test_pvalue(
    lost: int,
    gained: int,
    alternative: SignTestAlternative = "two-sided",
) -> float:
    """Compute the exact binomial sign-test (McNemar) p-value on discordant counts.

    Parameters
    ----------
    lost:
        Count of items where baseline succeeded and candidate failed.
    gained:
        Count of items where baseline failed and candidate succeeded.
    alternative:
        ``"two-sided"`` tests any directional asymmetry; ``"greater"`` tests net degradation
        (``P(L >= lost)`` under ``p = 0.5``); ``"less"`` tests net improvement
        (``P(L <= lost) == P(G >= gained)`` under ``p = 0.5``).
    """
    if lost < 0 or gained < 0:
        msg = f"lost and gained must be non-negative integers, got lost={lost}, gained={gained}"
        raise ValueError(msg)
    tosses = lost + gained
    if tosses == 0:
        return 1.0
    alt: str = alternative
    if alt == "two-sided":
        larger = max(lost, gained)
        return min(1.0, 2.0 * _fair_coin_upper_tail(larger, tosses))
    if alt == "greater":
        return _fair_coin_upper_tail(lost, tosses)
    if alt == "less":
        return _fair_coin_upper_tail(gained, tosses)
    msg = f"Unsupported alternative {alternative!r}; expected 'two-sided', 'greater', or 'less'"
    raise ValueError(msg)


@functools.lru_cache(maxsize=65536)
def _critical_losses_cached(differing: int, alpha: float) -> int | None:
    if differing <= 0:
        return None
    if sign_test_pvalue(differing, 0) >= alpha:
        return None
    lo = differing // 2 + 1
    if sign_test_pvalue(lo, differing - lo) < alpha:
        return lo
    hi = differing
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if sign_test_pvalue(mid, differing - mid) < alpha:
            hi = mid
        else:
            lo = mid
    return hi


def critical_losses(differing: int, alpha: float = DEFAULT_ALPHA) -> int | None:
    """Return the minimum ``lost`` out of ``differing`` discordant pairs with ``p < alpha``.

    Returns ``None`` when ``differing`` is too small for even an all-loss split
    ``(differing, 0)`` to reach two-sided significance below ``alpha`` (for example
    ``differing <= 5`` at ``alpha=0.05``).
    """
    if differing < 0:
        msg = f"differing must be non-negative, got {differing}"
        raise ValueError(msg)
    _validate_alpha(alpha)
    return _critical_losses_cached(differing, alpha)


class _TrinomialPowerPlan:
    """Cached conditional rejection probabilities across differing counts ``d``."""

    __slots__ = ("_alpha", "_cond_cache", "_differ_rate", "_loss_prob")

    def __init__(self, differ_rate: float, net_loss: float, alpha: float) -> None:
        clamped_loss = _validate_rates(differ_rate, net_loss)
        _validate_alpha(alpha)
        self._differ_rate = differ_rate
        self._alpha = alpha
        self._loss_prob = min(1.0, max(0.0, 0.5 + clamped_loss / (2.0 * differ_rate)))
        self._cond_cache: dict[int, float] = {}

    def _reject_given_differing(self, differing: int) -> float:
        cached = self._cond_cache.get(differing)
        if cached is not None:
            return cached
        crit = _critical_losses_cached(differing, self._alpha)
        prob = 0.0 if crit is None else _binomial_upper_tail(crit, differing, self._loss_prob)
        self._cond_cache[differing] = prob
        return prob

    def power(self, n_samples: int) -> float:
        total = math.fsum(
            prob_d * self._reject_given_differing(d)
            for d, prob_d in _binomial_distribution(n_samples, self._differ_rate)
            if d > 0
        )
        return min(1.0, max(0.0, total))


def paired_power(
    n_samples: int,
    differ_rate: float,
    net_loss: float,
    alpha: float = DEFAULT_ALPHA,
) -> float:
    """Exact finite-sample trinomial statistical power to detect ``net_loss`` at level ``alpha``.

    Sums ``P(D = d) * P(L >= critical_losses(d, alpha) | D = d)`` over
    ``D ~ Binomial(n_samples, differ_rate)`` and
    ``L | D = d ~ Binomial(d, 0.5 + net_loss / (2 * differ_rate))``.
    """
    _validate_n_samples(n_samples)
    return _TrinomialPowerPlan(differ_rate, net_loss, alpha).power(n_samples)


def samples_needed(
    differ_rate: float,
    net_loss: float,
    alpha: float = DEFAULT_ALPHA,
    target_power: float = DEFAULT_TARGET_POWER,
) -> int | None:
    """Find the smallest ``n_samples <= MAX_SAMPLES`` reaching ``target_power`` via bisection."""
    _validate_target_power(target_power)
    plan = _TrinomialPowerPlan(differ_rate, net_loss, alpha)
    lo = 0
    hi = 1
    while plan.power(hi) < target_power:
        if hi == MAX_SAMPLES:
            return None
        lo = hi
        hi = min(2 * hi, MAX_SAMPLES)
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if plan.power(mid) >= target_power:
            hi = mid
        else:
            lo = mid
    return hi


def minimum_detectable_loss(
    n_samples: int,
    differ_rate: float,
    alpha: float = DEFAULT_ALPHA,
    target_power: float = DEFAULT_TARGET_POWER,
) -> float | None:
    """Smallest net proportion loss detectable at ``target_power`` for fixed ``n_samples``.

    Returns ``None`` if even losing 100% of differing items (``net_loss == differ_rate``)
    cannot reach ``target_power``.
    """
    _validate_n_samples(n_samples)
    if not (math.isfinite(differ_rate) and 0.0 < differ_rate <= 1.0):
        msg = f"differ_rate must lie in (0, 1], got {differ_rate}"
        raise ValueError(msg)
    _validate_alpha(alpha)
    _validate_target_power(target_power)

    active_terms: list[tuple[int, float, int]] = []
    for d, prob_d in _binomial_distribution(n_samples, differ_rate):
        if d > 0:
            crit = _critical_losses_cached(d, alpha)
            if crit is not None:
                active_terms.append((d, prob_d, crit))

    max_achievable = math.fsum(prob_d for _, prob_d, _ in active_terms)
    if max_achievable < target_power:
        return None

    def _power_at_loss(loss: float) -> float:
        q = min(1.0, max(0.0, 0.5 + loss / (2.0 * differ_rate)))
        return math.fsum(
            prob_d * _binomial_upper_tail(crit, d, q) for d, prob_d, crit in active_terms
        )

    if _power_at_loss(0.0) >= target_power:
        return 0.0

    lo = 0.0
    hi = differ_rate
    while hi - lo > _LOSS_BISECTION_TOL:
        mid = 0.5 * (lo + hi)
        if _power_at_loss(mid) >= target_power:
            hi = mid
        else:
            lo = mid
    return hi
