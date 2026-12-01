"""AlphaEvolve-style finitary symbolic law search over Buckingham-Pi dimensionless groups.

Rather than searching unconstrained raw dimensional coordinate spaces (which fail out-of-
distribution under scale transformations), this module normalizes candidate expression ASTs,
eliminates redundant evaluations via canonical SHA-256 structural hashing, penalizes formula
description length in explicit bits (:func:`ast_bit_cost`), and evolves compact laws over
:func:`finitum_core.buckingham_pi_basis` invariants within a strict :class:`DiscoveryBudget`.
"""

from __future__ import annotations

import math
import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from finitum_core import (
    LENGTH,
    MASS,
    TEMPERATURE,
    TIME,
    PiGroup,
    QuantitySpec,
    buckingham_pi_basis,
    sha256_bytes,
)

type UnaryKind = Literal["log", "exp", "sqrt", "square"]
type BinaryKind = Literal["+", "-", "*", "/"]
type FloatArray = NDArray[np.float64]

_UNARY_OPS: tuple[UnaryKind, ...] = ("log", "exp", "sqrt", "square")
_BINARY_OPS: tuple[BinaryKind, ...] = ("+", "-", "*", "/")
_CHEAP_CONSTANTS: frozenset[float] = frozenset({-2.0, -1.0, 0.0, 0.5, 1.0, 2.0})
_ZERO_TOL: float = 1e-12


@dataclass(frozen=True, slots=True)
class Const:
    """Finite floating-point constant leaf in an expression AST."""

    value: float


@dataclass(frozen=True, slots=True)
class Var:
    """Named dimensionless Pi-group (or physical variable) leaf."""

    name: str


@dataclass(frozen=True, slots=True)
class UnaryOp:
    """Unary elementary operator node (``log``, ``exp``, ``sqrt``, ``square``)."""

    op: UnaryKind
    operand: ExprNode


@dataclass(frozen=True, slots=True)
class BinaryOp:
    """Binary algebraic operator node (``+``, ``-``, ``*``, ``/``)."""

    op: BinaryKind
    left: ExprNode
    right: ExprNode


type ExprNode = Const | Var | UnaryOp | BinaryOp


@dataclass(frozen=True, slots=True)
class DiscoveryBudget:
    """Hard resource envelope governing finitary evolutionary law search."""

    max_evaluations: int = 240
    max_ast_bits: int = 96
    max_cost_usd: float = 0.05
    cost_per_eval_usd: float = 1e-4

    def __post_init__(self) -> None:
        if self.max_evaluations < 1 or self.max_ast_bits < 8:
            msg = "max_evaluations >= 1 and max_ast_bits >= 8 are required"
            raise ValueError(msg)
        if self.max_cost_usd <= 0.0 or self.cost_per_eval_usd < 0.0:
            msg = "max_cost_usd > 0 and cost_per_eval_usd >= 0 are required"
            raise ValueError(msg)


@dataclass(frozen=True, slots=True)
class CandidateLaw:
    """Evaluated symbolic formula with MDL bit complexity and structural SHA-256 hash."""

    expr: ExprNode
    formula: str
    ast_sha256: str
    bit_cost: int
    rel_rmse: float
    mdl_objective: float


@dataclass(frozen=True, slots=True)
class DiscoveryRunResult:
    """Summary of a deterministic evolutionary symbolic discovery run."""

    best: CandidateLaw
    evaluations_used: int
    deduplicated_skips: int
    budget_spent_usd: float
    pareto_front: tuple[CandidateLaw, ...]


def _clean_float(val: float) -> float:
    if not math.isfinite(val) or abs(val) < _ZERO_TOL:
        return 0.0
    if abs(val - 1.0) < _ZERO_TOL:
        return 1.0
    if abs(val + 1.0) < _ZERO_TOL:
        return -1.0
    return round(float(val), 8)


def _raw_sexpr(node: ExprNode) -> str:
    if isinstance(node, Const):
        return f"(const {node.value:.8g})"
    if isinstance(node, Var):
        return f"(var {node.name})"
    if isinstance(node, UnaryOp):
        return f"({node.op} {_raw_sexpr(node.operand)})"
    return f"({node.op} {_raw_sexpr(node.left)} {_raw_sexpr(node.right)})"


def _eval_scalar_unary(op: UnaryKind, val: float) -> float | None:
    if op == "log":
        return math.log(val) if val > 0.0 else None
    if op == "sqrt":
        return math.sqrt(val) if val >= 0.0 else None
    if op == "exp":
        return math.exp(val) if abs(val) <= 40.0 else None
    return val * val if abs(val) <= 1e100 else None


def _normalize_unary(op: UnaryKind, child: ExprNode) -> ExprNode:
    if isinstance(child, Const):
        folded = _eval_scalar_unary(op, child.value)
        if folded is not None and math.isfinite(folded):
            return Const(_clean_float(folded))
    if op == "log" and isinstance(child, UnaryOp) and child.op == "exp":
        return child.operand
    return UnaryOp(op, child)


def _fold_const_binary(op: BinaryKind, a: float, b: float) -> ExprNode | None:
    if op == "+":
        return Const(_clean_float(a + b))
    if op == "-":
        return Const(_clean_float(a - b))
    if op == "*":
        return Const(_clean_float(a * b))
    if abs(b) > _ZERO_TOL:
        return Const(_clean_float(a / b))
    return None


def _normalize_add(left: ExprNode, right: ExprNode) -> ExprNode:
    if isinstance(left, Const) and left.value == 0.0:
        return right
    if isinstance(right, Const) and right.value == 0.0:
        return left
    a, b = (left, right) if _raw_sexpr(left) <= _raw_sexpr(right) else (right, left)
    return BinaryOp("+", a, b)


def _normalize_sub(left: ExprNode, right: ExprNode) -> ExprNode:
    if isinstance(right, Const) and right.value == 0.0:
        return left
    if _raw_sexpr(left) == _raw_sexpr(right):
        return Const(0.0)
    return BinaryOp("-", left, right)


def _normalize_mul(left: ExprNode, right: ExprNode) -> ExprNode:
    if (isinstance(left, Const) and left.value == 0.0) or (
        isinstance(right, Const) and right.value == 0.0
    ):
        return Const(0.0)
    if isinstance(left, Const) and left.value == 1.0:
        return right
    if isinstance(right, Const) and right.value == 1.0:
        return left
    a, b = (left, right) if _raw_sexpr(left) <= _raw_sexpr(right) else (right, left)
    return BinaryOp("*", a, b)


def _normalize_div(left: ExprNode, right: ExprNode) -> ExprNode:
    if isinstance(right, Const) and right.value == 1.0:
        return left
    if (
        isinstance(left, Const)
        and left.value == 0.0
        and not (isinstance(right, Const) and right.value == 0.0)
    ):
        return Const(0.0)
    if _raw_sexpr(left) == _raw_sexpr(right) and not (
        isinstance(right, Const) and right.value == 0.0
    ):
        return Const(1.0)
    return BinaryOp("/", left, right)


def _dispatch_binary_norm(op: BinaryKind, left: ExprNode, right: ExprNode) -> ExprNode:
    if op == "+":
        return _normalize_add(left, right)
    if op == "-":
        return _normalize_sub(left, right)
    if op == "*":
        return _normalize_mul(left, right)
    return _normalize_div(left, right)


def normalize_ast(node: ExprNode) -> ExprNode:
    """Normalize ``node`` via commutative sorting, constant folding, and identity elimination."""
    if isinstance(node, Const):
        return Const(_clean_float(node.value))
    if isinstance(node, Var):
        return node
    if isinstance(node, UnaryOp):
        return _normalize_unary(node.op, normalize_ast(node.operand))

    left = normalize_ast(node.left)
    right = normalize_ast(node.right)
    if isinstance(left, Const) and isinstance(right, Const):
        folded = _fold_const_binary(node.op, left.value, right.value)
        if folded is not None:
            return folded
    return _dispatch_binary_norm(node.op, left, right)


def canonical_repr(node: ExprNode) -> str:
    """Return canonical S-expression of ``normalize_ast(node)``."""
    return _raw_sexpr(normalize_ast(node))


def ast_sha256(node: ExprNode) -> str:
    """Content-addressed SHA-256 digest of the algebraically normalized expression AST."""
    return sha256_bytes(canonical_repr(node).encode("utf-8"))


def format_expr(node: ExprNode) -> str:
    """Render an expression AST in human-readable mathematical notation."""
    if isinstance(node, Const):
        return f"{node.value:.6g}"
    if isinstance(node, Var):
        return node.name
    if isinstance(node, UnaryOp):
        inner = format_expr(node.operand)
        return f"({inner})^2" if node.op == "square" else f"{node.op}({inner})"
    return f"({format_expr(node.left)} {node.op} {format_expr(node.right)})"


def ast_bit_cost(node: ExprNode) -> int:
    """Finitary description length of ``node`` in bits (2 tag bits + payload/selector bits)."""
    if isinstance(node, Const):
        return 8 if node.value in _CHEAP_CONSTANTS else 18
    if isinstance(node, Var):
        return 6
    if isinstance(node, UnaryOp):
        return 4 + ast_bit_cost(node.operand)
    return 4 + ast_bit_cost(node.left) + ast_bit_cost(node.right)


def _eval_unary_array(op: UnaryKind, arr: FloatArray) -> FloatArray:
    if op == "log":
        return np.where(arr > 0.0, np.log(np.where(arr > 0.0, arr, 1.0)), np.nan)
    if op == "sqrt":
        return np.where(arr >= 0.0, np.sqrt(np.where(arr >= 0.0, arr, 0.0)), np.nan)
    if op == "exp":
        clamped = np.clip(arr, -80.0, 80.0)
        return np.where(np.abs(arr) <= 80.0, np.exp(clamped), np.nan)
    return np.where(np.abs(arr) <= 1e150, arr * arr, np.nan)


def _eval_binary_array(op: BinaryKind, lhs: FloatArray, rhs: FloatArray) -> FloatArray:
    if op == "+":
        return lhs + rhs
    if op == "-":
        return lhs - rhs
    if op == "*":
        return lhs * rhs
    safe_rhs = np.where(np.abs(rhs) > _ZERO_TOL, rhs, 1.0)
    return np.where(np.abs(rhs) > _ZERO_TOL, lhs / safe_rhs, np.nan)


def evaluate_ast(node: ExprNode, env: Mapping[str, FloatArray]) -> FloatArray:
    """Vectorized domain-safe evaluation returning ``NaN`` on domain singularities."""
    first = next(iter(env.values()))
    n_rows = first.shape[0]
    with np.errstate(all="ignore"):
        if isinstance(node, Const):
            return np.full(n_rows, node.value, dtype=np.float64)
        if isinstance(node, Var):
            return np.asarray(env[node.name], dtype=np.float64)
        if isinstance(node, UnaryOp):
            return _eval_unary_array(node.op, evaluate_ast(node.operand, env))
        return _eval_binary_array(
            node.op, evaluate_ast(node.left, env), evaluate_ast(node.right, env)
        )


def _fit_multiplicative_scale(pred: FloatArray, target: FloatArray) -> float | None:
    if not np.all(np.isfinite(pred)):
        return None
    safe_target = np.where(np.abs(target) > _ZERO_TOL, target, 1.0)
    design = pred / safe_target
    denom = float(np.dot(design, design))
    if not math.isfinite(denom) or denom <= _ZERO_TOL:
        return None
    scale = float(np.dot(design, np.ones_like(design)) / denom)
    return scale if math.isfinite(scale) and abs(scale) <= 1e6 else None


def _replace_additive_const(node: ExprNode, new_val: float) -> ExprNode | None:
    if isinstance(node, BinaryOp):
        if node.op == "+" and isinstance(node.left, Const):
            return BinaryOp("+", Const(new_val), node.right)
        if node.op == "+" and isinstance(node.right, Const):
            return BinaryOp("+", node.left, Const(new_val))
        left_rep = _replace_additive_const(node.left, new_val)
        if left_rep is not None:
            return BinaryOp(node.op, left_rep, node.right)
        right_rep = _replace_additive_const(node.right, new_val)
        if right_rep is not None:
            return BinaryOp(node.op, node.left, right_rep)
    if isinstance(node, UnaryOp):
        inner = _replace_additive_const(node.operand, new_val)
        if inner is not None:
            return UnaryOp(node.op, inner)
    return None


def _relative_rmse(pred: FloatArray, target: FloatArray) -> float | None:
    if not np.all(np.isfinite(pred)):
        return None
    denom = np.maximum(np.abs(target), _ZERO_TOL)
    rel = (pred - target) / denom
    val = float(np.sqrt(np.mean(rel * rel)))
    return val if math.isfinite(val) else None


def _score_scaled_node(
    cand: ExprNode,
    env: Mapping[str, FloatArray],
    target: FloatArray,
    max_ast_bits: int,
) -> tuple[ExprNode, float] | None:
    raw = evaluate_ast(cand, env)
    scale = _fit_multiplicative_scale(raw, target)
    if scale is None:
        return None
    scaled_expr = normalize_ast(
        cand if abs(scale - 1.0) < 1e-3 else BinaryOp("*", Const(round(scale, 6)), cand)
    )
    if ast_bit_cost(scaled_expr) > max_ast_bits:
        if ast_bit_cost(cand) > max_ast_bits:
            return None
        scaled_expr = cand
    rmse = _relative_rmse(evaluate_ast(scaled_expr, env), target)
    return None if rmse is None else (scaled_expr, rmse)


def _strip_outer_scale(node: ExprNode) -> ExprNode:
    if isinstance(node, BinaryOp) and node.op == "*":
        if isinstance(node.left, Const):
            return node.right
        if isinstance(node.right, Const):
            return node.left
    return node


def _polish_candidate(
    base_node: ExprNode,
    env: Mapping[str, FloatArray],
    target: FloatArray,
    max_ast_bits: int,
) -> tuple[ExprNode, float] | None:
    core_node = _strip_outer_scale(base_node)
    best = _score_scaled_node(core_node, env, target, max_ast_bits)
    coarse_offsets = (0.25, 0.35, 0.45, 0.55)
    best_offset: float | None = None

    for offset in coarse_offsets:
        shifted = _replace_additive_const(core_node, offset)
        if shifted is None:
            continue
        scored = _score_scaled_node(normalize_ast(shifted), env, target, max_ast_bits)
        if scored is not None and (best is None or scored[1] < best[1]):
            best = scored
            best_offset = offset

    if best_offset is None:
        return best

    for delta in (-0.06, -0.03, -0.01, 0.01, 0.03, 0.06):
        refined = _replace_additive_const(core_node, round(best_offset + delta, 6))
        if refined is None:
            continue
        scored = _score_scaled_node(normalize_ast(refined), env, target, max_ast_bits)
        if scored is not None and (best is None or scored[1] < best[1]):
            best = scored
    return best


def _collect_subtrees(node: ExprNode) -> list[ExprNode]:
    items: list[ExprNode] = [node]
    if isinstance(node, UnaryOp):
        items.extend(_collect_subtrees(node.operand))
    elif isinstance(node, BinaryOp):
        items.extend(_collect_subtrees(node.left))
        items.extend(_collect_subtrees(node.right))
    return items


def _replace_random_subtree(node: ExprNode, replacement: ExprNode, rng: random.Random) -> ExprNode:
    if rng.random() < 0.35 or isinstance(node, (Const, Var)):
        return replacement
    if isinstance(node, UnaryOp):
        return UnaryOp(node.op, _replace_random_subtree(node.operand, replacement, rng))
    if rng.random() < 0.5:
        return BinaryOp(node.op, _replace_random_subtree(node.left, replacement, rng), node.right)
    return BinaryOp(node.op, node.left, _replace_random_subtree(node.right, replacement, rng))


def _seed_primitives(var_names: Sequence[str]) -> list[ExprNode]:
    seeds: list[ExprNode] = []
    atoms: list[ExprNode] = []
    for name in var_names:
        v = Var(name)
        inv_v = BinaryOp("/", Const(1.0), v)
        shifted_inv = BinaryOp("+", inv_v, Const(0.5))
        log_v = UnaryOp("log", v)
        atoms.extend((v, inv_v, shifted_inv, log_v))
        seeds.extend((v, inv_v, log_v, shifted_inv, UnaryOp("sqrt", v)))
    for idx_a, left in enumerate(atoms):
        for right in atoms[idx_a + 1 :]:
            seeds.append(BinaryOp("*", left, right))
            seeds.append(BinaryOp("+", left, right))
    return seeds


def _offset_random_subtree(node: ExprNode, offset: float, rng: random.Random) -> ExprNode:
    if isinstance(node, (Const, Var)) or rng.random() < 0.35:
        return BinaryOp("+", node, Const(offset))
    if isinstance(node, UnaryOp):
        return UnaryOp(node.op, _offset_random_subtree(node.operand, offset, rng))
    if rng.random() < 0.5:
        return BinaryOp(node.op, _offset_random_subtree(node.left, offset, rng), node.right)
    return BinaryOp(node.op, node.left, _offset_random_subtree(node.right, offset, rng))


def _mutate_expr(
    parent: ExprNode,
    mate: ExprNode,
    var_names: Sequence[str],
    rng: random.Random,
) -> ExprNode:
    p_core = _strip_outer_scale(parent)
    m_core = _strip_outer_scale(mate)
    roll = rng.random()
    if roll < 0.30:
        donor = rng.choice(_collect_subtrees(m_core))
        return _replace_random_subtree(p_core, donor, rng)
    if roll < 0.55:
        leaf_var = Var(rng.choice(var_names))
        atom_choices: tuple[ExprNode, ...] = (
            leaf_var,
            BinaryOp("/", Const(1.0), leaf_var),
            UnaryOp("log", leaf_var),
            Const(0.5),
        )
        atom = rng.choice(atom_choices)
        op = rng.choice(_BINARY_OPS)
        return BinaryOp(op, p_core, atom)
    if roll < 0.80:
        return _offset_random_subtree(p_core, 0.5, rng)
    if roll < 0.90:
        return UnaryOp(rng.choice(_UNARY_OPS), p_core)
    return rng.choice(_collect_subtrees(p_core))


def _compute_pareto_front(candidates: Sequence[CandidateLaw]) -> tuple[CandidateLaw, ...]:
    by_bits = sorted(candidates, key=lambda c: (c.bit_cost, c.rel_rmse, c.ast_sha256))
    front: list[CandidateLaw] = []
    best_rmse = math.inf
    for cand in by_bits:
        if cand.rel_rmse < best_rmse - 1e-9:
            front.append(cand)
            best_rmse = cand.rel_rmse
    return tuple(front)


class _SearchTracker:
    __slots__ = (
        "_attempts",
        "_bit_penalty",
        "_budget",
        "_env",
        "_max_attempts",
        "_target",
        "dedup_skips",
        "evals_used",
        "evaluated",
        "seen_hashes",
        "spent_usd",
    )

    def __init__(
        self,
        env: Mapping[str, FloatArray],
        target: FloatArray,
        budget: DiscoveryBudget,
        bit_penalty: float,
    ) -> None:
        self._env = env
        self._target = target
        self._budget = budget
        self._bit_penalty = bit_penalty
        self._attempts = 0
        self._max_attempts = 8 * budget.max_evaluations
        self.seen_hashes: set[str] = set()
        self.evaluated: list[CandidateLaw] = []
        self.evals_used = 0
        self.spent_usd = 0.0
        self.dedup_skips = 0

    def can_continue(self) -> bool:
        return (
            self._attempts < self._max_attempts
            and self.evals_used < self._budget.max_evaluations
            and self.spent_usd + self._budget.cost_per_eval_usd <= self._budget.max_cost_usd + 1e-15
        )

    def try_evaluate(self, raw_node: ExprNode) -> None:
        if not self.can_continue():
            return
        self._attempts += 1
        norm = normalize_ast(raw_node)
        if ast_bit_cost(norm) > self._budget.max_ast_bits:
            return
        digest = ast_sha256(norm)
        if digest in self.seen_hashes:
            self.dedup_skips += 1
            return
        self.seen_hashes.add(digest)
        self.evals_used += 1
        self.spent_usd += self._budget.cost_per_eval_usd

        polished = _polish_candidate(norm, self._env, self._target, self._budget.max_ast_bits)
        if polished is None:
            return
        final_expr, rmse = polished
        final_hash = ast_sha256(final_expr)
        self.seen_hashes.add(final_hash)
        bits = ast_bit_cost(final_expr)
        self.evaluated.append(
            CandidateLaw(
                expr=final_expr,
                formula=format_expr(final_expr),
                ast_sha256=final_hash,
                bit_cost=bits,
                rel_rmse=rmse,
                mdl_objective=rmse + self._bit_penalty * bits,
            )
        )


def _fallback_constant_law(
    env: Mapping[str, FloatArray],
    target: FloatArray,
    bit_penalty_weight: float,
) -> CandidateLaw:
    fallback = Const(float(np.mean(target)))
    rmse = _relative_rmse(evaluate_ast(fallback, env), target) or 1.0
    bits = ast_bit_cost(fallback)
    return CandidateLaw(
        expr=fallback,
        formula=format_expr(fallback),
        ast_sha256=ast_sha256(fallback),
        bit_cost=bits,
        rel_rmse=rmse,
        mdl_objective=rmse + bit_penalty_weight * bits,
    )


def evolve_dimensionless_law(
    feature_env: Mapping[str, FloatArray],
    target: FloatArray,
    *,
    budget: DiscoveryBudget | None = None,
    bit_penalty_weight: float = 1.5e-4,
    seed: int = 42,
) -> DiscoveryRunResult:
    """Deterministically evolve a minimum-description-length symbolic law within ``budget``."""
    if not feature_env:
        msg = "feature_env must contain at least one variable"
        raise ValueError(msg)
    eff_budget = budget if budget is not None else DiscoveryBudget()
    var_names = tuple(feature_env.keys())
    rng = random.Random(seed)
    tracker = _SearchTracker(feature_env, target, eff_budget, bit_penalty_weight)

    for seed_expr in _seed_primitives(var_names):
        tracker.try_evaluate(seed_expr)

    while tracker.can_continue() and tracker.evaluated:
        pool = sorted(tracker.evaluated, key=lambda c: c.mdl_objective)[:16]
        k_tourn = min(3, len(pool))
        p1 = min(rng.sample(pool, k=k_tourn), key=lambda c: c.mdl_objective)
        p2 = min(rng.sample(pool, k=k_tourn), key=lambda c: c.mdl_objective)
        tracker.try_evaluate(_mutate_expr(p1.expr, p2.expr, var_names, rng))

    if not tracker.evaluated:
        tracker.evaluated.append(_fallback_constant_law(feature_env, target, bit_penalty_weight))

    best = min(tracker.evaluated, key=lambda c: (c.mdl_objective, c.ast_sha256))
    return DiscoveryRunResult(
        best=best,
        evaluations_used=tracker.evals_used,
        deduplicated_skips=tracker.dedup_skips,
        budget_spent_usd=round(tracker.spent_usd, 8),
        pareto_front=_compute_pareto_front(tracker.evaluated),
    )


def robin_cooling_pi_groups() -> tuple[PiGroup, PiGroup, PiGroup]:
    """Derive exact Fourier (``Fo``), Biot (``Bi``), and excess-temperature (``theta_0``) groups."""
    specs = (
        QuantitySpec("s", LENGTH, "Half-wall thickness"),
        QuantitySpec("alpha", (LENGTH**2) / TIME, "Thermal diffusivity"),
        QuantitySpec("k", MASS * LENGTH / (TIME**3 * TEMPERATURE), "Thermal conductivity"),
        QuantitySpec("dT_eject", TEMPERATURE, "Ejection excess temperature"),
        QuantitySpec("t_cool", TIME, "Solidification cooling time"),
        QuantitySpec("h", MASS / (TIME**3 * TEMPERATURE), "Convective heat-transfer coefficient"),
        QuantitySpec("dT_0", TEMPERATURE, "Initial melt excess temperature"),
    )
    groups = buckingham_pi_basis(specs)
    fo = next(g for g in groups if "t_cool" in g.exponents)
    bi = next(g for g in groups if "h" in g.exponents)
    theta_0 = next(g for g in groups if "dT_0" in g.exponents)
    return fo, bi, theta_0


def _robin_eigenvalue(mode_idx: int, biot: float) -> float:
    lo = mode_idx * math.pi + 1e-12
    hi = mode_idx * math.pi + 0.5 * math.pi - 1e-12
    for _ in range(52):
        mid = 0.5 * (lo + hi)
        if mid * math.tan(mid) < biot:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def exact_robin_fourier_number(biot: float, theta_0: float, n_modes: int = 5) -> float:
    """Exact 1D slab PDE Fourier number solving ``sum_m A_m exp(-zeta_m^2 Fo) = 1 / theta_0``."""
    if biot <= 0.0 or theta_0 <= 1.0:
        msg = f"Expected biot > 0 and theta_0 > 1, got biot={biot}, theta_0={theta_0}"
        raise ValueError(msg)
    target_ratio = 1.0 / theta_0
    modes: list[tuple[float, float]] = []
    for m in range(n_modes):
        zeta = _robin_eigenvalue(m, biot)
        amp = 2.0 * math.sin(zeta) / (zeta + math.sin(zeta) * math.cos(zeta))
        modes.append((amp, zeta * zeta))

    lo = 0.0
    hi = 20.0 * (1.0 / biot + 0.5) * math.log(theta_0)
    for _ in range(56):
        mid = 0.5 * (lo + hi)
        midplane_theta = sum(amp * math.exp(-z2 * mid) for amp, z2 in modes)
        if midplane_theta > target_ratio:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def generate_robin_cooling_dataset(
    n_cases: int,
    *,
    thickness_range_m: tuple[float, float],
    seed: int,
) -> dict[str, FloatArray]:
    """Sample physical Robin slab cooling cases and solve exact 5-mode PDE cooling times."""
    rng = np.random.default_rng(seed)
    s = rng.uniform(thickness_range_m[0], thickness_range_m[1], size=n_cases)
    alpha = rng.uniform(0.8e-7, 1.8e-7, size=n_cases)
    k = rng.uniform(0.18, 0.35, size=n_cases)
    h = rng.uniform(80.0, 900.0, size=n_cases)
    dt_eject = rng.uniform(25.0, 45.0, size=n_cases)
    theta_0 = rng.uniform(2.5, 7.5, size=n_cases)
    dt_0 = dt_eject * theta_0

    bi = (h * s) / k
    fo = np.array(
        [
            exact_robin_fourier_number(float(b), float(th))
            for b, th in zip(bi, theta_0, strict=True)
        ],
        dtype=np.float64,
    )
    t_cool = (s * s / alpha) * fo
    return {
        "s": s,
        "alpha": alpha,
        "k": k,
        "h": h,
        "dT_0": dt_0,
        "dT_eject": dt_eject,
        "Bi": bi,
        "theta_0": theta_0,
        "Fo": fo,
        "t_cool": t_cool,
    }


@dataclass(frozen=True, slots=True)
class RobinScalingBenchmark:
    """Comparison of dimensionless Pi-law vs raw dimensional law across 4x OOD wall scaling."""

    pi_law: DiscoveryRunResult
    raw_law: DiscoveryRunResult
    in_dist_pi_rel_rmse: float
    ood_4x_pi_rel_rmse: float
    in_dist_raw_rel_rmse: float
    ood_4x_raw_rel_rmse: float


def run_robin_cooling_benchmark(
    *,
    n_train: int = 120,
    n_ood: int = 120,
    budget: DiscoveryBudget | None = None,
    seed: int = 42,
) -> RobinScalingBenchmark:
    """Benchmark Buckingham-Pi law discovery vs raw dimensional search on 4x OOD walls."""
    eff_budget = (
        budget if budget is not None else DiscoveryBudget(max_evaluations=220, max_ast_bits=88)
    )
    train = generate_robin_cooling_dataset(n_train, thickness_range_m=(0.001, 0.003), seed=seed)
    ood_4x = generate_robin_cooling_dataset(
        n_ood, thickness_range_m=(0.004, 0.012), seed=seed + 100
    )

    pi_res = evolve_dimensionless_law(
        {"Bi": train["Bi"], "theta_0": train["theta_0"]},
        train["Fo"],
        budget=eff_budget,
        seed=seed,
    )
    raw_features_train = {key: train[key] for key in ("s", "alpha", "k", "h", "dT_0", "dT_eject")}
    raw_res = evolve_dimensionless_law(
        raw_features_train,
        train["t_cool"],
        budget=eff_budget,
        seed=seed,
    )

    fo_train_hat = evaluate_ast(pi_res.best.expr, {"Bi": train["Bi"], "theta_0": train["theta_0"]})
    t_train_pi = (train["s"] ** 2 / train["alpha"]) * fo_train_hat
    fo_ood_hat = evaluate_ast(pi_res.best.expr, {"Bi": ood_4x["Bi"], "theta_0": ood_4x["theta_0"]})
    t_ood_pi = (ood_4x["s"] ** 2 / ood_4x["alpha"]) * fo_ood_hat

    raw_features_ood = {key: ood_4x[key] for key in ("s", "alpha", "k", "h", "dT_0", "dT_eject")}
    t_train_raw = evaluate_ast(raw_res.best.expr, raw_features_train)
    t_ood_raw = evaluate_ast(raw_res.best.expr, raw_features_ood)

    return RobinScalingBenchmark(
        pi_law=pi_res,
        raw_law=raw_res,
        in_dist_pi_rel_rmse=_relative_rmse(t_train_pi, train["t_cool"]) or math.inf,
        ood_4x_pi_rel_rmse=_relative_rmse(t_ood_pi, ood_4x["t_cool"]) or math.inf,
        in_dist_raw_rel_rmse=_relative_rmse(t_train_raw, train["t_cool"]) or math.inf,
        ood_4x_raw_rel_rmse=_relative_rmse(t_ood_raw, ood_4x["t_cool"]) or math.inf,
    )
