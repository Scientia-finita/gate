# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0
"""Expression AST representation, algebraic normalization, MDL bit cost, and evaluation."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import numpy as np
from numpy.typing import NDArray

from finitum_core import sha256_bytes

if TYPE_CHECKING:
    from collections.abc import Mapping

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


__all__ = [
    "_BINARY_OPS",
    "_UNARY_OPS",
    "_ZERO_TOL",
    "BinaryKind",
    "BinaryOp",
    "Const",
    "ExprNode",
    "FloatArray",
    "UnaryKind",
    "UnaryOp",
    "Var",
    "ast_bit_cost",
    "ast_sha256",
    "canonical_repr",
    "evaluate_ast",
    "format_expr",
    "normalize_ast",
]
