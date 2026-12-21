# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0

"""Crash-resilient budgeted evaluation runner with upfront ``HardBudget`` reservation,
automatic fallback model switching, and SQLite WAL idempotency persistence.
"""

from __future__ import annotations

import math
import sqlite3
import threading
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from finitum_core import sha256_json

_MICRODOLLARS_PER_USD = 1_000_000

type RunStatus = Literal["completed", "budget_stopped"]


class SimulatedWorkerCrash(RuntimeError):
    """Injected fault simulating abrupt worker termination mid-evaluation."""


class BudgetExhaustedError(RuntimeError):
    """Raised when remaining unreserved budget cannot cover worst-case item cost."""


class ProviderCallError(RuntimeError):
    """Raised when an upstream model/solver provider fails transiently."""


def _usd_to_micros_ceil(amount_usd: float) -> int:
    if not math.isfinite(amount_usd) or amount_usd < 0.0:
        msg = f"USD amount must be finite and non-negative, got {amount_usd}"
        raise ValueError(msg)
    return math.ceil(amount_usd * _MICRODOLLARS_PER_USD - 1e-12)


def _usd_to_micros_floor(amount_usd: float) -> int:
    if not math.isfinite(amount_usd) or amount_usd < 0.0:
        msg = f"USD amount must be finite and non-negative, got {amount_usd}"
        raise ValueError(msg)
    return math.floor(amount_usd * _MICRODOLLARS_PER_USD + 1e-12)


def _micros_to_usd(micros: int) -> float:
    return micros / _MICRODOLLARS_PER_USD


def _estimate_prompt_tokens(prompt: str) -> int:
    return max(1, (len(prompt.encode("utf-8")) + 3) // 4)


@dataclass(frozen=True, slots=True)
class EvalItem:
    """Single deterministic evaluation prompt and token ceiling."""

    item_id: str
    prompt: str
    max_output_tokens: int = 256


@dataclass(frozen=True, slots=True)
class ModelSpec:
    """Pricing envelope for primary and fallback evaluation models."""

    model_name: str
    input_cost_per_1k_usd: float
    output_cost_per_1k_usd: float

    def worst_case_cost_usd(self, prompt: str, max_output_tokens: int) -> float:
        prompt_tokens = _estimate_prompt_tokens(prompt)
        raw_usd = (prompt_tokens / 1000.0) * self.input_cost_per_1k_usd + (
            max_output_tokens / 1000.0
        ) * self.output_cost_per_1k_usd
        return _micros_to_usd(_usd_to_micros_ceil(raw_usd))


@dataclass(frozen=True, slots=True)
class ProviderResponse:
    """Result returned by an evaluation model/solver invocation."""

    answer: str
    actual_cost_usd: float
    model_used: str


@dataclass(frozen=True, slots=True)
class EvalItemResult:
    """Persisted per-item outcome with exact billed USD and cache status."""

    item_id: str
    idempotency_key: str
    answer: str
    model_used: str
    billed_cost_usd: float
    from_cache: bool


@dataclass(frozen=True, slots=True)
class EvalRunSummary:
    """Summary of a completed or budget-stopped durable evaluation run."""

    run_id: str
    status: RunStatus
    results: tuple[EvalItemResult, ...]
    completed_count: int
    skipped_budget_count: int
    cache_hits: int
    provider_calls: int
    fallback_switches: int
    active_model: str
    budget_limit_usd: float
    total_billed_usd: float


class HardBudget:
    """Exact integer-microdollar upfront reservation and post-call settlement ledger."""

    def __init__(self, limit_usd: float, *, initial_spent_micros: int = 0) -> None:
        limit_micros = _usd_to_micros_floor(limit_usd)
        if initial_spent_micros < 0 or initial_spent_micros > limit_micros:
            msg = (
                f"Invalid initial_spent_micros={initial_spent_micros} "
                f"for limit_micros={limit_micros}"
            )
            raise ValueError(msg)
        self._limit_micros = limit_micros
        self._spent_micros = initial_spent_micros
        self._reservations: dict[str, int] = {}
        self._lock = threading.Lock()

    @property
    def limit_usd(self) -> float:
        return _micros_to_usd(self._limit_micros)

    @property
    def spent_usd(self) -> float:
        with self._lock:
            return _micros_to_usd(self._spent_micros)

    @property
    def reserved_usd(self) -> float:
        with self._lock:
            return _micros_to_usd(sum(self._reservations.values()))

    @property
    def available_usd(self) -> float:
        with self._lock:
            avail = self._limit_micros - self._spent_micros - sum(self._reservations.values())
            return _micros_to_usd(max(0, avail))

    def try_reserve(self, reservation_key: str, worst_case_usd: float) -> int | None:
        """Reserve ``worst_case_usd`` upfront or return ``None`` if cap would be exceeded."""
        needed_micros = _usd_to_micros_ceil(worst_case_usd)
        with self._lock:
            if reservation_key in self._reservations:
                msg = f"Duplicate active reservation for {reservation_key!r}"
                raise ValueError(msg)
            committed = self._spent_micros + sum(self._reservations.values())
            if committed + needed_micros > self._limit_micros:
                return None
            self._reservations[reservation_key] = needed_micros
            return needed_micros

    def reserve(self, reservation_key: str, worst_case_usd: float) -> int:
        """Reserve ``worst_case_usd`` upfront or raise :class:`BudgetExhaustedError`."""
        reserved = self.try_reserve(reservation_key, worst_case_usd)
        if reserved is None:
            msg = (
                f"HardBudget exhausted: cannot reserve ${worst_case_usd:.6f} "
                f"within ${self.limit_usd:.6f} ceiling."
            )
            raise BudgetExhaustedError(msg)
        return reserved

    def settle(self, reservation_key: str, actual_usd: float) -> int:
        """Settle actual cost against an active reservation, enforcing zero overspend."""
        actual_micros = _usd_to_micros_ceil(actual_usd)
        with self._lock:
            reserved_micros = self._reservations.pop(reservation_key, None)
            if reserved_micros is None:
                msg = f"Unknown reservation key {reservation_key!r}"
                raise KeyError(msg)
            if actual_micros > reserved_micros:
                self._reservations[reservation_key] = reserved_micros
                msg = (
                    f"Actual cost ({actual_micros} micro-USD) exceeded worst-case "
                    f"reservation ({reserved_micros} micro-USD)."
                )
                raise BudgetExhaustedError(msg)
            self._spent_micros += actual_micros
            return actual_micros

    def release(self, reservation_key: str) -> None:
        """Release an unused reservation after an unbilled provider failure."""
        with self._lock:
            self._reservations.pop(reservation_key, None)


_WAL_SCHEMA = """
CREATE TABLE IF NOT EXISTS eval_runs (
    run_id TEXT PRIMARY KEY,
    budget_limit_micros INTEGER NOT NULL,
    status TEXT NOT NULL,
    active_model TEXT NOT NULL,
    fallback_switches INTEGER NOT NULL DEFAULT 0,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS cached_answers (
    run_id TEXT NOT NULL,
    item_id TEXT NOT NULL,
    idempotency_key TEXT NOT NULL UNIQUE,
    answer TEXT NOT NULL,
    model_used TEXT NOT NULL,
    reserved_micros INTEGER NOT NULL,
    billed_cost_micros INTEGER NOT NULL,
    completed_at TEXT NOT NULL,
    PRIMARY KEY (run_id, item_id)
);
"""

type ProviderFn = Callable[[EvalItem, ModelSpec, str], ProviderResponse]


class DurableEvalStore:
    """SQLite WAL state store persisting ``cached_answers`` and ``billed_cost``."""

    def __init__(self, db_path: Path | str) -> None:
        target = str(db_path) if isinstance(db_path, Path) else db_path
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(target, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL;")
        self._conn.execute("PRAGMA synchronous=FULL;")
        self._conn.execute("PRAGMA busy_timeout=5000;")
        self._conn.executescript(_WAL_SCHEMA)
        self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def init_or_load_run(
        self,
        run_id: str,
        budget_limit_micros: int,
        default_model: str,
    ) -> tuple[str, int, int]:
        """Initialize or resume ``run_id``, returning ``(active_model, switches, spent_micros)``."""
        now_iso = datetime.now(tz=UTC).isoformat()
        with self._lock:
            row = self._conn.execute(
                "SELECT budget_limit_micros, active_model, fallback_switches "
                "FROM eval_runs WHERE run_id = ?",
                (run_id,),
            ).fetchone()
            if row is None:
                self._conn.execute(
                    """
                    INSERT INTO eval_runs (
                        run_id, budget_limit_micros, status, active_model,
                        fallback_switches, updated_at
                    ) VALUES (?, ?, 'running', ?, 0, ?)
                    """,
                    (run_id, budget_limit_micros, default_model, now_iso),
                )
                self._conn.commit()
                active_model = default_model
                switches = 0
            else:
                stored_limit = int(row["budget_limit_micros"])
                if stored_limit != budget_limit_micros:
                    msg = (
                        f"Budget mismatch on resume for {run_id!r}: "
                        f"{stored_limit} != {budget_limit_micros}"
                    )
                    raise ValueError(msg)
                active_model = str(row["active_model"])
                switches = int(row["fallback_switches"])

            spent_row = self._conn.execute(
                "SELECT COALESCE(SUM(billed_cost_micros), 0) AS total_spent "
                "FROM cached_answers WHERE run_id = ?",
                (run_id,),
            ).fetchone()
            spent_micros = 0 if spent_row is None else int(spent_row["total_spent"])
            return active_model, switches, spent_micros

    def get_cached_item(self, run_id: str, item_id: str) -> EvalItemResult | None:
        with self._lock:
            row = self._conn.execute(
                """
                SELECT item_id, idempotency_key, answer, model_used, billed_cost_micros
                FROM cached_answers
                WHERE run_id = ? AND item_id = ?
                """,
                (run_id, item_id),
            ).fetchone()
            if row is None:
                return None
            return EvalItemResult(
                item_id=str(row["item_id"]),
                idempotency_key=str(row["idempotency_key"]),
                answer=str(row["answer"]),
                model_used=str(row["model_used"]),
                billed_cost_usd=_micros_to_usd(int(row["billed_cost_micros"])),
                from_cache=True,
            )

    def record_settled_item(
        self,
        *,
        run_id: str,
        item_id: str,
        idempotency_key: str,
        answer: str,
        model_used: str,
        reserved_micros: int,
        billed_cost_micros: int,
    ) -> EvalItemResult:
        now_iso = datetime.now(tz=UTC).isoformat()
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO cached_answers (
                    run_id, item_id, idempotency_key, answer,
                    model_used, reserved_micros, billed_cost_micros, completed_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run_id,
                    item_id,
                    idempotency_key,
                    answer,
                    model_used,
                    reserved_micros,
                    billed_cost_micros,
                    now_iso,
                ),
            )
            self._conn.commit()
        return EvalItemResult(
            item_id=item_id,
            idempotency_key=idempotency_key,
            answer=answer,
            model_used=model_used,
            billed_cost_usd=_micros_to_usd(billed_cost_micros),
            from_cache=False,
        )

    def update_run_state(
        self,
        run_id: str,
        *,
        status: str,
        active_model: str,
        fallback_switches: int,
    ) -> None:
        now_iso = datetime.now(tz=UTC).isoformat()
        with self._lock:
            self._conn.execute(
                """
                UPDATE eval_runs
                SET status = ?, active_model = ?, fallback_switches = ?, updated_at = ?
                WHERE run_id = ?
                """,
                (status, active_model, fallback_switches, now_iso, run_id),
            )
            self._conn.commit()


def compute_item_idempotency_key(run_id: str, item: EvalItem) -> str:
    """Compute deterministic SHA-256 idempotency key for ``(run_id, item)``."""
    return sha256_json(
        {
            "run_id": run_id,
            "item_id": item.item_id,
            "prompt": item.prompt,
            "max_output_tokens": item.max_output_tokens,
        }
    )


class DurableEvalRunner:
    """Deterministic crash-resilient runner enforcing ``HardBudget`` and model fallback."""

    def __init__(
        self,
        *,
        store: DurableEvalStore,
        provider: ProviderFn,
        primary_model: ModelSpec,
        fallback_model: ModelSpec | None = None,
        max_consecutive_failures: int = 2,
    ) -> None:
        if max_consecutive_failures < 1:
            msg = "max_consecutive_failures must be >= 1."
            raise ValueError(msg)
        self._store = store
        self._provider = provider
        self._primary_model = primary_model
        self._fallback_model = fallback_model
        self._max_consecutive_failures = max_consecutive_failures

    def _resolve_model(self, model_name: str) -> ModelSpec:
        if self._fallback_model is not None and model_name == self._fallback_model.model_name:
            return self._fallback_model
        return self._primary_model

    def _execute_item_with_fallback(
        self,
        *,
        run_id: str,
        item: EvalItem,
        idem_key: str,
        budget: HardBudget,
        active_spec: ModelSpec,
        switches: int,
    ) -> tuple[EvalItemResult | None, ModelSpec, int, int]:
        """Attempt one uncached item across primary/fallback models; return ``None`` if over cap."""
        consecutive_failures = 0
        calls_made = 0
        current_spec = active_spec

        while True:
            worst_usd = current_spec.worst_case_cost_usd(item.prompt, item.max_output_tokens)
            reserved_micros = budget.try_reserve(idem_key, worst_usd)
            if reserved_micros is None:
                return None, current_spec, switches, calls_made

            try:
                calls_made += 1
                resp = self._provider(item, current_spec, idem_key)
            except ProviderCallError:
                budget.release(idem_key)
                consecutive_failures += 1
                can_switch = (
                    self._fallback_model is not None
                    and current_spec.model_name != self._fallback_model.model_name
                    and consecutive_failures >= self._max_consecutive_failures
                )
                if can_switch and self._fallback_model is not None:
                    current_spec = self._fallback_model
                    switches += 1
                    consecutive_failures = 0
                    self._store.update_run_state(
                        run_id,
                        status="running",
                        active_model=current_spec.model_name,
                        fallback_switches=switches,
                    )
                    continue
                if consecutive_failures >= self._max_consecutive_failures:
                    raise
                continue

            billed_micros = budget.settle(idem_key, resp.actual_cost_usd)
            persisted = self._store.record_settled_item(
                run_id=run_id,
                item_id=item.item_id,
                idempotency_key=idem_key,
                answer=resp.answer,
                model_used=resp.model_used,
                reserved_micros=reserved_micros,
                billed_cost_micros=billed_micros,
            )
            return persisted, current_spec, switches, calls_made

    def run(
        self,
        run_id: str,
        items: Sequence[EvalItem],
        *,
        budget_limit_usd: float,
        crash_at_step: int | None = None,
    ) -> EvalRunSummary:
        """Execute or resume ``run_id`` over ``items`` under a strict ``budget_limit_usd``."""
        limit_micros = _usd_to_micros_floor(budget_limit_usd)
        saved_model, switches, initial_spent = self._store.init_or_load_run(
            run_id,
            limit_micros,
            self._primary_model.model_name,
        )
        budget = HardBudget(budget_limit_usd, initial_spent_micros=initial_spent)
        active_spec = self._resolve_model(saved_model)

        results: list[EvalItemResult] = []
        cache_hits = 0
        provider_calls = 0
        skipped_budget = 0

        for step_idx, item in enumerate(items):
            cached = self._store.get_cached_item(run_id, item.item_id)
            if cached is not None:
                results.append(cached)
                cache_hits += 1
                continue

            if crash_at_step is not None and step_idx == crash_at_step:
                msg = f"Simulated worker crash at step {step_idx} for run {run_id!r}."
                raise SimulatedWorkerCrash(msg)

            idem_key = compute_item_idempotency_key(run_id, item)
            outcome, active_spec, switches, calls = self._execute_item_with_fallback(
                run_id=run_id,
                item=item,
                idem_key=idem_key,
                budget=budget,
                active_spec=active_spec,
                switches=switches,
            )
            provider_calls += calls
            if outcome is None:
                skipped_budget = len(items) - step_idx
                break
            results.append(outcome)

        final_status: RunStatus = "budget_stopped" if skipped_budget > 0 else "completed"
        self._store.update_run_state(
            run_id,
            status=final_status,
            active_model=active_spec.model_name,
            fallback_switches=switches,
        )
        return EvalRunSummary(
            run_id=run_id,
            status=final_status,
            results=tuple(results),
            completed_count=len(results),
            skipped_budget_count=skipped_budget,
            cache_hits=cache_hits,
            provider_calls=provider_calls,
            fallback_switches=switches,
            active_model=active_spec.model_name,
            budget_limit_usd=budget.limit_usd,
            total_billed_usd=budget.spent_usd,
        )


__all__ = [
    "BudgetExhaustedError",
    "DurableEvalRunner",
    "DurableEvalStore",
    "EvalItem",
    "EvalItemResult",
    "EvalRunSummary",
    "HardBudget",
    "ModelSpec",
    "ProviderCallError",
    "ProviderFn",
    "ProviderResponse",
    "RunStatus",
    "SimulatedWorkerCrash",
    "compute_item_idempotency_key",
]
