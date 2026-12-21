# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0

"""Trace-calibrated heterogeneous GPU fleet simulator and analytical queueing baselines.

Real multi-GPU discovery workloads violate naive peak-TFLOPS roofline scaling due to host
launch latency, PCIe transfers, and memory-subsystem contention. Following ``fleetsim``,
each hardware tier's nominal speedup ``S_nominal`` is shrunk by an empirical trace
calibration exponent ``gamma in [0, 1]``:

    S_calibrated(tier, gamma) = (S_nominal) ** gamma

where ``gamma = 1.0`` recovers peak-datasheet optimism and ``gamma = 0.0`` collapses all
devices to identical host-bound throughput. Before trusting heterogeneous policy comparisons,
the discrete-event engine is validated against exact Erlang-C (``M/M/c``), Pollaczek-Khinchine
(``M/G/1``), and Little's Law (``L = lambda * W``) identities.
"""

from __future__ import annotations

import heapq
import math
import random
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

import numpy as np

_FINISH_EVENT: int = 0
_ARRIVAL_EVENT: int = 1


def erlang_c(servers: int, offered_load: float) -> float:
    """Probability an arriving job waits in an ``M/M/c`` queue via stable Erlang-B recursion."""
    if servers < 1:
        msg = f"servers must be >= 1, got {servers}"
        raise ValueError(msg)
    if not math.isfinite(offered_load) or offered_load < 0.0:
        msg = f"offered_load must be finite and >= 0, got {offered_load}"
        raise ValueError(msg)
    if offered_load == 0.0:
        return 0.0
    if offered_load >= servers:
        return 1.0
    erlang_b = 1.0
    for k in range(1, servers + 1):
        erlang_b = (offered_load * erlang_b) / (k + offered_load * erlang_b)
    return (servers * erlang_b) / (servers - offered_load * (1.0 - erlang_b))


def mmc_mean_wait(arrival_rate: float, service_rate: float, servers: int) -> float:
    """Exact mean queue waiting time ``W_q`` in a stationary ``M/M/c`` system."""
    if servers < 1:
        msg = f"servers must be >= 1, got {servers}"
        raise ValueError(msg)
    if not math.isfinite(arrival_rate) or arrival_rate < 0.0:
        msg = f"arrival_rate must be finite and >= 0, got {arrival_rate}"
        raise ValueError(msg)
    if not math.isfinite(service_rate) or service_rate <= 0.0:
        msg = f"service_rate must be finite and > 0, got {service_rate}"
        raise ValueError(msg)
    if arrival_rate == 0.0:
        return 0.0
    capacity_rate = servers * service_rate
    if arrival_rate >= capacity_rate:
        msg = f"Unstable M/M/c queue: arrival_rate={arrival_rate} >= c*mu={capacity_rate}"
        raise ValueError(msg)
    return erlang_c(servers, arrival_rate / service_rate) / (capacity_rate - arrival_rate)


def pollaczek_khinchine_mean_wait(
    arrival_rate: float,
    mean_service: float,
    second_moment_service: float,
) -> float:
    """Exact ``M/G/1`` mean queue waiting time ``W_q = lambda * E[S^2] / (2 * (1 - rho))``."""
    if not math.isfinite(arrival_rate) or arrival_rate < 0.0:
        msg = f"arrival_rate must be finite and >= 0, got {arrival_rate}"
        raise ValueError(msg)
    if not math.isfinite(mean_service) or mean_service <= 0.0:
        msg = f"mean_service must be finite and > 0, got {mean_service}"
        raise ValueError(msg)
    min_second_moment = mean_service * mean_service
    if (
        not math.isfinite(second_moment_service)
        or second_moment_service < min_second_moment - 1e-12
    ):
        msg = (
            f"second_moment_service={second_moment_service} violates Jensen's inequality "
            f"E[S^2] >= E[S]^2 = {min_second_moment}"
        )
        raise ValueError(msg)
    if arrival_rate == 0.0:
        return 0.0
    rho = arrival_rate * mean_service
    if rho >= 1.0:
        msg = f"Unstable M/G/1 queue: utilization rho={rho} >= 1"
        raise ValueError(msg)
    return (arrival_rate * second_moment_service) / (2.0 * (1.0 - rho))


@dataclass(frozen=True, slots=True)
class GpuTier:
    """Hardware accelerator tier with nominal roofline speedup, VRAM cap, and hourly price."""

    name: str
    vram_gb: float
    nominal_speedup: float
    hourly_cost_usd: float
    count: int = 1

    def __post_init__(self) -> None:
        if self.vram_gb <= 0.0 or self.nominal_speedup <= 0.0 or self.hourly_cost_usd < 0.0:
            msg = f"Invalid GPU tier parameters on {self.name!r}"
            raise ValueError(msg)
        if self.count < 1:
            msg = f"GPU tier count must be >= 1, got {self.count}"
            raise ValueError(msg)

    def calibrated_speed(self, gamma: float) -> float:
        """Empirical throughput factor shrunk by trace contention exponent ``gamma in [0, 1]``."""
        if not math.isfinite(gamma) or not 0.0 <= gamma <= 1.0:
            msg = f"Calibration exponent gamma must lie in [0, 1], got {gamma}"
            raise ValueError(msg)
        return float(self.nominal_speedup**gamma)


RTX_3050_4GB = GpuTier(
    name="RTX_3050_4GB",
    vram_gb=4.0,
    nominal_speedup=1.0,
    hourly_cost_usd=0.12,
    count=2,
)
L4_24GB = GpuTier(
    name="L4_24GB",
    vram_gb=24.0,
    nominal_speedup=4.5,
    hourly_cost_usd=0.65,
    count=2,
)
A100_80GB = GpuTier(
    name="A100_80GB",
    vram_gb=80.0,
    nominal_speedup=18.0,
    hourly_cost_usd=2.80,
    count=1,
)

DEFAULT_GPU_FLEET: tuple[GpuTier, ...] = (RTX_3050_4GB, L4_24GB, A100_80GB)


@dataclass(frozen=True, slots=True)
class ComputeTask:
    """Single simulation, symbolic evaluation, or training task submitted to the GPU cluster."""

    task_id: int
    arrival_s: float
    base_work_s: float
    required_vram_gb: float
    compute_affinity: float = 1.0

    def __post_init__(self) -> None:
        if self.arrival_s < 0.0 or self.base_work_s <= 0.0 or self.required_vram_gb <= 0.0:
            msg = f"Invalid ComputeTask parameters for task_id={self.task_id}"
            raise ValueError(msg)
        if not 0.0 <= self.compute_affinity <= 1.0:
            msg = f"compute_affinity must lie in [0, 1], got {self.compute_affinity}"
            raise ValueError(msg)


@dataclass(frozen=True, slots=True)
class FleetBudget:
    """Hard VRAM ceiling and total USD expenditure cap for a discovery campaign."""

    max_vram_gb: float = 80.0
    max_cost_usd: float | None = None


def task_runtime_and_cost(
    task: ComputeTask,
    tier: GpuTier,
    gamma: float,
) -> tuple[float, float]:
    """Compute calibrated runtime (seconds) and USD cost of ``task`` on ``tier``."""
    eff_gamma = gamma * task.compute_affinity
    speed = tier.calibrated_speed(eff_gamma)
    runtime_s = task.base_work_s / speed
    cost_usd = (runtime_s / 3600.0) * tier.hourly_cost_usd
    return runtime_s, cost_usd


class SchedulerPolicy(Protocol):
    """Placement policy mapping queued tasks onto available GPU tiers."""

    @property
    def name(self) -> str: ...

    def select_placements(
        self,
        queue: list[ComputeTask],
        tiers: Sequence[GpuTier],
        free_counts: list[int],
        gamma: float,
        remaining_budget_usd: float | None,
    ) -> list[tuple[ComputeTask, int]]: ...


def _eligible_tiers(
    task: ComputeTask,
    tiers: Sequence[GpuTier],
    free_counts: Sequence[int],
    gamma: float,
    remaining_budget_usd: float | None,
) -> list[int]:
    eligible: list[int] = []
    for idx, tier in enumerate(tiers):
        if free_counts[idx] <= 0 or tier.vram_gb < task.required_vram_gb:
            continue
        _, cost_usd = task_runtime_and_cost(task, tier, gamma)
        if remaining_budget_usd is None or cost_usd <= remaining_budget_usd + 1e-12:
            eligible.append(idx)
    return eligible


class BlindFifoScheduler:
    """Type-blind strict FIFO scheduler; stops at the first head-of-line blocked task."""

    def __init__(self, seed: int = 0) -> None:
        self._rng = random.Random(seed)

    @property
    def name(self) -> str:
        return "blind_fifo"

    def select_placements(
        self,
        queue: list[ComputeTask],
        tiers: Sequence[GpuTier],
        free_counts: list[int],
        gamma: float,
        remaining_budget_usd: float | None,
    ) -> list[tuple[ComputeTask, int]]:
        placements: list[tuple[ComputeTask, int]] = []
        avail = list(free_counts)
        rem_usd = remaining_budget_usd
        for task in queue:
            candidates = _eligible_tiers(task, tiers, avail, gamma, rem_usd)
            if not candidates:
                break
            weights = [avail[idx] for idx in candidates]
            chosen = self._rng.choices(candidates, weights=weights, k=1)[0]
            avail[chosen] -= 1
            if rem_usd is not None:
                _, cost_usd = task_runtime_and_cost(task, tiers[chosen], gamma)
                rem_usd -= cost_usd
            placements.append((task, chosen))
        return placements


class CalibratedGreedyScheduler:
    """Backfill scheduler scoring tiers by trace-calibrated runtime and USD efficiency."""

    def __init__(self, cost_weight_s_per_usd: float = 120.0) -> None:
        self._cost_weight = cost_weight_s_per_usd

    @property
    def name(self) -> str:
        return "calibrated_greedy"

    def _tier_score(self, task: ComputeTask, tier: GpuTier, gamma: float) -> float:
        runtime_s, cost_usd = task_runtime_and_cost(task, tier, gamma)
        vram_slack_penalty = 0.02 * max(0.0, tier.vram_gb - task.required_vram_gb)
        return runtime_s + self._cost_weight * cost_usd + vram_slack_penalty

    def select_placements(
        self,
        queue: list[ComputeTask],
        tiers: Sequence[GpuTier],
        free_counts: list[int],
        gamma: float,
        remaining_budget_usd: float | None,
    ) -> list[tuple[ComputeTask, int]]:
        placements: list[tuple[ComputeTask, int]] = []
        avail = list(free_counts)
        rem_usd = remaining_budget_usd
        ordered_queue = sorted(queue, key=lambda t: (-t.required_vram_gb, t.arrival_s, t.task_id))
        for task in ordered_queue:
            candidates = _eligible_tiers(task, tiers, avail, gamma, rem_usd)
            if not candidates:
                continue
            chosen = min(candidates, key=lambda idx: self._tier_score(task, tiers[idx], gamma))
            avail[chosen] -= 1
            if rem_usd is not None:
                _, cost_usd = task_runtime_and_cost(task, tiers[chosen], gamma)
                rem_usd -= cost_usd
            placements.append((task, chosen))
        return placements


@dataclass(frozen=True, slots=True)
class SimulationSummary:
    """Aggregate latency, throughput, Little's Law occupancy, and cost telemetry."""

    scheduler_name: str
    gamma: float
    completed_tasks: int
    unscheduled_tasks: int
    makespan_s: float
    mean_wait_s: float
    mean_sojourn_s: float
    p95_sojourn_s: float
    total_cost_usd: float
    time_avg_in_system: float
    tier_task_counts: dict[str, int]


def _can_ever_run(
    task: ComputeTask,
    tiers: Sequence[GpuTier],
    gamma: float,
    budget: FleetBudget,
    remaining_usd: float | None,
) -> bool:
    if task.required_vram_gb > budget.max_vram_gb:
        return False
    for tier in tiers:
        if tier.vram_gb >= task.required_vram_gb:
            _, cost_usd = task_runtime_and_cost(task, tier, gamma)
            if remaining_usd is None or cost_usd <= remaining_usd + 1e-12:
                return True
    return False


def _prune_infeasible_queue(
    queue: list[ComputeTask],
    tiers: Sequence[GpuTier],
    gamma: float,
    budget: FleetBudget,
    remaining_usd: float | None,
) -> tuple[list[ComputeTask], int]:
    kept: list[ComputeTask] = []
    dropped = 0
    for task in queue:
        if _can_ever_run(task, tiers, gamma, budget, remaining_usd):
            kept.append(task)
        else:
            dropped += 1
    return kept, dropped


def _empty_summary(
    scheduler_name: str, gamma: float, tiers: Sequence[GpuTier]
) -> SimulationSummary:
    return SimulationSummary(
        scheduler_name=scheduler_name,
        gamma=gamma,
        completed_tasks=0,
        unscheduled_tasks=0,
        makespan_s=0.0,
        mean_wait_s=0.0,
        mean_sojourn_s=0.0,
        p95_sojourn_s=0.0,
        total_cost_usd=0.0,
        time_avg_in_system=0.0,
        tier_task_counts={t.name: 0 for t in tiers},
    )


def _finalize_summary(
    scheduler_name: str,
    gamma: float,
    waits: list[float],
    sojourns: list[float],
    unscheduled: int,
    makespan_s: float,
    spent_usd: float,
    area_in_system: float,
    tier_counts: dict[str, int],
) -> SimulationSummary:
    span = max(makespan_s, 1e-12)
    mean_wait = float(np.mean(np.asarray(waits, dtype=np.float64))) if waits else 0.0
    if sojourns:
        soj_arr = np.asarray(sojourns, dtype=np.float64)
        mean_soj = float(np.mean(soj_arr))
        p95_soj = float(np.percentile(soj_arr, 95))
    else:
        mean_soj = 0.0
        p95_soj = 0.0
    return SimulationSummary(
        scheduler_name=scheduler_name,
        gamma=gamma,
        completed_tasks=len(sojourns),
        unscheduled_tasks=unscheduled,
        makespan_s=makespan_s,
        mean_wait_s=mean_wait,
        mean_sojourn_s=mean_soj,
        p95_sojourn_s=p95_soj,
        total_cost_usd=spent_usd,
        time_avg_in_system=area_in_system / span,
        tier_task_counts=tier_counts,
    )


def _validate_fleet_inputs(tiers: Sequence[GpuTier], gamma: float) -> None:
    if not tiers:
        msg = "tiers must be non-empty"
        raise ValueError(msg)
    if not math.isfinite(gamma) or not 0.0 <= gamma <= 1.0:
        msg = f"gamma must lie in [0, 1], got {gamma}"
        raise ValueError(msg)


def _dispatch_chosen(
    chosen: list[tuple[ComputeTask, int]],
    now: float,
    tiers: Sequence[GpuTier],
    gamma: float,
    free: list[int],
    rem_usd: float | None,
    waits: list[float],
    tier_counts: dict[str, int],
    events: list[tuple[float, int, int, ComputeTask, int]],
    seq: int,
) -> tuple[float, float | None, int]:
    batch_usd = 0.0
    for task, chosen_idx in chosen:
        free[chosen_idx] -= 1
        run_s, cost_usd = task_runtime_and_cost(task, tiers[chosen_idx], gamma)
        batch_usd += cost_usd
        if rem_usd is not None:
            rem_usd = max(0.0, rem_usd - cost_usd)
        waits.append(now - task.arrival_s)
        tier_counts[tiers[chosen_idx].name] += 1
        seq += 1
        heapq.heappush(events, (now + run_s, _FINISH_EVENT, seq, task, chosen_idx))
    return batch_usd, rem_usd, seq


def simulate_fleet(
    tiers: Sequence[GpuTier],
    tasks: Sequence[ComputeTask],
    scheduler: SchedulerPolicy,
    *,
    gamma: float = 0.60,
    budget: FleetBudget | None = None,
) -> SimulationSummary:
    """Execute a discrete-event GPU cluster simulation under hard VRAM and USD caps."""
    _validate_fleet_inputs(tiers, gamma)
    if not tasks:
        return _empty_summary(scheduler.name, gamma, tiers)

    eff_budget = (
        budget if budget is not None else FleetBudget(max_vram_gb=max(t.vram_gb for t in tiers))
    )
    rem_usd = eff_budget.max_cost_usd
    free = [t.count for t in tiers]
    tier_counts = {t.name: 0 for t in tiers}

    events: list[tuple[float, int, int, ComputeTask, int]] = []
    seq = 0
    for task in sorted(tasks, key=lambda j: (j.arrival_s, j.task_id)):
        seq += 1
        heapq.heappush(events, (task.arrival_s, _ARRIVAL_EVENT, seq, task, -1))

    queue: list[ComputeTask] = []
    waits: list[float] = []
    sojourns: list[float] = []
    spent_usd = 0.0
    unscheduled = 0
    in_system = 0
    area_in_system = 0.0
    start_clock = min(t.arrival_s for t in tasks)
    now = start_clock

    while events:
        ev_time, ev_kind, _, ev_task, tier_idx = heapq.heappop(events)
        if ev_time > now:
            area_in_system += in_system * (ev_time - now)
            now = ev_time
        if ev_kind == _ARRIVAL_EVENT:
            queue.append(ev_task)
            in_system += 1
        else:
            free[tier_idx] += 1
            in_system -= 1
            sojourns.append(now - ev_task.arrival_s)

        if events and events[0][0] == now:
            continue

        queue, dropped = _prune_infeasible_queue(queue, tiers, gamma, eff_budget, rem_usd)
        unscheduled += dropped
        in_system -= dropped
        if not queue or not any(free):
            continue

        chosen = scheduler.select_placements(queue, tiers, free, gamma, rem_usd)
        placed_ids = {task.task_id for task, _ in chosen}
        queue = [t for t in queue if t.task_id not in placed_ids]
        batch_usd, rem_usd, seq = _dispatch_chosen(
            chosen,
            now,
            tiers,
            gamma,
            free,
            rem_usd,
            waits,
            tier_counts,
            events,
            seq,
        )
        spent_usd += batch_usd

    return _finalize_summary(
        scheduler.name,
        gamma,
        waits,
        sojourns,
        unscheduled + len(queue),
        now - start_clock,
        spent_usd,
        area_in_system,
        tier_counts,
    )
