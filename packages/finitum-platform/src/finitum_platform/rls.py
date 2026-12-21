# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0

"""Multi-tenant PostgreSQL 17 ``FORCE ROW LEVEL SECURITY`` DDL, runtime SQLite RLS
enforcement, and IPv6-safe token-bucket rate limiting.
"""

from __future__ import annotations

import contextlib
import contextvars
import ipaddress
import json
import re
import sqlite3
import threading
import time
import uuid
from collections import OrderedDict
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from finitum_core import sha256_json
from finitum_gate import Verdict, decide_promotion

_SQL_IDENTIFIER_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,62}$")
_ACTIVE_TENANT: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "finitum_active_tenant",
    default=None,
)

_TRUSTED_RLS_SOURCES = frozenset(
    {
        "experiments",
        "trg_experiments_insert",
        "trg_experiments_update",
        "trg_experiments_delete",
    }
)
_FORBIDDEN_SQLITE_ACTIONS = frozenset(
    {
        sqlite3.SQLITE_DROP_TABLE,
        sqlite3.SQLITE_DROP_VIEW,
        sqlite3.SQLITE_DROP_TRIGGER,
        sqlite3.SQLITE_ALTER_TABLE,
        sqlite3.SQLITE_ATTACH,
        sqlite3.SQLITE_DETACH,
    }
)


class TenantIsolationError(PermissionError):
    """Raised when a tenant identifier is missing, malformed, or violates RLS policy."""


def _validate_sql_identifier(identifier: str, label: str) -> str:
    if not _SQL_IDENTIFIER_RE.match(identifier):
        msg = f"Invalid SQL {label} identifier: {identifier!r}"
        raise ValueError(msg)
    return identifier


def normalize_tenant_id(raw_tenant_id: str | uuid.UUID | None) -> str:
    """Validate and canonicalize a tenant identifier to lowercase RFC 4122 UUID text."""
    if raw_tenant_id is None:
        msg = "Missing tenant_id context; refusing fail-closed operation."
        raise TenantIsolationError(msg)
    if isinstance(raw_tenant_id, uuid.UUID):
        return str(raw_tenant_id)
    cleaned = raw_tenant_id.strip()
    if not cleaned:
        msg = "Empty tenant_id context; refusing fail-closed operation."
        raise TenantIsolationError(msg)
    try:
        parsed = uuid.UUID(cleaned)
    except ValueError as exc:
        msg = f"Malformed tenant UUID {raw_tenant_id!r}."
        raise TenantIsolationError(msg) from exc
    return str(parsed)


@dataclass(frozen=True, slots=True)
class TenantContext:
    """Immutable authenticated tenant context bound to a single transaction."""

    tenant_id: str
    actor_id: str = "system"

    @classmethod
    def from_raw(
        cls,
        raw_tenant_id: str | uuid.UUID | None,
        *,
        actor_id: str = "system",
    ) -> TenantContext:
        return cls(tenant_id=normalize_tenant_id(raw_tenant_id), actor_id=actor_id)


def enable_rls_sql(
    table_name: str,
    *,
    tenant_column: str = "tenant_id",
    schema: str = "public",
    policy_name: str | None = None,
) -> tuple[str, ...]:
    """Generate PostgreSQL 17 ``FORCE ROW LEVEL SECURITY`` fail-closed DDL statements."""
    tbl = _validate_sql_identifier(table_name, "table")
    col = _validate_sql_identifier(tenant_column, "column")
    sch = _validate_sql_identifier(schema, "schema")
    pol = _validate_sql_identifier(policy_name or f"{tbl}_tenant_isolation", "policy")
    qualified = f"{sch}.{tbl}"
    predicate = f"{col} = NULLIF(current_setting('app.tenant_id', true), '')::uuid"
    return (
        f"ALTER TABLE {qualified} ENABLE ROW LEVEL SECURITY;",
        f"ALTER TABLE {qualified} FORCE ROW LEVEL SECURITY;",
        f"DROP POLICY IF EXISTS {pol} ON {qualified};",
        (
            f"CREATE POLICY {pol} ON {qualified} AS RESTRICTIVE FOR ALL "
            f"USING ({predicate}) WITH CHECK ({predicate});"
        ),
    )


def set_tenant_guc_sql() -> str:
    """Return parameterized transaction-local PostgreSQL GUC statement."""
    return "SELECT set_config('app.tenant_id', :tenant_id, true);"


def bind_tenant_guc_params(
    tenant_id: str | uuid.UUID | None,
) -> tuple[str, dict[str, str]]:
    """Pair :func:`set_tenant_guc_sql` with a validated UUID parameter dictionary."""
    normalized = normalize_tenant_id(tenant_id)
    return set_tenant_guc_sql(), {"tenant_id": normalized}


@dataclass(frozen=True, slots=True)
class ExperimentRecord:
    """Tenant-scoped scientific gate evaluation record with SHA-256 provenance."""

    experiment_id: str
    tenant_id: str
    name: str
    verdict: Verdict
    lost: int
    gained: int
    total: int
    tango_ci: tuple[float, float]
    payload_sha256: str
    created_at: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "experiment_id": self.experiment_id,
            "tenant_id": self.tenant_id,
            "name": self.name,
            "verdict": self.verdict,
            "lost": self.lost,
            "gained": self.gained,
            "total": self.total,
            "tango_ci": [self.tango_ci[0], self.tango_ci[1]],
            "payload_sha256": self.payload_sha256,
            "created_at": self.created_at,
        }


_SQLITE_RLS_SCHEMA = """
CREATE TABLE IF NOT EXISTS _experiments_backing (
    experiment_id TEXT PRIMARY KEY,
    tenant_id TEXT NOT NULL,
    name TEXT NOT NULL,
    verdict TEXT NOT NULL,
    lost INTEGER NOT NULL,
    gained INTEGER NOT NULL,
    total INTEGER NOT NULL,
    tango_ci_json TEXT NOT NULL,
    payload_sha256 TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE VIEW IF NOT EXISTS experiments AS
SELECT
    experiment_id,
    tenant_id,
    name,
    verdict,
    lost,
    gained,
    total,
    tango_ci_json,
    payload_sha256,
    created_at
FROM _experiments_backing
WHERE _finitum_current_tenant() IS NOT NULL
  AND tenant_id = _finitum_current_tenant();

CREATE TRIGGER IF NOT EXISTS trg_experiments_insert
INSTEAD OF INSERT ON experiments
BEGIN
    SELECT RAISE(ABORT, 'RLS WITH CHECK violation: missing or mismatched tenant_id')
    WHERE _finitum_current_tenant() IS NULL
       OR NEW.tenant_id != _finitum_current_tenant();

    INSERT INTO _experiments_backing (
        experiment_id,
        tenant_id,
        name,
        verdict,
        lost,
        gained,
        total,
        tango_ci_json,
        payload_sha256,
        created_at
    ) VALUES (
        NEW.experiment_id,
        NEW.tenant_id,
        NEW.name,
        NEW.verdict,
        NEW.lost,
        NEW.gained,
        NEW.total,
        NEW.tango_ci_json,
        NEW.payload_sha256,
        NEW.created_at
    );
END;

CREATE TRIGGER IF NOT EXISTS trg_experiments_update
INSTEAD OF UPDATE ON experiments
BEGIN
    SELECT RAISE(ABORT, 'RLS WITH CHECK violation: cross-tenant mutation blocked')
    WHERE _finitum_current_tenant() IS NULL
       OR OLD.tenant_id != _finitum_current_tenant()
       OR NEW.tenant_id != _finitum_current_tenant();

    UPDATE _experiments_backing
    SET tenant_id = NEW.tenant_id,
        name = NEW.name,
        verdict = NEW.verdict,
        lost = NEW.lost,
        gained = NEW.gained,
        total = NEW.total,
        tango_ci_json = NEW.tango_ci_json,
        payload_sha256 = NEW.payload_sha256,
        created_at = NEW.created_at
    WHERE experiment_id = OLD.experiment_id
      AND tenant_id = _finitum_current_tenant();
END;

CREATE TRIGGER IF NOT EXISTS trg_experiments_delete
INSTEAD OF DELETE ON experiments
BEGIN
    SELECT RAISE(ABORT, 'RLS USING violation: cross-tenant delete blocked')
    WHERE _finitum_current_tenant() IS NULL
       OR OLD.tenant_id != _finitum_current_tenant();

    DELETE FROM _experiments_backing
    WHERE experiment_id = OLD.experiment_id
      AND tenant_id = _finitum_current_tenant();
END;
"""


def _sqlite_rls_authorizer(
    action: int,
    arg1: str | None,
    _arg2: str | None,
    _dbname: str | None,
    source: str | None,
) -> int:
    if action in _FORBIDDEN_SQLITE_ACTIONS:
        return sqlite3.SQLITE_DENY
    if arg1 == "_experiments_backing" and source not in _TRUSTED_RLS_SOURCES:
        return sqlite3.SQLITE_DENY
    return sqlite3.SQLITE_OK


def _row_to_experiment(row: sqlite3.Row) -> ExperimentRecord:
    ci_raw = json.loads(str(row["tango_ci_json"]))
    verdict_str = str(row["verdict"])
    verdict_val: Verdict = (
        "ship" if verdict_str == "ship" else ("hold" if verdict_str == "hold" else "cannot_tell")
    )
    return ExperimentRecord(
        experiment_id=str(row["experiment_id"]),
        tenant_id=str(row["tenant_id"]),
        name=str(row["name"]),
        verdict=verdict_val,
        lost=int(row["lost"]),
        gained=int(row["gained"]),
        total=int(row["total"]),
        tango_ci=(float(ci_raw[0]), float(ci_raw[1])),
        payload_sha256=str(row["payload_sha256"]),
        created_at=str(row["created_at"]),
    )


def _get_active_tenant() -> str | None:
    return _ACTIVE_TENANT.get()


class TenantIsolatedStore:
    """SQLite-backed tenant-scoped experiment store with engine-enforced RLS triggers."""

    def __init__(self, db_path: str | Path = ":memory:") -> None:
        target = str(db_path) if isinstance(db_path, Path) else db_path
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(target, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.create_function(
            "_finitum_current_tenant",
            0,
            _get_active_tenant,
        )
        self._conn.executescript(_SQLITE_RLS_SCHEMA)
        self._conn.commit()
        self._conn.set_authorizer(_sqlite_rls_authorizer)

    def close(self) -> None:
        with self._lock:
            self._conn.set_authorizer(None)
            self._conn.close()

    @contextlib.contextmanager
    def _scoped_guc(self, raw_tenant_id: str | uuid.UUID | None) -> Iterator[str | None]:
        bound = None if raw_tenant_id is None else normalize_tenant_id(raw_tenant_id)
        token = _ACTIVE_TENANT.set(bound)
        try:
            yield bound
        finally:
            _ACTIVE_TENANT.reset(token)

    def create_experiment(
        self,
        tenant_id: str | uuid.UUID,
        *,
        name: str,
        lost: int,
        gained: int,
        total: int,
        max_allowed_loss: float = 0.02,
        invariant_failures: int = 0,
        experiment_id: str | None = None,
    ) -> ExperimentRecord:
        """Evaluate promotion gate and persist a tenant-scoped experiment record."""
        clean_name = name.strip()
        if not clean_name:
            msg = "Experiment name must be non-empty."
            raise ValueError(msg)
        decision = decide_promotion(
            lost=lost,
            gained=gained,
            total=total,
            max_allowed_loss=max_allowed_loss,
            invariant_failures=invariant_failures,
        )
        exp_id = experiment_id or str(uuid.uuid4())
        now_iso = datetime.now(tz=UTC).isoformat()
        with self._lock, self._scoped_guc(tenant_id) as norm_tid:
            assert norm_tid is not None
            payload = {
                "experiment_id": exp_id,
                "tenant_id": norm_tid,
                "name": clean_name,
                "verdict": decision.verdict,
                "lost": lost,
                "gained": gained,
                "total": total,
                "tango_ci": [decision.tango_ci[0], decision.tango_ci[1]],
            }
            digest = sha256_json(payload)
            ci_json = json.dumps([decision.tango_ci[0], decision.tango_ci[1]])
            try:
                self._conn.execute(
                    """
                    INSERT INTO experiments (
                        experiment_id, tenant_id, name, verdict,
                        lost, gained, total, tango_ci_json, payload_sha256, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        exp_id,
                        norm_tid,
                        clean_name,
                        decision.verdict,
                        lost,
                        gained,
                        total,
                        ci_json,
                        digest,
                        now_iso,
                    ),
                )
                self._conn.commit()
            except sqlite3.DatabaseError as exc:
                self._conn.rollback()
                raise TenantIsolationError(str(exc)) from exc

        return ExperimentRecord(
            experiment_id=exp_id,
            tenant_id=norm_tid,
            name=clean_name,
            verdict=decision.verdict,
            lost=lost,
            gained=gained,
            total=total,
            tango_ci=decision.tango_ci,
            payload_sha256=digest,
            created_at=now_iso,
        )

    def list_experiments(self, tenant_id: str | uuid.UUID) -> list[ExperimentRecord]:
        """Return all experiments visible to ``tenant_id``."""
        with self._lock, self._scoped_guc(tenant_id):
            cursor = self._conn.execute(
                "SELECT * FROM experiments ORDER BY created_at ASC, experiment_id ASC"
            )
            return [_row_to_experiment(row) for row in cursor.fetchall()]

    def get_experiment(
        self,
        tenant_id: str | uuid.UUID,
        experiment_id: str,
    ) -> ExperimentRecord | None:
        """Fetch one experiment if and only if it belongs to ``tenant_id``."""
        with self._lock, self._scoped_guc(tenant_id):
            cursor = self._conn.execute(
                "SELECT * FROM experiments WHERE experiment_id = ?",
                (experiment_id,),
            )
            row = cursor.fetchone()
            return None if row is None else _row_to_experiment(row)

    def delete_experiment(
        self,
        tenant_id: str | uuid.UUID,
        experiment_id: str,
    ) -> bool:
        """Delete an experiment owned by ``tenant_id``, returning ``True`` when removed."""
        with self._lock, self._scoped_guc(tenant_id):
            before = self._conn.total_changes
            self._conn.execute(
                "DELETE FROM experiments WHERE experiment_id = ?",
                (experiment_id,),
            )
            self._conn.commit()
            return (self._conn.total_changes - before) > 0

    def execute_core_sql(
        self,
        tenant_id: str | uuid.UUID | None,
        sql: str,
        params: Sequence[Any] | Mapping[str, Any] = (),
    ) -> list[dict[str, Any]]:
        """Execute parameterized Core SQL inside a transaction-local GUC session."""
        with self._lock, self._scoped_guc(tenant_id):
            try:
                cursor = self._conn.execute(sql, params)
                rows = [dict(row) for row in cursor.fetchall()]
                self._conn.commit()
                return rows
            except sqlite3.DatabaseError as exc:
                self._conn.rollback()
                raise TenantIsolationError(str(exc)) from exc


def canonical_client_bucket_key(
    ip_address: str,
    *,
    tenant_id: str | None = None,
    ipv6_prefix_bits: int = 64,
    ipv4_prefix_bits: int = 32,
) -> str:
    """Mask IPv6 addresses to ``/64`` subnets and unwrap IPv4-mapped IPv6 addresses."""
    cleaned_ip = ip_address.strip() or "127.0.0.1"
    try:
        parsed = ipaddress.ip_address(cleaned_ip)
    except ValueError:
        net_key = f"raw:{cleaned_ip}"
    else:
        if isinstance(parsed, ipaddress.IPv6Address) and parsed.ipv4_mapped is not None:
            parsed = parsed.ipv4_mapped
        if isinstance(parsed, ipaddress.IPv4Address):
            net4 = ipaddress.IPv4Network((parsed, ipv4_prefix_bits), strict=False)
            net_key = f"v4:{net4.network_address}/{ipv4_prefix_bits}"
        else:
            net6 = ipaddress.IPv6Network((parsed, ipv6_prefix_bits), strict=False)
            net_key = f"v6:{net6.network_address}/{ipv6_prefix_bits}"
    tenant_prefix = (tenant_id or "anon").strip().lower()
    return f"{tenant_prefix}|{net_key}"


@dataclass(frozen=True, slots=True)
class RateLimitDecision:
    """Outcome of a token-bucket admission check."""

    allowed: bool
    bucket_key: str
    remaining_tokens: float
    retry_after_seconds: float


class TokenBucketLimiter:
    """Bounded-memory, IPv6 ``/64`` subnet-aware token-bucket rate limiter."""

    def __init__(
        self,
        capacity: float,
        refill_per_second: float,
        *,
        ipv6_prefix_bits: int = 64,
        max_buckets: int = 4096,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if capacity <= 0.0 or refill_per_second <= 0.0:
            msg = "capacity and refill_per_second must be strictly positive."
            raise ValueError(msg)
        if not 1 <= ipv6_prefix_bits <= 128:
            msg = "ipv6_prefix_bits must lie in [1, 128]."
            raise ValueError(msg)
        if max_buckets < 1:
            msg = "max_buckets must be >= 1."
            raise ValueError(msg)
        self._capacity = float(capacity)
        self._refill_rate = float(refill_per_second)
        self._ipv6_prefix_bits = ipv6_prefix_bits
        self._max_buckets = max_buckets
        self._clock = clock
        self._lock = threading.Lock()
        self._buckets: OrderedDict[str, tuple[float, float]] = OrderedDict()

    def allow(
        self,
        ip_address: str,
        *,
        tenant_id: str | None = None,
        cost: float = 1.0,
    ) -> RateLimitDecision:
        """Consume ``cost`` tokens from the client's normalized bucket if available."""
        if cost <= 0.0:
            msg = "cost must be strictly positive."
            raise ValueError(msg)
        key = canonical_client_bucket_key(
            ip_address,
            tenant_id=tenant_id,
            ipv6_prefix_bits=self._ipv6_prefix_bits,
        )
        now = self._clock()
        with self._lock:
            prev = self._buckets.get(key)
            if prev is None:
                tokens = self._capacity
            else:
                prev_tokens, prev_ts = prev
                elapsed = max(0.0, now - prev_ts)
                tokens = min(self._capacity, prev_tokens + elapsed * self._refill_rate)

            if tokens >= cost:
                remaining = tokens - cost
                self._buckets[key] = (remaining, now)
                self._buckets.move_to_end(key)
                if len(self._buckets) > self._max_buckets:
                    self._buckets.popitem(last=False)
                return RateLimitDecision(
                    allowed=True,
                    bucket_key=key,
                    remaining_tokens=remaining,
                    retry_after_seconds=0.0,
                )

            self._buckets[key] = (tokens, now)
            self._buckets.move_to_end(key)
            if len(self._buckets) > self._max_buckets:
                self._buckets.popitem(last=False)
            deficit = cost - tokens
            retry_after = deficit / self._refill_rate
            return RateLimitDecision(
                allowed=False,
                bucket_key=key,
                remaining_tokens=tokens,
                retry_after_seconds=retry_after,
            )


__all__ = [
    "ExperimentRecord",
    "RateLimitDecision",
    "TenantContext",
    "TenantIsolatedStore",
    "TenantIsolationError",
    "TokenBucketLimiter",
    "bind_tenant_guc_params",
    "canonical_client_bucket_key",
    "enable_rls_sql",
    "normalize_tenant_id",
    "set_tenant_guc_sql",
]
