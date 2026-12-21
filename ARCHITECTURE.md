# Architecture (`Scientia-finita/gate`)

## Overview

`Scientia-finita/gate` is a four-package Python 3.13 `uv` workspace implementing a strictly layered epistemic verification gate, symbolic dimensionless-law discovery engine, and multi-tenant FastAPI + stateless MCP v2 + GitHub App platform.

## Four-Layer Dependency Contract (`import-linter`)

```text
Layer 1: finitum-core       (Pure Python stdlib: exact Q^7 Buckingham-Pi RREF, IEEE-754 ULP, SHA-256)
            ▲
Layer 2: finitum-gate       (Pure Python stdlib: Tango score CIs, exact trinomial power, CertifiedPredictor)
            ▲
Layer 3: finitum-discover   (NumPy: AST canonicalization `ast_core.py`, MDL search `symbolic.py`, scheduler)
            ▲
Layer 4: finitum-platform   (FastAPI: PostgreSQL 17 FORCE RLS, integer-microdollar WAL runner, MCP v2, GitHub App)
```

`[[tool.importlinter.contracts]]` in `pyproject.toml` guarantees at CI time that:
1. Lower layers never import higher layers (`finitum_platform -> finitum_discover -> finitum_gate -> finitum_core`).
2. `finitum_core` and `finitum_gate` remain 100% framework-free (`fastapi`, `pydantic`, `sqlalchemy`, `temporalio`, `numpy`, and `httpx` are strictly forbidden).

## Key Subsystems

- **`CertifiedPredictor` (`finitum_gate/invariants.py`):** Evaluates domain bounding boxes alongside First-Law energy balance, Second-Law monotonicity, discrete maximum principle, and causal light-cone support. Any violation or surrogate runtime exception switches transparently to the exact reference solver (`untrusted_outputs_returned == 0`).
- **Symbolic AST Normalization (`finitum_discover/ast_core.py` & `symbolic.py`):** Folds constants, sorts commutative `+` and `*` operands canonically, hashes normalized S-expressions with SHA-256 to skip duplicate evaluations, and optimizes a minimum-description-length objective (`rel_rmse + bit_penalty * ast_bit_cost`).
- **Multi-Tenant Isolation (`finitum_platform/rls.py`):** Generates restrictive `PostgreSQL 17 FORCE ROW LEVEL SECURITY` DDL bound to transaction-local `set_config('app.tenant_id', :tenant_id, true)` GUCs and mirrors identical row isolation in SQLite via `set_authorizer` + view confinement.
- **Crash-Resilient Budget Ledger (`finitum_platform/durable.py`):** Reserves worst-case token cost in integer microdollars (`1 USD = 1_000_000`) prior to execution and commits idempotent step records to SQLite WAL so worker restarts never double-bill or exceed `HardBudget`.
- **Cross-Suite Integration (`v1.2.0`):** Exports verified discovery and runtime guard artifacts ([`results/discovery_run.json`](results/discovery_run.json)) to `Scientia-finita.github.io`, while feeding statistical, RLS, and conservation primitives into `zuhalsicim/invaria` and `zuhalsicim/vericore` (`v1.2.0`).
