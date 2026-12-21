---
title: scientia-finita-gate
colorFrom: gray
colorTo: blue
sdk: docker
app_port: 7860
pinned: false
license: apache-2.0
short_description: Epistemic truth gate, CertifiedPredictor, RLS & MCP v2
---

# gate: Finite-Sample Statistical Power, Certified Surrogates & RLS Service

[![ci](https://github.com/Scientia-finita/gate/actions/workflows/ci.yml/badge.svg)](https://github.com/Scientia-finita/gate/actions/workflows/ci.yml)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24733979.svg)](https://doi.org/10.5281/zenodo.24733979)

`Scientia-finita/gate` is the epistemic verification gate and multi-tenant FastAPI / Model Context Protocol (`MCP v2`) service of **Scientia Finita**. It combines exact rational ($\mathbb{Q}^7$) Buckingham-$\Pi$ dimensional discovery, unconditional trinomial McNemar statistical power sizing (`N = 668` for `80.0%` power vs `26.9%` at `N = 200`), paired Tango non-inferiority intervals (`ship` / `hold` / `cannot_tell`), and `CertifiedPredictor` Second-Law fallback guards (`0` untrusted surrogate escapes) inside a PostgreSQL 17 `FORCE ROW LEVEL SECURITY` and crash-resilient SQLite WAL architecture.

- **Interactive 60 FPS WebGPU Scaling & Power Labs:** [Experiment 3 (Scaling Gate)](https://scientia-finita.github.io/#exp-3) · [Experiment 4 (Trinomial Power)](https://scientia-finita.github.io/#exp-4)
- **Live API & Stateless MCP v2 Space:** `https://zuhalsicim-scientia-finita-gate.hf.space`
- **Browser Pyodide Verification Studio (`invaria v1.2.0`):** [https://zuhalsicimkaradavut.com/invaria/](https://zuhalsicimkaradavut.com/invaria/)
- **Companion Lean 4.36.0 Proofs:** [Scientia-finita/proofs](https://github.com/Scientia-finita/proofs) · **Author:** [Zuhal Karadavut](https://zuhalsicimkaradavut.com) · **License:** `Apache-2.0`

---

## Where Teams Use This & Connection to `vericore`, `invaria`, and `physdeck` (`v1.2.0`)

Scientific ML, database/security architecture, and platform-reliability teams use `Scientia-finita/gate` to block underpowered paired benchmarks from shipping silent regressions, wrap neural physics surrogates with deterministic exact-solver fallbacks, and enforce database-level multi-tenant isolation. Within the unified `v1.2.0` verification triangle:

- **[`invaria` (`v1.2.0`)](https://github.com/zuhalsicim/invaria)** ([live Pyodide studio](https://zuhalsicimkaradavut.com/invaria/)) directly adopts `finitum-gate` and `finitum-platform` mechanisms across its statistical and safety checks: `stats.paired_release_gate` (exact sign test + Tango score CIs), `stats.sample_size_power` (exact trinomial sample sizing), `physics.thermal_conservation` (`HOLD` exact-solver fallback), `safety.pii_masking_roundtrip` (Mod-97 IBAN and placeholder survival), and `safety.rag_sql_integrity` (header-preserving Markdown table chunking).
- **[`vericore` (`v1.2.0`)](https://github.com/zuhalsicim/vericore)** ([live WASM studio](https://zuhalsicimkaradavut.com/vericore/)) formalizes the underlying finite-sample decision monotonicity, exact rational arithmetic, Kleene three-valued SQL / conjunctive RLS predicates (`vericore-sql`), and Lean comment-stripped `sorry` / `axiom` scanning (`vericore certify`, matching `github_app/epistemic_checks.py`).
- **[`physdeck` (`v1.2.0`)](https://github.com/zuhalsicim/physdeck)** ([live 60 FPS browser lab](https://zuhalsicimkaradavut.com/physdeck/)) and **[`scientia-finita.github.io`](https://scientia-finita.github.io/)** visualize the `CertifiedPredictor` out-of-box fallback curve, calibrated heterogeneous GPU scheduling queues ([Deck 6](https://zuhalsicimkaradavut.com/physdeck/#deck=float32-fleet&seed=42)), and exact trinomial McNemar power trajectories interactively.

---

## Four Strict Architectural Layers (`import-linter` Enforced)

1. **Exact Rational ($\mathbb{Q}$) Dimensional Algebra (`finitum-core`, zero external deps):**
   Derives dimensionless Buckingham-$\Pi$ groups (`Fo`, `Bi`, `Ste`) via exact `fractions.Fraction` Gauss-Jordan RREF (`0` SVD rounding drift), computes exact dyadic IEEE-754 stagnation bounds, and seals JSON artifacts with canonical SHA-256 digests.
2. **Trinomial Power, Tango Intervals & Certified Fallback (`finitum-gate`, zero external deps):**
   - Evaluates exact unconditional trinomial McNemar power without normal approximations, proving that `N = 200` on 1,034 paired Spider queries (`85` discordant, `33` net loss) yields **`26.9%` power** whereas **`N = 668`** reaches **`80.0%` power**, and returning `"cannot_tell"` on underpowered smoke tests (`total = 5, lost = 0, gained = 0`).
   - Wraps fast surrogates in `CertifiedPredictor`: out-of-box inputs or First-Law / Second-Law / causal-cone violations automatically invoke the exact reference solver (**`0` untrusted surrogate escapes**).
3. **Evolutionary Dimensionless-Law Search & Heterogeneous Scheduling (`finitum-discover`):**
   - Canonicalizes expression ASTs via commutative normalization and SHA-256 structural hashing (`79` redundant evaluations skipped), discovering `0.934033 * (1 / Bi + 0.46) * log(0.5 + theta_0)` with **`1.46%` OOD RMSE across 4x wall-thickness scaling** vs **`70.13%`** for raw dimensional search ([`results/discovery_run.json`](results/discovery_run.json)).
4. **Multi-Tenant `FORCE RLS`, Crash-Resilient Budgets, Stateless `MCP v2` & GitHub App (`finitum-platform`):**
   - `PostgreSQL 17 FORCE ROW LEVEL SECURITY` restrictive GUC policies (`current_setting('app.tenant_id', true)::uuid`) paired with a SQLite `set_authorizer` mirror (`0` cross-tenant leaks across read, insert, update, delete, and backing-table bypass probes).
   - Crash-resilient `DurableEvalRunner` with integer-microdollar `HardBudget` reservations (`0` duplicate upstream bills and `0` overspend across mid-run worker crash recovery).
   - Stateless **MCP v2** (`POST /mcp`), header-repeating scientific Markdown table chunking, ISO-13616 Mod-97 IBAN PII roundtrip auditing, RFC 9457 `application/problem+json` error envelopes, IPv6 `/64` token-bucket rate limiting, and **`@scientia-finita-gate[bot]`** (`POST /webhooks/github`) publishing inline PR Check Run annotations.

---

## How It Compares to Existing Evaluation & Gate Tools

| Capability | Asymptotic A/B Scripts | Unchecked Surrogate Wrappers | Session-Bound MCP / App Stores | `Scientia-finita/gate` |
| :--- | :--- | :--- | :--- | :--- |
| **Paired Statistical Decision** | Binary $p < 0.05$ Gaussian $z$-test | Mean validation MSE/RMSE | Tool execution only | **Three-way `ship` / `hold` / `cannot_tell` via exact trinomial power + Tango CIs** |
| **Runtime Surrogate Safety** | Silent OOD extrapolation | Manual input range asserts | Unchecked model JSON | **`CertifiedPredictor` checking domain box + conservation/Second-Law with exact fallback** |
| **Symbolic Law Search** | Raw dimensional GP (`70.13%` OOD) | Fixed polynomial fits | Not applicable | **Exact $\mathbb{Q}^7$ Buckingham-$\Pi$ AST search + SHA-256 MDL deduplication (`1.46%` OOD)** |
| **Multi-Tenant & Crash Hygiene** | App-layer `WHERE` clauses & float spend | Stateless script | In-memory sessions | **PostgreSQL 17 `FORCE RLS` + SQLite `set_authorizer` + integer-microdollar WAL ledger** |

---

## Quickstart: Reproduce Locally

Requires Python `>= 3.13` and [`uv`](https://docs.astral.sh/uv/):

```sh
uv sync --frozen
uv run ruff check
uv run ruff format --check
uv run mypy packages scripts tests
uv run vulture
uv run lint-imports
uv run pytest
uv run python scripts/check_spdx.py
```

Run the containerized FastAPI and stateless MCP v2 server locally:

```sh
docker build -t scientia-finita-gate .
docker run --rm -p 7860:7860 scientia-finita-gate
```

---

## Scope and Limits

- **Paired discrete binary/discordant outcomes:** `finitum-gate`'s trinomial McNemar power and Tango score confidence intervals model paired `(lost, gained, tied)` item outcomes; continuous multi-rubric cluster-correlated judge variance corrections (`DEFF` and Rogan-Gladen sensitivity bounds) are provided in `zuhalsicim/invaria` (`stats.judge_cluster_audit`).
- **SQLite `set_authorizer` vs PostgreSQL 17 `FORCE RLS`:** In local and unit-test deployments without a live PostgreSQL cluster, `TenantIsolatedStore` enforces row-level isolation via scoped SQLite views and C-level `sqlite3.Connection.set_authorizer` callbacks blocking direct `_experiments_backing` table access; production multi-worker deployments should bind the emitted `enable_rls_sql` DDL on PostgreSQL 17 with a non-superuser role.
- **In-process token-bucket rate limiter:** `TokenBucketLimiter` bounds `/64` IPv6 and `/32` IPv4 request bursts per worker process; horizontally scaled multi-replica Cloud Run services should pair it with an upstream edge/load-balancer quota policy.

---

## License

Licensed under the [Apache License, Version 2.0](LICENSE). See [NOTICE](NOTICE) and [CITATION.cff](CITATION.cff) for attribution and citation metadata.
