# Architecture Decisions (`Scientia-finita/gate`)

## 1. Zero-Framework Core and Gate Packages (`import-linter` Enforced)

`finitum_core` and `finitum_gate` forbid imports from `numpy`, `fastapi`, `pydantic`, `sqlalchemy`, `temporalio`, and `httpx`. Any Python `>=3.13` process can run exact rational dimensional analysis, Tango non-inferiority intervals, trinomial power calculations, and `CertifiedPredictor` Second-Law guards with zero third-party dependencies.

## 2. Integer-Microdollar Upfront Budget Reservation

`DurableEvalRunner` tracks spend in exact integer microdollars (`1 USD = 1_000_000` microdollars) and persists provider responses in SQLite WAL *before* returning from an activity call, eliminating both IEEE-754 cent accumulation drift and duplicate upstream API charges on worker crash recovery.

## 3. Dual Deployment Target (Hugging Face Docker Space & Google Cloud Run)

Root `Dockerfile` runs as non-root `UID 1000` on port `7860` for 24/7 zero-cost hosting on Hugging Face Spaces (`ZuhalSicim/scientia-finita-gate`), while `deploy/cloudrun/service.yaml` supports scale-to-zero Cloud Run deployment in `europe-west3`.
