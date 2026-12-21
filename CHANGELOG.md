# Changelog

All notable changes to `Scientia-finita/gate` are documented in this file.

## [1.2.0] - 2026-12-21

### Added
- Added `NOTICE`, `ARCHITECTURE.md`, `CONTRIBUTING.md`, `SECURITY.md`, `CHANGELOG.md`, `.github/pull_request_template.md`, and `scripts/check_spdx.py`.
- Enforced two-line `Apache-2.0` SPDX headers across all workspace packages, scripts, and tests, and added `zizmor` workflow auditing in `.github/workflows/ci.yml`.
- Documented integration with `vericore`, `invaria`, and `physdeck` (`v1.2.0`).

### Changed
- Unified license from `MIT` to `Apache-2.0` across `LICENSE`, HF Space frontmatter, all five `pyproject.toml` manifests, `CITATION.cff`, and `.zenodo.json`.
- Split `finitum_discover/symbolic.py` into `ast_core.py` (AST types, algebraic normalization, SHA-256 structural hashing, MDL bit cost, and vectorized evaluation) and `symbolic.py` (evolutionary law search and 4x OOD Robin slab benchmark).
- Split `tests/test_platform.py` into `tests/conftest.py`, `tests/test_platform.py`, and `tests/test_platform_api_github.py` so every source and test module stays under 680 lines.

## [1.0.1] - 2026-12-10

### Added
- Initial multi-package release (`finitum-core`, `finitum-gate`, `finitum-discover`, `finitum-platform`) with Tango non-inferiority intervals, exact trinomial McNemar power, `CertifiedPredictor` Second-Law guards, PostgreSQL 17 `FORCE RLS`, durable integer-microdollar budget runner, stateless MCP v2, and `@scientia-finita-gate[bot]` GitHub App.
