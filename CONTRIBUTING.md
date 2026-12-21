# Contributing to `Scientia-finita/gate`

Contributions improving statistical power routines, physical invariant checks, symbolic discovery, or multi-tenant service hardening are welcome.

## Local Development Setup

Requires Python `>= 3.13` and [`uv`](https://docs.astral.sh/uv/):

```sh
git clone https://github.com/Scientia-finita/gate.git
cd gate
uv sync --frozen
```

## Quality Gates Before Submitting a Pull Request

Run all checks from the repository root:

```sh
uv run ruff check
uv run ruff format --check
uv run mypy packages scripts tests
uv run vulture
uv run lint-imports
uv run pytest
uv run python scripts/check_spdx.py
```

## Mandatory Standards

1. **Zero-framework lower layers:** Never import third-party packages inside `finitum_core` or `finitum_gate`. Verify architectural layering with `uv run lint-imports`.
2. **Modularity (< 700 lines) & complexity (`<= 10`):** Keep every `.py` source and test file under 700 lines and respect `ruff`'s McCabe complexity ceiling (`max-complexity = 10`).
3. **SPDX and LF hygiene:** Every `.py` file must start with the two-line `Apache-2.0` copyright and SPDX header and use LF (`\n`) line endings.
4. **RFC 9457 & tenant safety:** All HTTP error responses in `finitum_platform` must emit `application/problem+json`, and any tenant-scoped query must pass adversarial cross-tenant isolation tests.
