## Summary

- **Package / layer(s) touched:**
- **Epistemic, statistical, or tenant-security invariant verified:**

## Verification Checklist

- [ ] `uv run ruff check` and `uv run ruff format --check` pass
- [ ] `uv run mypy packages scripts tests`, `uv run vulture`, and `uv run lint-imports` pass
- [ ] `uv run pytest` passes with zero cross-tenant leaks and zero untrusted surrogate escapes
- [ ] `uv run python scripts/check_spdx.py` passes (two-line `Apache-2.0` SPDX headers and LF line endings)
- [ ] All modules stay under 700 lines and documentation contains zero em-dashes
