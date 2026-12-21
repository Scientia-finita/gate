# Security Policy

## Supported Versions

| Version | Supported |
| :--- | :--- |
| `1.2.x` (`main`) | Yes |
| `< 1.2.0` | No |

## Security Architecture

- **Tenant Isolation:** `finitum_platform/rls.py` emits restrictive `PostgreSQL 17 FORCE ROW LEVEL SECURITY` policies keyed on validated UUID v4 transaction-local GUCs (`app.tenant_id`) and mirrors strict view + `sqlite3.set_authorizer` confinement for embedded SQLite stores.
- **Webhook & JWT Cryptography:** `finitum_platform/github_app/security.py` verifies `X-Hub-Signature-256` HMAC-SHA256 digests in constant time (`hmac.compare_digest`) before parsing GitHub webhook payloads.
- **Container Hardening:** `Dockerfile` and `deploy/cloudrun/Dockerfile` run as unprivileged non-root `UID 1000` with locked dependencies (`uv sync --frozen`).
- **Workflow & Dependency Auditing:** GitHub Actions workflows run with `permissions: contents: read`, `persist-credentials: false`, `actions/dependency-review-action`, and `zizmor` static analysis.

## Reporting a Vulnerability

Please report security issues privately rather than opening a public GitHub issue:

1. Use **GitHub Private Vulnerability Reporting** (`Security -> Report a vulnerability`) on `Scientia-finita/gate`, or
2. Email **`sicimzuhal@gmail.com`** with reproduction details, affected endpoints or modules, and impact scope.

Reports receive an acknowledgment within 72 hours.
