# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0

"""1-click GitHub App Manifest registration flow for ``@finitum-gate[bot]``.

Implements GitHub's official App Manifest flow:
1. ``GET /github/setup`` renders a minimalist registration form posting the exact
   least-privilege App Manifest JSON to ``https://github.com/settings/apps/new``.
2. ``GET /github/setup/callback?code=...`` exchanges the temporary manifest code via
   ``POST /app-manifests/{code}/conversions`` and writes ``.env.github-app``.
"""

from __future__ import annotations

import base64
import html
import json
from pathlib import Path
from typing import Any

import httpx
from fastapi import APIRouter, Query
from fastapi.responses import HTMLResponse, Response

from finitum_platform.github_app.config import GitHubAppSettings
from finitum_platform.github_app.router import problem_response


def build_app_manifest(
    *,
    app_name: str = "finitum-gate",
    public_base_url: str = "http://127.0.0.1:8787",
    webhook_url: str | None = None,
) -> dict[str, Any]:
    """Construct the least-privilege GitHub App Manifest dictionary."""
    base = public_base_url.rstrip("/")
    target_webhook = webhook_url or f"{base}/webhooks/github"
    return {
        "name": app_name,
        "url": "https://github.com/Scientia-finita",
        "hook_attributes": {
            "url": target_webhook,
            "active": True,
        },
        "redirect_url": f"{base}/github/setup/callback",
        "public": True,
        "default_permissions": {
            "checks": "write",
            "contents": "read",
            "metadata": "read",
            "pull_requests": "read",
            "statuses": "write",
        },
        "default_events": [
            "check_run",
            "check_suite",
            "pull_request",
        ],
    }


def _render_setup_html(manifest_json: str, app_name: str) -> str:
    escaped_manifest = html.escape(manifest_json, quote=True)
    escaped_name = html.escape(app_name)
    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>Register @{escaped_name}[bot] · FINITUM</title>
  <style>
    body {{
      max-width: 640px; margin: 4rem auto; padding: 0 1.5rem;
      font-family: Georgia, "Source Serif 4", serif; color: #111; line-height: 1.6;
    }}
    code, pre, button {{ font-family: "IBM Plex Mono", Consolas, monospace; }}
    button {{
      background: #111; color: #fff; border: none; padding: 0.75rem 1.25rem;
      font-size: 0.95rem; cursor: pointer; border-radius: 4px;
    }}
    pre {{ background: #f5f5f5; padding: 1rem; overflow-x: auto; font-size: 0.82rem; }}
  </style>
</head>
<body>
  <h1>Scientia Finita · 1-Click GitHub App Registration</h1>
  <p>
    Click below to register <code>@{escaped_name}[bot]</code> under the
    <strong>Scientia-finita</strong> organization (or your personal account) with
    least-privilege Check Run permissions (<code>checks:write</code>,
    <code>contents:read</code>, <code>pull_requests:read</code>). Setting
    <code>public: true</code> lets you install the bot on both
    <code>Scientia-finita/*</code> and <code>zuhalsicim/*</code> repositories.
  </p>
  <form
    action="https://github.com/organizations/Scientia-finita/settings/apps/new"
    method="post"
    style="margin-bottom: 0.85rem;"
  >
    <input type="hidden" name="manifest" value="{escaped_manifest}">
    <button type="submit">
      Register @{escaped_name}[bot] under Scientia-finita Org →
    </button>
  </form>
  <form action="https://github.com/settings/apps/new" method="post">
    <input type="hidden" name="manifest" value="{escaped_manifest}">
    <button type="submit" style="background: #444;">
      Register under personal @zuhalsicim account →
    </button>
  </form>
  <h3>Manifest Preview</h3>
  <pre>{html.escape(manifest_json)}</pre>
</body>
</html>"""


def _write_env_file(env_path: Path, converted: dict[str, Any]) -> None:
    pem_raw = str(converted["pem"])
    pem_b64 = base64.b64encode(pem_raw.encode("utf-8")).decode("ascii")
    lines = [
        f"FINITUM_GH_APP_ID={converted['id']}",
        f"FINITUM_GH_APP_SLUG={converted.get('slug', 'finitum-gate')}",
        f"FINITUM_GH_WEBHOOK_SECRET={converted['webhook_secret']}",
        f"FINITUM_GH_PRIVATE_KEY={pem_b64}",
        "",
    ]
    env_path.write_text("\n".join(lines), encoding="utf-8")


def create_manifest_setup_router(
    settings: GitHubAppSettings,
    *,
    env_output_path: Path | None = None,
    http_transport: httpx.AsyncBaseTransport | None = None,
) -> APIRouter:
    """Create the local-only onboarding router for 1-click GitHub App creation."""
    router = APIRouter(prefix="/github/setup", tags=["github-app-setup"])
    target_env = env_output_path or Path(".env.github-app")

    @router.get("", response_class=HTMLResponse)
    async def setup_page() -> HTMLResponse:
        manifest = build_app_manifest(
            app_name=settings.app_slug,
            public_base_url=settings.public_base_url,
        )
        manifest_str = json.dumps(manifest, indent=2)
        return HTMLResponse(content=_render_setup_html(manifest_str, settings.app_slug))

    @router.get("/callback")
    async def setup_callback(code: str = Query(min_length=1)) -> Response:
        url = f"{settings.github_api_base}/app-manifests/{code}/conversions"
        async with httpx.AsyncClient(transport=http_transport, timeout=20.0) as client:
            resp = await client.post(
                url,
                headers={
                    "Accept": "application/vnd.github+json",
                    "X-GitHub-Api-Version": "2022-11-28",
                },
            )
        if resp.status_code >= 400:
            return problem_response(
                status=502,
                title="GitHub App Manifest Conversion Failed",
                detail=f"GitHub returned HTTP {resp.status_code} during manifest conversion.",
            )
        converted: dict[str, Any] = resp.json()
        _write_env_file(target_env, converted)
        slug = html.escape(str(converted.get("slug", settings.app_slug)))
        install_url = f"https://github.com/apps/{slug}/installations/new"
        body = (
            "<!doctype html><html><body style='max-width:640px;margin:4rem auto;"
            "font-family:Georgia,serif;line-height:1.6'>"
            f"<h2>@{slug}[bot] Created &amp; Credentials Saved</h2>"
            f"<p>Saved App ID <code>{converted['id']}</code>, webhook secret, and Base64 "
            f"RSA key to <code>{html.escape(str(target_env))}</code>.</p>"
            f"<p><a href='{html.escape(install_url, quote=True)}'>"
            f"Install @{slug}[bot] on your repositories →</a></p>"
            "</body></html>"
        )
        return HTMLResponse(content=body)

    return router
