# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0

"""FastAPI router for ``@finitum-gate[bot]`` webhooks and RFC 9457 error responses."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

import httpx
from fastapi import APIRouter, Request, Response
from fastapi.responses import JSONResponse

from finitum_platform.github_app.client import GitHubChecksClient
from finitum_platform.github_app.config import GitHubAppSettings
from finitum_platform.github_app.epistemic_checks import evaluate_changed_files
from finitum_platform.github_app.security import (
    InstallationTokenProvider,
    WebhookAuthError,
    verify_webhook_signature,
)

_PR_ACTIVE_ACTIONS = frozenset({"opened", "synchronize", "reopened"})
_SUITE_ACTIVE_ACTIONS = frozenset({"requested", "rerequested"})


def problem_response(
    *,
    status: int,
    title: str,
    detail: str,
    problem_type: str = "about:blank",
    instance: str | None = None,
) -> JSONResponse:
    """Return an RFC 9457 ``application/problem+json`` response."""
    body: dict[str, Any] = {
        "type": problem_type,
        "title": title,
        "status": status,
        "detail": detail,
    }
    if instance is not None:
        body["instance"] = instance
    return JSONResponse(
        status_code=status,
        media_type="application/problem+json",
        content=body,
    )


@dataclass(frozen=True, slots=True)
class WebhookTarget:
    """Normalized PR / Check Suite target extracted from a GitHub webhook event."""

    installation_id: int
    repo_full_name: str
    head_sha: str
    pull_number: int | None


def _extract_pr_target(payload: dict[str, Any]) -> WebhookTarget | None:
    action = str(payload.get("action", ""))
    if action not in _PR_ACTIVE_ACTIONS:
        return None
    pr_obj = payload.get("pull_request")
    inst = payload.get("installation")
    repo = payload.get("repository")
    if not isinstance(pr_obj, dict) or not isinstance(inst, dict) or not isinstance(repo, dict):
        return None
    head = pr_obj.get("head")
    if not isinstance(head, dict) or "sha" not in head:
        return None
    return WebhookTarget(
        installation_id=int(inst["id"]),
        repo_full_name=str(repo["full_name"]),
        head_sha=str(head["sha"]),
        pull_number=int(pr_obj["number"]),
    )


def _extract_suite_target(payload: dict[str, Any], key: str) -> WebhookTarget | None:
    action = str(payload.get("action", ""))
    if action not in _SUITE_ACTIVE_ACTIONS:
        return None
    suite = payload.get(key)
    inst = payload.get("installation")
    repo = payload.get("repository")
    if not isinstance(suite, dict) or not isinstance(inst, dict) or not isinstance(repo, dict):
        return None
    head_sha = str(suite.get("head_sha", ""))
    if not head_sha:
        return None
    prs = suite.get("pull_requests")
    pr_num: int | None = None
    if isinstance(prs, list) and prs and isinstance(prs[0], dict) and "number" in prs[0]:
        pr_num = int(prs[0]["number"])
    return WebhookTarget(
        installation_id=int(inst["id"]),
        repo_full_name=str(repo["full_name"]),
        head_sha=head_sha,
        pull_number=pr_num,
    )


def extract_webhook_target(event_name: str, payload: dict[str, Any]) -> WebhookTarget | None:
    """Extract a Check Run evaluation target from ``pull_request`` or ``check_*`` events."""
    if event_name == "pull_request":
        return _extract_pr_target(payload)
    if event_name == "check_suite":
        return _extract_suite_target(payload, "check_suite")
    if event_name == "check_run":
        return _extract_suite_target(payload, "check_run")
    return None


async def _run_target_evaluation(
    *,
    settings: GitHubAppSettings,
    token_provider: InstallationTokenProvider,
    http_transport: httpx.AsyncBaseTransport | None,
    target: WebhookTarget,
    delivery_id: str,
) -> JSONResponse:
    async with httpx.AsyncClient(transport=http_transport, timeout=20.0) as client:
        gh_client = GitHubChecksClient(
            settings=settings,
            token_provider=token_provider,
            http_client=client,
        )
        snapshots = (
            await gh_client.fetch_pr_snapshots(
                installation_id=target.installation_id,
                repo_full_name=target.repo_full_name,
                pull_number=target.pull_number,
                head_sha=target.head_sha,
            )
            if target.pull_number is not None
            else []
        )
        report = evaluate_changed_files(snapshots)
        created = await gh_client.publish_check_run(
            installation_id=target.installation_id,
            repo_full_name=target.repo_full_name,
            head_sha=target.head_sha,
            report=report,
        )

    return JSONResponse(
        status_code=200,
        content={
            "status": "evaluated",
            "delivery_id": delivery_id,
            "conclusion": report.conclusion,
            "check_run_id": created.get("id"),
            "checked_lean_files": report.checked_lean_files,
            "checked_result_files": report.checked_result_files,
        },
    )


def create_github_webhook_router(
    settings: GitHubAppSettings,
    http_transport: httpx.AsyncBaseTransport | None = None,
    *,
    include_healthz: bool = True,
) -> APIRouter:
    """Build the drop-in FastAPI ``APIRouter`` for ``packages/finitum-platform``."""
    router = APIRouter(tags=["github-app"])
    token_provider = InstallationTokenProvider(settings)

    if include_healthz:

        @router.get("/healthz")
        async def healthcheck() -> dict[str, Any]:
            return {
                "status": "ok",
                "app_slug": settings.app_slug,
                "configured": settings.is_configured,
            }

    @router.post("/webhooks/github")
    async def handle_github_webhook(request: Request) -> Response:
        raw_body = await request.body()
        sig_header = request.headers.get("X-Hub-Signature-256")
        try:
            verify_webhook_signature(
                secret=settings.webhook_secret,
                payload=raw_body,
                signature_header=sig_header,
            )
        except WebhookAuthError as exc:
            return problem_response(
                status=401,
                title="Unauthorized GitHub Webhook",
                detail=str(exc),
                problem_type="https://finitum.dev/problems/webhook-signature",
                instance=request.url.path,
            )

        try:
            payload = json.loads(raw_body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            return problem_response(
                status=400,
                title="Malformed Webhook JSON",
                detail=str(exc),
                instance=request.url.path,
            )

        event_name = request.headers.get("X-GitHub-Event", "")
        delivery_id = request.headers.get("X-GitHub-Delivery", "")
        if event_name == "ping":
            return JSONResponse(
                status_code=200,
                content={"status": "pong", "delivery_id": delivery_id, "app": settings.app_slug},
            )

        target = extract_webhook_target(event_name, payload) if isinstance(payload, dict) else None
        if target is None:
            return JSONResponse(
                status_code=202,
                content={"status": "ignored", "event": event_name, "delivery_id": delivery_id},
            )

        return await _run_target_evaluation(
            settings=settings,
            token_provider=token_provider,
            http_transport=http_transport,
            target=target,
            delivery_id=delivery_id,
        )

    return router
