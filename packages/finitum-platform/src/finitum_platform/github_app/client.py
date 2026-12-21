# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0

"""Async GitHub REST API client for PR file inspection and Check Run publishing."""

from __future__ import annotations

import base64
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

from finitum_platform.github_app.epistemic_checks import (
    ChangedFileSnapshot,
    GateEvaluationReport,
)

if TYPE_CHECKING:
    import httpx

    from finitum_platform.github_app.config import GitHubAppSettings
    from finitum_platform.github_app.security import InstallationTokenProvider

_REMOVED_STATUS = "removed"


def _auth_headers(installation_token: str) -> dict[str, str]:
    return {
        "Authorization": f"Bearer {installation_token}",
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
    }


def _should_inspect_path(path: str) -> bool:
    normalized = path.replace("\\", "/")
    return normalized.endswith(".lean") or (
        normalized.endswith(".json")
        and (normalized.startswith("results/") or "/results/" in normalized)
    )


class GitHubChecksClient:
    """Fetches modified PR snapshots and publishes GitHub Check Runs."""

    def __init__(
        self,
        *,
        settings: GitHubAppSettings,
        token_provider: InstallationTokenProvider,
        http_client: httpx.AsyncClient,
    ) -> None:
        self._settings = settings
        self._tokens = token_provider
        self._http = http_client

    async def fetch_pr_snapshots(
        self,
        *,
        installation_id: int,
        repo_full_name: str,
        pull_number: int,
        head_sha: str,
    ) -> list[ChangedFileSnapshot]:
        """Fetch text snapshots of epistemic-relevant files modified in a Pull Request."""
        token = await self._tokens.get_token(installation_id, self._http)
        files_url = (
            f"{self._settings.github_api_base}/repos/{repo_full_name}"
            f"/pulls/{pull_number}/files?per_page=100"
        )
        resp = await self._http.get(files_url, headers=_auth_headers(token))
        resp.raise_for_status()
        file_entries: list[dict[str, Any]] = resp.json()

        snapshots: list[ChangedFileSnapshot] = []
        for entry in file_entries:
            filename = str(entry.get("filename", ""))
            status = str(entry.get("status", ""))
            if status == _REMOVED_STATUS or not _should_inspect_path(filename):
                continue
            text = await self._fetch_file_content(
                token=token,
                repo_full_name=repo_full_name,
                path=filename,
                ref=head_sha,
            )
            if text is not None:
                snapshots.append(ChangedFileSnapshot(path=filename, content=text))
        return snapshots

    async def _fetch_file_content(
        self,
        *,
        token: str,
        repo_full_name: str,
        path: str,
        ref: str,
    ) -> str | None:
        url = f"{self._settings.github_api_base}/repos/{repo_full_name}/contents/{path}"
        resp = await self._http.get(
            url,
            params={"ref": ref},
            headers=_auth_headers(token),
        )
        if resp.status_code == 404:
            return None
        resp.raise_for_status()
        body = resp.json()
        if not isinstance(body, dict) or body.get("encoding") != "base64":
            return None
        encoded = str(body.get("content", "")).replace("\n", "")
        return base64.b64decode(encoded).decode("utf-8", errors="replace")

    async def publish_check_run(
        self,
        *,
        installation_id: int,
        repo_full_name: str,
        head_sha: str,
        report: GateEvaluationReport,
    ) -> dict[str, Any]:
        """Create a completed Check Run on ``head_sha`` with inline annotations."""
        token = await self._tokens.get_token(installation_id, self._http)
        now_iso = datetime.now(tz=UTC).isoformat()
        payload: dict[str, Any] = {
            "name": self._settings.check_name,
            "head_sha": head_sha,
            "status": "completed",
            "started_at": now_iso,
            "completed_at": now_iso,
            "conclusion": report.conclusion,
            "output": {
                "title": report.title,
                "summary": report.summary_markdown,
                "annotations": [item.to_github_dict() for item in report.annotations],
            },
        }
        url = f"{self._settings.github_api_base}/repos/{repo_full_name}/check-runs"
        resp = await self._http.post(url, headers=_auth_headers(token), json=payload)
        resp.raise_for_status()
        result: dict[str, Any] = resp.json()
        return result
