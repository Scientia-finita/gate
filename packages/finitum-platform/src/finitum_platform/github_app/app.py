# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0

"""Standalone FastAPI application entrypoint for Cloud Run and local setup."""

from __future__ import annotations

from typing import TYPE_CHECKING

from fastapi import FastAPI

from finitum_platform.github_app.config import GitHubAppSettings
from finitum_platform.github_app.manifest import create_manifest_setup_router
from finitum_platform.github_app.router import create_github_webhook_router

if TYPE_CHECKING:
    from pathlib import Path

    import httpx


def create_app(
    settings: GitHubAppSettings | None = None,
    *,
    http_transport: httpx.AsyncBaseTransport | None = None,
    env_output_path: Path | None = None,
) -> FastAPI:
    """Create the ``@finitum-gate[bot]`` FastAPI service."""
    cfg = settings or GitHubAppSettings.from_env()
    app = FastAPI(
        title="FINITUM Epistemic Gate (@finitum-gate[bot])",
        version="0.1.0",
        docs_url=None,
        redoc_url=None,
    )
    app.include_router(create_github_webhook_router(cfg, http_transport=http_transport))
    if cfg.enable_manifest_setup:
        app.include_router(
            create_manifest_setup_router(
                cfg,
                env_output_path=env_output_path,
                http_transport=http_transport,
            )
        )
    return app
