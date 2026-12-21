# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0

"""Immutable runtime configuration for the ``@finitum-gate[bot]`` GitHub App."""

from __future__ import annotations

import base64
import binascii
import os
from dataclasses import dataclass


def _normalize_private_key(raw_value: str) -> str:
    """Normalize a raw, escaped-newline, or Base64-encoded RSA PEM private key."""
    trimmed = raw_value.strip()
    if not trimmed:
        return ""
    if "BEGIN" in trimmed:
        return trimmed.replace("\\n", "\n")
    try:
        decoded = base64.b64decode(trimmed, validate=True).decode("utf-8")
    except (binascii.Error, UnicodeDecodeError) as exc:
        msg = "FINITUM_GH_PRIVATE_KEY must be a PEM string or valid Base64-encoded PEM."
        raise ValueError(msg) from exc
    return decoded.strip()


@dataclass(frozen=True, slots=True)
class GitHubAppSettings:
    """Configuration for the ``@finitum-gate[bot]`` GitHub App."""

    app_id: str
    private_key_pem: str
    webhook_secret: str
    app_slug: str = "finitum-gate"
    check_name: str = "Finitum Epistemic Gate"
    github_api_base: str = "https://api.github.com"
    public_base_url: str = "http://127.0.0.1:8787"
    enable_manifest_setup: bool = False

    @property
    def is_configured(self) -> bool:
        """Return ``True`` when App ID, RSA PEM key, and webhook secret are all present."""
        return bool(self.app_id and self.private_key_pem and self.webhook_secret)

    @classmethod
    def from_env(cls) -> GitHubAppSettings:
        """Load configuration from ``FINITUM_GH_*`` environment variables."""
        raw_key = os.environ.get("FINITUM_GH_PRIVATE_KEY", "")
        setup_flag = os.environ.get("FINITUM_ENABLE_MANIFEST_SETUP", "0").strip().lower()
        return cls(
            app_id=os.environ.get("FINITUM_GH_APP_ID", "").strip(),
            private_key_pem=_normalize_private_key(raw_key),
            webhook_secret=os.environ.get("FINITUM_GH_WEBHOOK_SECRET", "").strip(),
            app_slug=os.environ.get("FINITUM_GH_APP_SLUG", "finitum-gate").strip(),
            check_name=os.environ.get("FINITUM_GH_CHECK_NAME", "Finitum Epistemic Gate").strip(),
            github_api_base=os.environ.get(
                "FINITUM_GH_API_BASE",
                "https://api.github.com",
            ).rstrip("/"),
            public_base_url=os.environ.get(
                "FINITUM_PUBLIC_BASE_URL",
                "http://127.0.0.1:8787",
            ).rstrip("/"),
            enable_manifest_setup=setup_flag in {"1", "true", "yes"},
        )
