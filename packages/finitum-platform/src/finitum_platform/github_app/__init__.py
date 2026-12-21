# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0

""":mod:`finitum_platform.github_app`: ``@finitum-gate[bot]`` GitHub App integration."""

from __future__ import annotations

from finitum_platform.github_app.app import create_app
from finitum_platform.github_app.config import GitHubAppSettings
from finitum_platform.github_app.epistemic_checks import (
    ChangedFileSnapshot,
    CheckAnnotation,
    GateEvaluationReport,
    audit_lean_file,
    audit_result_json,
    evaluate_changed_files,
    exact_sign_test_power,
)
from finitum_platform.github_app.manifest import build_app_manifest, create_manifest_setup_router
from finitum_platform.github_app.router import create_github_webhook_router, problem_response
from finitum_platform.github_app.security import (
    InstallationTokenProvider,
    WebhookAuthError,
    compute_webhook_signature,
    create_app_jwt,
    verify_webhook_signature,
)

__all__ = [
    "ChangedFileSnapshot",
    "CheckAnnotation",
    "GateEvaluationReport",
    "GitHubAppSettings",
    "InstallationTokenProvider",
    "WebhookAuthError",
    "audit_lean_file",
    "audit_result_json",
    "build_app_manifest",
    "compute_webhook_signature",
    "create_app",
    "create_app_jwt",
    "create_github_webhook_router",
    "create_manifest_setup_router",
    "evaluate_changed_files",
    "exact_sign_test_power",
    "problem_response",
    "verify_webhook_signature",
]
