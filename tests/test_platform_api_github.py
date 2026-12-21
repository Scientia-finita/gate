# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0
"""Layer 4 tests for FastAPI routes, RFC 9457 errors, RS256 JWT, and GitHub App webhooks."""

from __future__ import annotations

import base64
import hashlib
import json
from typing import TYPE_CHECKING, Any

import httpx
import pytest
from fastapi.testclient import TestClient

from finitum_core import sha256_json
from finitum_platform import (
    ChangedFileSnapshot,
    GitHubAppSettings,
    StatelessMcpServer,
    TokenBucketLimiter,
    chunk_scientific_markdown,
    create_platform_app,
    evaluate_changed_files,
    exact_sign_test_power,
)
from finitum_platform.github_app import (
    compute_webhook_signature,
    create_app,
    create_app_jwt,
)

from .conftest import TENANT_A, TENANT_B

if TYPE_CHECKING:
    from pathlib import Path


def test_github_app_epistemic_checks_and_stdlib_rs256_jwt(
    rsa_key_bundle: tuple[str, int, int],
) -> None:
    pem, mod_n, pub_e = rsa_key_bundle
    jwt_token = create_app_jwt(app_id="987654", private_key_pem=pem, now_epoch=1_750_000_000)
    parts = jwt_token.split(".")
    assert len(parts) == 3

    padded_sig = parts[2] + "=" * (-len(parts[2]) % 4)
    sig_bytes = base64.urlsafe_b64decode(padded_sig)
    recovered_int = pow(int.from_bytes(sig_bytes, "big"), pub_e, mod_n)
    recovered_em = recovered_int.to_bytes((mod_n.bit_length() + 7) // 8, "big")
    expected_digest = hashlib.sha256(f"{parts[0]}.{parts[1]}".encode("ascii")).digest()
    assert recovered_em.startswith(b"\x00\x01\xff")
    assert recovered_em.endswith(expected_digest)

    clean_lean = ChangedFileSnapshot(
        path="lean/Finitum/CausalCone.lean",
        content=(
            "-- sorry in line comment\n"
            "/- outer /- sorry -/ block -/\n"
            "theorem cone_exact (n : Nat) : n = n := rfl\n"
        ),
    )
    bad_lean = ChangedFileSnapshot(
        path="lean/Finitum/Broken.lean",
        content="axiom magic_oracle : False\ntheorem oops : 1 = 2 := by sorry\n",
    )
    assert evaluate_changed_files([clean_lean]).conclusion == "success"
    bad_lean_report = evaluate_changed_files([bad_lean])
    assert bad_lean_report.conclusion == "failure"
    assert len(bad_lean_report.annotations) == 2

    assert 0.0 <= exact_sign_test_power(8, 0.75) < 0.80
    assert exact_sign_test_power(40, 0.75) >= 0.85

    good_payload = {
        "wins": 28,
        "losses": 4,
        "alt_win_prob": 0.80,
        "tango_ci_lower": 0.012,
        "non_inferiority_margin": 0.02,
        "second_law_satisfied": True,
        "monotonicity_violation_rate": 0.0,
        "untrusted_surrogate_escapes": 0,
        "float32_stagnation_unrepaired": False,
    }
    good_snap = ChangedFileSnapshot(
        path="results/verified_gate.json",
        content=json.dumps(
            {
                "provenance": {"payload_sha256": sha256_json(good_payload)},
                "payload": good_payload,
            }
        ),
    )
    assert evaluate_changed_files([good_snap]).conclusion == "success"

    tampered_snap = ChangedFileSnapshot(
        path="results/tampered_gate.json",
        content=json.dumps(
            {
                "provenance": {"payload_sha256": "0" * 64},
                "payload": {
                    "wins": 3,
                    "losses": 2,
                    "tango_ci_lower": -0.09,
                    "non_inferiority_margin": 0.02,
                    "second_law_satisfied": False,
                    "monotonicity_violation_rate": 0.25,
                    "untrusted_surrogate_escapes": 1,
                    "float32_stagnation_unrepaired": True,
                },
            }
        ),
    )
    tampered_report = evaluate_changed_files([tampered_snap])
    assert tampered_report.conclusion == "failure"
    assert len(tampered_report.annotations) == 7


def test_unified_fastapi_science_and_tenant_experiments(
    gh_settings: GitHubAppSettings,
) -> None:
    client = TestClient(create_platform_app(github_settings=gh_settings))

    health = client.get("/healthz")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"

    prec = client.post(
        "/v1/precision/audit",
        json={"background": 1e8, "perturbation": 0.5, "format_name": "binary32"},
    )
    assert prec.status_code == 200
    assert prec.json()["stagnates"] is True

    pi_res = client.post(
        "/v1/units/pi-groups",
        json={"quantities": [{"name": "x", "length": 1}, {"name": "L", "length": 1}]},
    )
    assert pi_res.status_code == 200
    assert pi_res.json()["count"] == 1

    gate_res = client.post(
        "/v1/gate/decide",
        json={"lost": 1, "gained": 12, "total": 400, "max_allowed_loss": 0.03},
    )
    assert gate_res.status_code == 200
    assert gate_res.json()["verdict"] == "ship"

    surr_res = client.post(
        "/v1/surrogate/predict",
        json={
            "initial_temp": 600.0,
            "ambient_temp": 300.0,
            "steps": 2,
            "candidate_trajectory": [600.0, 650.0, 500.0],
        },
    )
    assert surr_res.status_code == 200
    assert surr_res.json()["source"] == "exact_solver_fallback"
    assert surr_res.json()["untrusted_outputs_returned"] == 0

    no_tenant = client.get("/v1/experiments")
    assert no_tenant.status_code == 401
    assert no_tenant.headers["content-type"].startswith("application/problem+json")

    bad_tenant = client.get("/v1/experiments", headers={"X-Tenant-ID": "bad-uuid"})
    assert bad_tenant.status_code == 400
    assert bad_tenant.headers["content-type"].startswith("application/problem+json")

    invalid_body = client.post(
        "/v1/experiments",
        headers={"X-Tenant-ID": TENANT_A},
        json={"name": "", "lost": -1, "gained": 0, "total": 0},
    )
    assert invalid_body.status_code == 422
    assert invalid_body.headers["content-type"].startswith("application/problem+json")

    created_a = client.post(
        "/v1/experiments",
        headers={"X-Tenant-ID": TENANT_A},
        json={"name": "exp-alpha", "lost": 1, "gained": 10, "total": 350},
    )
    assert created_a.status_code == 201
    exp_id = created_a.json()["experiment_id"]

    cross_get = client.get(f"/v1/experiments/{exp_id}", headers={"X-Tenant-ID": TENANT_B})
    assert cross_get.status_code == 404
    assert cross_get.headers["content-type"].startswith("application/problem+json")
    assert client.get("/v1/experiments", headers={"X-Tenant-ID": TENANT_B}).json()["count"] == 0

    own_get = client.get(f"/v1/experiments/{exp_id}", headers={"X-Tenant-ID": TENANT_A})
    assert own_get.status_code == 200
    assert own_get.json()["name"] == "exp-alpha"
    del_resp = client.delete(f"/v1/experiments/{exp_id}", headers={"X-Tenant-ID": TENANT_A})
    assert del_resp.status_code == 204


def test_unified_fastapi_mcp_and_github_webhook(
    gh_settings: GitHubAppSettings,
    rsa_key_bundle: tuple[str, int, int],
    tmp_path: Path,
) -> None:
    pem, _, _ = rsa_key_bundle
    published_checks: list[dict[str, Any]] = []
    lean_b64 = base64.b64encode(b"theorem hole : False := by sorry\n").decode("ascii")

    def mock_gh_api(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path == "/app/installations/77/access_tokens":
            return httpx.Response(
                201,
                json={"token": "ghs_unit_token", "expires_at": "2099-01-01T00:00:00Z"},
            )
        if path == "/repos/Scientia-finita/finitum/pulls/9/files":
            return httpx.Response(
                200,
                json=[{"filename": "lean/Finitum/Hole.lean", "status": "modified"}],
            )
        if path == "/repos/Scientia-finita/finitum/contents/lean/Finitum/Hole.lean":
            return httpx.Response(200, json={"encoding": "base64", "content": lean_b64})
        if path == "/repos/Scientia-finita/finitum/check-runs":
            published_checks.append(json.loads(request.content.decode("utf-8")))
            return httpx.Response(201, json={"id": 7701})
        if path == "/app-manifests/otc-1/conversions":
            return httpx.Response(
                201,
                json={
                    "id": 100200,
                    "slug": "finitum-gate",
                    "webhook_secret": "manifest-secret",
                    "pem": pem,
                },
            )
        return httpx.Response(404)

    env_path = tmp_path / ".env.github-app"
    client = TestClient(
        create_platform_app(
            github_settings=gh_settings,
            github_http_transport=httpx.MockTransport(mock_gh_api),
            manifest_env_output_path=env_path,
        )
    )

    mcp_notif = client.post("/mcp", json={"jsonrpc": "2.0", "method": "notifications/initialized"})
    assert mcp_notif.status_code == 202
    mcp_list = client.post("/mcp", json={"jsonrpc": "2.0", "id": 11, "method": "tools/list"})
    assert mcp_list.status_code == 200
    assert len(mcp_list.json()["result"]["tools"]) == 4

    bad_wh = client.post(
        "/webhooks/github",
        content=b"{}",
        headers={"X-GitHub-Event": "ping", "X-Hub-Signature-256": "sha256=00"},
    )
    assert bad_wh.status_code == 401
    assert bad_wh.headers["content-type"].startswith("application/problem+json")

    pr_raw = json.dumps(
        {
            "action": "opened",
            "installation": {"id": 77},
            "repository": {"full_name": "Scientia-finita/finitum"},
            "pull_request": {"number": 9, "head": {"sha": "feedface1234"}},
        }
    ).encode("utf-8")
    pr_sig = compute_webhook_signature(gh_settings.webhook_secret, pr_raw)
    pr_wh = client.post(
        "/webhooks/github",
        content=pr_raw,
        headers={
            "X-GitHub-Event": "pull_request",
            "X-GitHub-Delivery": "deliv-9",
            "X-Hub-Signature-256": pr_sig,
        },
    )
    assert pr_wh.status_code == 200
    assert pr_wh.json()["conclusion"] == "failure"
    assert len(published_checks) == 1

    assert client.get("/github/setup").status_code == 200
    assert client.get("/github/setup/callback?code=otc-1").status_code == 200
    assert env_path.exists()

    standalone_client = TestClient(create_app(gh_settings))
    assert standalone_client.get("/healthz").status_code == 200


def test_fastapi_rate_limit_returns_rfc9457_429() -> None:
    tight_limiter = TokenBucketLimiter(capacity=1.0, refill_per_second=0.01)
    client = TestClient(create_platform_app(rate_limiter=tight_limiter))

    first = client.post(
        "/v1/precision/audit",
        headers={"X-Forwarded-For": "2001:db8:99:1::10"},
        json={"background": 100.0, "perturbation": 0.1},
    )
    assert first.status_code == 200

    second = client.post(
        "/v1/precision/audit",
        headers={"X-Forwarded-For": "2001:db8:99:1::9999"},
        json={"background": 100.0, "perturbation": 0.1},
    )
    assert second.status_code == 429
    assert second.headers["content-type"].startswith("application/problem+json")
    assert "Retry-After" in second.headers


def test_edge_cases_mcp_invariants_config_and_check_suite(
    gh_settings: GitHubAppSettings,
    rsa_key_bundle: tuple[str, int, int],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pem, _, _ = rsa_key_bundle
    encoded_pem = base64.b64encode(pem.encode("utf-8")).decode("ascii")
    monkeypatch.setenv("FINITUM_GH_APP_ID", "4242")
    monkeypatch.setenv("FINITUM_GH_PRIVATE_KEY", encoded_pem)
    monkeypatch.setenv("FINITUM_GH_WEBHOOK_SECRET", "s3cr3t")
    env_cfg = GitHubAppSettings.from_env()
    assert env_cfg.is_configured is True

    monkeypatch.setenv("FINITUM_GH_PRIVATE_KEY", "***invalid-base64***")
    with pytest.raises(ValueError, match="FINITUM_GH_PRIVATE_KEY"):
        GitHubAppSettings.from_env()

    mcp = StatelessMcpServer()
    assert mcp.handle_request({"jsonrpc": "2.0", "id": 20, "method": "ping"}) is not None
    bad_method = mcp.handle_request({"jsonrpc": "2.0", "id": 21, "method": "unknown/op"})
    assert bad_method is not None
    assert bad_method["error"]["code"] == -32601
    bad_tool = mcp.handle_request(
        {
            "jsonrpc": "2.0",
            "id": 22,
            "method": "tools/call",
            "params": {"name": "no_such_tool", "arguments": {}},
        }
    )
    assert bad_tool is not None
    assert bad_tool["error"]["code"] == -32602

    # First-Law conservation, causal light-cone, and surrogate length exception fallbacks
    flux_fb = mcp.handle_request(
        {
            "jsonrpc": "2.0",
            "id": 23,
            "method": "tools/call",
            "params": {
                "name": "evaluate_certified_surrogate",
                "arguments": {
                    "initial_temp": 500.0,
                    "ambient_temp": 300.0,
                    "steps": 2,
                    "candidate_trajectory": [500.0, 420.0, 360.0],
                    "candidate_flux_out": 9999.0,
                },
            },
        }
    )
    assert flux_fb is not None
    assert "first_law_conservation" in flux_fb["result"]["structuredContent"]["failed_invariants"]

    cone_fb = mcp.handle_request(
        {
            "jsonrpc": "2.0",
            "id": 24,
            "method": "tools/call",
            "params": {
                "name": "evaluate_certified_surrogate",
                "arguments": {
                    "initial_temp": 500.0,
                    "ambient_temp": 300.0,
                    "dt": 0.1,
                    "steps": 2,
                    "max_wave_speed": 1.0,
                    "perturbation_distances": [0.0, 0.1, 25.0],
                    "candidate_support": [1.0, 0.5, 0.4],
                },
            },
        }
    )
    assert cone_fb is not None
    assert "causal_light_cone" in cone_fb["result"]["structuredContent"]["failed_invariants"]

    exc_fb = mcp.handle_request(
        {
            "jsonrpc": "2.0",
            "id": 25,
            "method": "tools/call",
            "params": {
                "name": "evaluate_certified_surrogate",
                "arguments": {
                    "initial_temp": 500.0,
                    "ambient_temp": 300.0,
                    "steps": 4,
                    "candidate_trajectory": [500.0, 400.0],
                },
            },
        }
    )
    assert exc_fb is not None
    assert exc_fb["result"]["structuredContent"]["fallback_reason"] == "surrogate_exception"
    assert mcp.stats().untrusted_outputs_returned == 0

    # Oversized prose splitting & webhook ping / check_suite / malformed JSON
    long_prose = " ".join(f"term{idx}" for idx in range(30))
    assert len(chunk_scientific_markdown(long_prose, token_budget=10)) == 3

    def mock_suite(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/app/installations/88/access_tokens":
            return httpx.Response(
                201,
                json={"token": "ghs_cached", "expires_at": "2099-01-01T00:00:00Z"},
            )
        if request.url.path == "/repos/Scientia-finita/finitum/check-runs":
            return httpx.Response(201, json={"id": 8801})
        return httpx.Response(404)

    client = TestClient(
        create_platform_app(
            github_settings=gh_settings,
            github_http_transport=httpx.MockTransport(mock_suite),
        )
    )
    dup_pi = client.post(
        "/v1/units/pi-groups",
        json={"quantities": [{"name": "L", "length": 1}, {"name": "L", "length": 1}]},
    )
    assert dup_pi.status_code == 422
    assert dup_pi.headers["content-type"].startswith("application/problem+json")
    assert client.get("/no-such-route").status_code == 404

    ping_bytes = b'{"zen":"finitum"}'
    ping_res = client.post(
        "/webhooks/github",
        content=ping_bytes,
        headers={
            "X-GitHub-Event": "ping",
            "X-Hub-Signature-256": compute_webhook_signature(
                gh_settings.webhook_secret,
                ping_bytes,
            ),
        },
    )
    assert ping_res.status_code == 200

    suite_bytes = json.dumps(
        {
            "action": "requested",
            "installation": {"id": 88},
            "repository": {"full_name": "Scientia-finita/finitum"},
            "check_suite": {"head_sha": "abcd1234", "pull_requests": []},
        }
    ).encode("utf-8")
    suite_res = client.post(
        "/webhooks/github",
        content=suite_bytes,
        headers={
            "X-GitHub-Event": "check_suite",
            "X-Hub-Signature-256": compute_webhook_signature(
                gh_settings.webhook_secret,
                suite_bytes,
            ),
        },
    )
    assert suite_res.status_code == 200

    bad_json = b"{broken"
    malformed_wh = client.post(
        "/webhooks/github",
        content=bad_json,
        headers={
            "X-GitHub-Event": "push",
            "X-Hub-Signature-256": compute_webhook_signature(gh_settings.webhook_secret, bad_json),
        },
    )
    assert malformed_wh.status_code == 400
    assert malformed_wh.headers["content-type"].startswith("application/problem+json")
