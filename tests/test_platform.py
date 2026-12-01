"""Comprehensive Layer 4 test suite for ``finitum_platform``."""

from __future__ import annotations

import base64
import hashlib
import json
import math
from typing import TYPE_CHECKING, Any

import httpx
import pytest
from fastapi.testclient import TestClient

from finitum_core import sha256_json
from finitum_platform import (
    ChangedFileSnapshot,
    DurableEvalRunner,
    DurableEvalStore,
    EvalItem,
    GitHubAppSettings,
    HardBudget,
    ModelSpec,
    ProviderCallError,
    ProviderResponse,
    SimulatedWorkerCrash,
    StatelessMcpServer,
    TenantContext,
    TenantIsolatedStore,
    TenantIsolationError,
    TokenBucketLimiter,
    bind_tenant_guc_params,
    canonical_client_bucket_key,
    chunk_scientific_markdown,
    create_platform_app,
    enable_rls_sql,
    evaluate_changed_files,
    exact_sign_test_power,
    is_valid_iban,
    mask_pii,
    set_tenant_guc_sql,
    unmask_roundtrip,
)
from finitum_platform.github_app import (
    compute_webhook_signature,
    create_app,
    create_app_jwt,
)

if TYPE_CHECKING:
    from pathlib import Path

TENANT_A = "11111111-1111-4111-8111-111111111111"
TENANT_B = "22222222-2222-4222-8222-222222222222"


def _der_len(length: int) -> bytes:
    if length < 0x80:
        return bytes([length])
    encoded = length.to_bytes((length.bit_length() + 7) // 8, "big")
    return bytes([0x80 | len(encoded)]) + encoded


def _der_tlv(tag: int, payload: bytes) -> bytes:
    return bytes([tag]) + _der_len(len(payload)) + payload


def _der_int(value: int) -> bytes:
    if value == 0:
        return _der_tlv(0x02, b"\x00")
    raw = value.to_bytes((value.bit_length() + 7) // 8, "big")
    if raw[0] & 0x80:
        raw = b"\x00" + raw
    return _der_tlv(0x02, raw)


def _is_probable_prime(candidate: int) -> bool:
    for witness in (2, 3, 5, 7, 11, 13, 17, 19, 23):
        if candidate % witness == 0:
            return candidate == witness
    d_val = candidate - 1
    rounds = 0
    while d_val % 2 == 0:
        d_val //= 2
        rounds += 1
    for base in (2, 3, 5, 7, 11, 13, 17):
        x_val = pow(base, d_val, candidate)
        if x_val in (1, candidate - 1):
            continue
        for _ in range(rounds - 1):
            x_val = pow(x_val, 2, candidate)
            if x_val == candidate - 1:
                break
        else:
            return False
    return True


def _deterministic_prime(seed_label: bytes, bits: int = 512) -> int:
    digest = hashlib.sha512(seed_label).digest()
    raw = int.from_bytes(digest * ((bits // 512) + 1), "big")
    candidate = (raw & ((1 << bits) - 1)) | (1 << (bits - 1)) | 1
    while not _is_probable_prime(candidate):
        candidate += 2
    return candidate


def _build_ephemeral_pkcs8_rsa() -> tuple[str, int, int]:
    """Generate a deterministic 1024-bit PKCS#8 RSA keypair in pure Python stdlib."""
    pub_e = 65537
    prime_p = _deterministic_prime(b"finitum-ephemeral-rsa-p", 512)
    prime_q = _deterministic_prime(b"finitum-ephemeral-rsa-q", 512)
    while prime_p == prime_q or math.gcd(pub_e, (prime_p - 1) * (prime_q - 1)) != 1:
        prime_q = _deterministic_prime(str(prime_q).encode("ascii"), 512)

    mod_n = prime_p * prime_q
    phi_n = (prime_p - 1) * (prime_q - 1)
    priv_d = pow(pub_e, -1, phi_n)
    dp = priv_d % (prime_p - 1)
    dq = priv_d % (prime_q - 1)
    q_inv = pow(prime_q, -1, prime_p)

    pkcs1_seq = _der_tlv(
        0x30,
        b"".join(
            [
                _der_int(0),
                _der_int(mod_n),
                _der_int(pub_e),
                _der_int(priv_d),
                _der_int(prime_p),
                _der_int(prime_q),
                _der_int(dp),
                _der_int(dq),
                _der_int(q_inv),
            ]
        ),
    )
    rsa_oid = bytes.fromhex("06092a864886f70d0101010500")
    alg_id = _der_tlv(0x30, rsa_oid)
    pkcs8_der = _der_tlv(0x30, _der_int(0) + alg_id + _der_tlv(0x04, pkcs1_seq))
    b64_raw = base64.b64encode(pkcs8_der).decode("ascii")
    b64_lines = [b64_raw[idx : idx + 64] for idx in range(0, len(b64_raw), 64)]
    pem = "\n".join(["-----BEGIN PRIVATE KEY-----", *b64_lines, "-----END PRIVATE KEY-----"])
    return pem, mod_n, pub_e


@pytest.fixture(scope="module")
def rsa_key_bundle() -> tuple[str, int, int]:
    return _build_ephemeral_pkcs8_rsa()


@pytest.fixture
def gh_settings(rsa_key_bundle: tuple[str, int, int]) -> GitHubAppSettings:
    pem, _, _ = rsa_key_bundle
    return GitHubAppSettings(
        app_id="987654",
        private_key_pem=pem,
        webhook_secret="top-secret-hmac",
        enable_manifest_setup=True,
    )


def test_postgres17_force_rls_ddl_and_guc_binding() -> None:
    ddl = enable_rls_sql("experiments")
    assert len(ddl) == 4
    assert ddl[0] == "ALTER TABLE public.experiments ENABLE ROW LEVEL SECURITY;"
    assert ddl[1] == "ALTER TABLE public.experiments FORCE ROW LEVEL SECURITY;"
    assert "AS RESTRICTIVE FOR ALL" in ddl[3]
    assert "NULLIF(current_setting('app.tenant_id', true), '')::uuid" in ddl[3]
    assert "USING (" in ddl[3]
    assert "WITH CHECK (" in ddl[3]

    sql, params = bind_tenant_guc_params(TENANT_A.upper())
    assert sql == set_tenant_guc_sql()
    assert sql == "SELECT set_config('app.tenant_id', :tenant_id, true);"
    assert params == {"tenant_id": TENANT_A}

    ctx = TenantContext.from_raw(TENANT_A, actor_id="researcher-1")
    assert ctx.tenant_id == TENANT_A
    assert ctx.actor_id == "researcher-1"

    with pytest.raises(ValueError, match="Invalid SQL table identifier"):
        enable_rls_sql("experiments; DROP TABLE users;--")
    with pytest.raises(TenantIsolationError):
        bind_tenant_guc_params("")
    with pytest.raises(TenantIsolationError):
        bind_tenant_guc_params("not-a-uuid")


def test_tenant_isolation_attack_matrix_zero_leaks() -> None:
    store = TenantIsolatedStore(":memory:")
    try:
        exp_a = store.create_experiment(
            TENANT_A,
            name="tenant-a-krylov",
            lost=1,
            gained=8,
            total=300,
        )
        exp_b = store.create_experiment(
            TENANT_B,
            name="tenant-b-battery",
            lost=2,
            gained=9,
            total=300,
        )

        assert [r.experiment_id for r in store.list_experiments(TENANT_A)] == [exp_a.experiment_id]
        assert [r.experiment_id for r in store.list_experiments(TENANT_B)] == [exp_b.experiment_id]
        assert store.get_experiment(TENANT_B, exp_a.experiment_id) is None
        assert store.get_experiment(TENANT_A, exp_b.experiment_id) is None

        rows_b = store.execute_core_sql(
            TENANT_B,
            "SELECT experiment_id, tenant_id FROM experiments",
        )
        assert len(rows_b) == 1
        assert rows_b[0]["experiment_id"] == exp_b.experiment_id

        unscoped_rows = store.execute_core_sql(None, "SELECT * FROM experiments")
        assert unscoped_rows == []

        with pytest.raises(TenantIsolationError):
            store.execute_core_sql(
                TENANT_B,
                """
                INSERT INTO experiments (
                    experiment_id, tenant_id, name, verdict,
                    lost, gained, total, tango_ci_json, payload_sha256, created_at
                ) VALUES (?, ?, 'spoof', 'ship', 0, 0, 200, '[0,0]', '00', '2026-01-01T00:00:00Z')
                """,
                ("spoof-exp-1", TENANT_A),
            )

        store.execute_core_sql(
            TENANT_B,
            "UPDATE experiments SET name = 'tampered' WHERE experiment_id = ?",
            (exp_a.experiment_id,),
        )
        intact_a = store.get_experiment(TENANT_A, exp_a.experiment_id)
        assert intact_a is not None
        assert intact_a.name == "tenant-a-krylov"

        with pytest.raises(TenantIsolationError):
            store.execute_core_sql(
                TENANT_B,
                "UPDATE experiments SET tenant_id = ? WHERE experiment_id = ?",
                (TENANT_A, exp_b.experiment_id),
            )

        with pytest.raises(TenantIsolationError):
            store.execute_core_sql(TENANT_B, "SELECT * FROM _experiments_backing")
        with pytest.raises(TenantIsolationError):
            store.execute_core_sql(TENANT_B, "DROP VIEW experiments")

        assert store.delete_experiment(TENANT_B, exp_a.experiment_id) is False
        store.execute_core_sql(TENANT_B, "DELETE FROM experiments")
        assert store.list_experiments(TENANT_B) == []
        surviving_a = store.list_experiments(TENANT_A)
        assert len(surviving_a) == 1
        assert surviving_a[0].experiment_id == exp_a.experiment_id
    finally:
        store.close()


def test_ipv6_subnet_token_bucket_rate_limiter() -> None:
    now = 100.0
    limiter = TokenBucketLimiter(
        capacity=2.0,
        refill_per_second=0.5,
        max_buckets=4,
        clock=lambda: now,
    )

    assert canonical_client_bucket_key("::ffff:198.51.100.7") == "anon|v4:198.51.100.7/32"

    first = limiter.allow("2001:db8:abcd:0042::1", tenant_id=TENANT_A)
    second = limiter.allow("2001:db8:abcd:0042:dead:beef:cafe:9999", tenant_id=TENANT_A)
    third = limiter.allow("2001:db8:abcd:0042::ffff", tenant_id=TENANT_A)

    assert first.allowed is True
    assert second.allowed is True
    assert first.bucket_key == second.bucket_key == third.bucket_key
    assert third.allowed is False
    assert third.retry_after_seconds == pytest.approx(2.0)

    other_net = limiter.allow("2001:db8:abcd:0043::1", tenant_id=TENANT_A)
    assert other_net.allowed is True

    now += 2.5
    refilled = limiter.allow("2001:db8:abcd:0042::2", tenant_id=TENANT_A)
    assert refilled.allowed is True


def test_durable_runner_crash_recovery_zero_duplicate_bills_or_overspend(
    tmp_path: Path,
) -> None:
    wal_db = tmp_path / "durable_eval.sqlite3"
    items = [
        EvalItem(
            item_id=f"item-{idx}",
            prompt=f"Derive conservation check #{idx}",
            max_output_tokens=100,
        )
        for idx in range(6)
    ]
    primary = ModelSpec(
        "gemini-pro-primary",
        input_cost_per_1k_usd=0.05,
        output_cost_per_1k_usd=0.10,
    )
    billed_ledger: list[tuple[str, str, float]] = []

    def metered_provider(
        item: EvalItem,
        model: ModelSpec,
        idem_key: str,
    ) -> ProviderResponse:
        actual_cost = 0.004
        billed_ledger.append((item.item_id, idem_key, actual_cost))
        return ProviderResponse(
            answer=f"verified:{item.item_id}",
            actual_cost_usd=actual_cost,
            model_used=model.model_name,
        )

    store_1 = DurableEvalStore(wal_db)
    try:
        runner_1 = DurableEvalRunner(
            store=store_1,
            provider=metered_provider,
            primary_model=primary,
        )
        with pytest.raises(SimulatedWorkerCrash):
            runner_1.run("run-crash-01", items, budget_limit_usd=0.10, crash_at_step=3)
    finally:
        store_1.close()

    assert len(billed_ledger) == 3

    store_2 = DurableEvalStore(wal_db)
    try:
        runner_2 = DurableEvalRunner(
            store=store_2,
            provider=metered_provider,
            primary_model=primary,
        )
        summary = runner_2.run("run-crash-01", items, budget_limit_usd=0.10)
        assert summary.status == "completed"
        assert summary.completed_count == 6
        assert summary.cache_hits == 3
        assert summary.provider_calls == 3
        assert [r.item_id for r in summary.results] == [it.item_id for it in items]
        assert len(billed_ledger) == 6
        assert len({entry[0] for entry in billed_ledger}) == 6
        assert summary.total_billed_usd == pytest.approx(0.024)
        assert summary.total_billed_usd <= summary.budget_limit_usd

        replay = runner_2.run("run-crash-01", items, budget_limit_usd=0.10)
        assert replay.provider_calls == 0
        assert replay.cache_hits == 6
        assert len(billed_ledger) == 6
    finally:
        store_2.close()


def test_durable_hard_budget_ceiling_and_model_fallback(tmp_path: Path) -> None:
    wal_db = tmp_path / "fallback_budget.sqlite3"
    primary = ModelSpec(
        "primary-flaky",
        input_cost_per_1k_usd=0.10,
        output_cost_per_1k_usd=0.20,
    )
    fallback = ModelSpec(
        "fallback-stable",
        input_cost_per_1k_usd=0.05,
        output_cost_per_1k_usd=0.10,
    )
    items = [
        EvalItem(item_id=f"q-{idx}", prompt="Heat flux invariant", max_output_tokens=100)
        for idx in range(5)
    ]

    calls_by_model: list[str] = []

    def flaky_provider(item: EvalItem, model: ModelSpec, _idem_key: str) -> ProviderResponse:
        calls_by_model.append(model.model_name)
        if model.model_name == "primary-flaky":
            msg = "HTTP 503 upstream overloaded"
            raise ProviderCallError(msg)
        return ProviderResponse(
            answer=f"ok:{item.item_id}",
            actual_cost_usd=0.008,
            model_used=model.model_name,
        )

    store = DurableEvalStore(wal_db)
    try:
        runner = DurableEvalRunner(
            store=store,
            provider=flaky_provider,
            primary_model=primary,
            fallback_model=fallback,
            max_consecutive_failures=2,
        )
        summary = runner.run("run-budget-cap", items, budget_limit_usd=0.025)
        assert summary.fallback_switches == 1
        assert summary.active_model == "fallback-stable"
        assert summary.status == "budget_stopped"
        assert summary.completed_count == 2
        assert summary.skipped_budget_count == 3
        assert summary.total_billed_usd <= summary.budget_limit_usd
        assert calls_by_model[:2] == ["primary-flaky", "primary-flaky"]

        hb = HardBudget(0.01)
        assert hb.available_usd == pytest.approx(0.01)
        hb.reserve("k1", 0.006)
        assert hb.reserved_usd == pytest.approx(0.006)
        hb.settle("k1", 0.004)
        assert hb.spent_usd == pytest.approx(0.004)
    finally:
        store.close()


def test_stateless_mcp_v2_adversarial_zero_untrusted_surrogates() -> None:
    mcp = StatelessMcpServer()

    init_resp = mcp.handle_request({"jsonrpc": "2.0", "id": 1, "method": "initialize"})
    assert init_resp is not None
    assert init_resp["result"]["protocolVersion"] == "2025-03-26"
    assert mcp.handle_request({"jsonrpc": "2.0", "method": "notifications/initialized"}) is None

    tools_resp = mcp.handle_request({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
    assert tools_resp is not None
    tool_names = {t["name"] for t in tools_resp["result"]["tools"]}
    assert tool_names == {
        "check_precision_stagnation",
        "derive_buckingham_pi",
        "evaluate_certified_surrogate",
        "evaluate_promotion_gate",
    }

    prec_resp = mcp.handle_request(
        {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {
                "name": "check_precision_stagnation",
                "arguments": {"background": 1e8, "perturbation": 1.0, "format_name": "binary32"},
            },
        }
    )
    assert prec_resp is not None
    assert prec_resp["result"]["isError"] is False
    assert prec_resp["result"]["structuredContent"]["stagnates"] is True

    pi_resp = mcp.handle_request(
        {
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": {
                "name": "derive_buckingham_pi",
                "arguments": {
                    "quantities": [
                        {"name": "L", "length": 1},
                        {"name": "t", "time": 1},
                        {"name": "alpha", "length": 2, "time": -1},
                    ],
                    "values": {"L": 2.0, "t": 0.5, "alpha": 0.25},
                },
            },
        }
    )
    assert pi_resp is not None
    assert pi_resp["result"]["structuredContent"]["count"] == 1

    gate_resp = mcp.handle_request(
        {
            "jsonrpc": "2.0",
            "id": 5,
            "method": "tools/call",
            "params": {
                "name": "evaluate_promotion_gate",
                "arguments": {"lost": 0, "gained": 0, "total": 5},
            },
        }
    )
    assert gate_resp is not None
    assert gate_resp["result"]["structuredContent"]["verdict"] == "cannot_tell"

    valid_surr = mcp.handle_request(
        {
            "jsonrpc": "2.0",
            "id": 6,
            "method": "tools/call",
            "params": {
                "name": "evaluate_certified_surrogate",
                "arguments": {"initial_temp": 600.0, "ambient_temp": 300.0, "steps": 4},
            },
        }
    )
    assert valid_surr is not None
    assert valid_surr["result"]["structuredContent"]["source"] == "surrogate"

    oob_surr = mcp.handle_request(
        {
            "jsonrpc": "2.0",
            "id": 7,
            "method": "tools/call",
            "params": {
                "name": "evaluate_certified_surrogate",
                "arguments": {"initial_temp": 4500.0, "ambient_temp": 300.0, "steps": 4},
            },
        }
    )
    assert oob_surr is not None
    oob_sc = oob_surr["result"]["structuredContent"]
    assert oob_sc["source"] == "exact_solver_fallback"
    assert oob_sc["fallback_reason"] == "out_of_box"
    assert "initial_temp" in oob_sc["out_of_box_dims"]

    second_law_bad = mcp.handle_request(
        {
            "jsonrpc": "2.0",
            "id": 8,
            "method": "tools/call",
            "params": {
                "name": "evaluate_certified_surrogate",
                "arguments": {
                    "initial_temp": 600.0,
                    "ambient_temp": 300.0,
                    "steps": 3,
                    "candidate_trajectory": [600.0, 520.0, 575.0, 450.0],
                },
            },
        }
    )
    assert second_law_bad is not None
    sl_sc = second_law_bad["result"]["structuredContent"]
    assert sl_sc["source"] == "exact_solver_fallback"
    assert sl_sc["fallback_reason"] == "invariant_violation"
    assert "second_law_monotonicity" in sl_sc["failed_invariants"]
    assert sl_sc["trajectory"][2] < sl_sc["trajectory"][1]

    nan_call = mcp.handle_request(
        {
            "jsonrpc": "2.0",
            "id": 9,
            "method": "tools/call",
            "params": {
                "name": "evaluate_certified_surrogate",
                "arguments": {"initial_temp": float("nan")},
            },
        }
    )
    assert nan_call is not None
    assert nan_call["result"]["isError"] is True
    parse_err = mcp.handle_json_bytes(b"{not-valid-json")
    assert parse_err is not None
    assert parse_err["error"]["code"] == -32700

    stats = mcp.stats()
    assert stats.untrusted_outputs_returned == 0
    assert stats.out_of_box_fallbacks == 1
    assert stats.invariant_fallbacks == 1


def test_scientific_markdown_table_chunking_preserves_and_repeats_headers() -> None:
    small_doc = (
        "## Solidification Regime\n\n"
        "Introductory dimensional scaling narrative filling part of the chunk window "
        "before the experimental Stefan table appears.\n\n"
        "| Alloy | Fo | Bi | Error |\n"
        "| :--- | ---: | ---: | ---: |\n"
        "| Al-Si | 0.12 | 0.04 | 0.001 |\n"
        "| Ti-64 | 0.25 | 0.08 | 0.002 |\n"
    )
    intact_chunks = chunk_scientific_markdown(small_doc, token_budget=75)
    assert len(intact_chunks) == 2
    table_chunks = [c for c in intact_chunks if c.contains_table]
    assert len(table_chunks) == 1
    assert table_chunks[0].is_table_continuation is False
    assert "| Alloy | Fo | Bi | Error |" in table_chunks[0].text
    assert "| Al-Si |" in table_chunks[0].text
    assert "| Ti-64 |" in table_chunks[0].text

    huge_rows = "\n".join(
        f"| Run-{idx:02d} | {0.05 * idx:.2f} | {1.0e-3 * idx:.4f} |" for idx in range(1, 15)
    )
    huge_doc = (
        "## Extended Krylov Sweep\n\n"
        "| Trial | Residual | HeatJ |\n"
        "| :--- | ---: | ---: |\n"
        f"{huge_rows}\n"
    )
    split_chunks = chunk_scientific_markdown(huge_doc, token_budget=45)
    split_tables = [c for c in split_chunks if c.contains_table]
    assert len(split_tables) >= 3
    assert split_tables[0].is_table_continuation is False
    assert all(c.is_table_continuation is True for c in split_tables[1:])
    for tbl_chunk in split_tables:
        lines = tbl_chunk.text.splitlines()
        assert lines[0] == "| Trial | Residual | HeatJ |"
        assert lines[1] == "| :--- | ---: | ---: |"
        assert tbl_chunk.section_heading == "Extended Krylov Sweep"


def test_multilingual_pii_masking_iban_mod97_and_roundtrip() -> None:
    valid_de_iban = "DE89 3704 0044 0532 0130 00"
    valid_ch_iban = "CH93 0076 2011 6238 5295 7"
    fake_sample_code = "DE00 3704 0044 0532 0130 00"
    second_person = "Prof. Dr. Ay\u015fe Y\u0131lmaz"

    assert is_valid_iban(valid_de_iban) is True
    assert is_valid_iban(valid_ch_iban) is True
    assert is_valid_iban(fake_sample_code) is False

    raw_note = (
        f"Kontakt: Sabine M\u00fcller (sabine.mueller@mpg.de) und {second_person} "
        f"reichten Probe {fake_sample_code} unter Second Law und Buckingham Pi ein. "
        f"Erstattung an {valid_de_iban} oder {valid_ch_iban} (sabine.mueller@mpg.de)."
    )
    masked = mask_pii(raw_note)

    assert "Sabine M\u00fcller" not in masked.masked_text
    assert second_person not in masked.masked_text
    assert "sabine.mueller@mpg.de" not in masked.masked_text
    assert valid_de_iban not in masked.masked_text
    assert valid_ch_iban not in masked.masked_text
    assert fake_sample_code in masked.masked_text
    assert "Second Law" in masked.masked_text
    assert "Buckingham Pi" in masked.masked_text
    assert masked.counts_by_type == {"PERSON": 2, "EMAIL": 1, "IBAN": 2}

    clean_out = unmask_roundtrip(masked.masked_text, masked.mapping)
    assert clean_out.clean_roundtrip is True
    assert clean_out.exact_survival_rate == pytest.approx(1.0)
    assert clean_out.unmasked_text == raw_note

    drifted_llm_output = (
        "Summary for [person_1] ([PERSON_2]) via EMAIL_1; wire to [IBAN_1]; reviewer [PERSON_9]."
    )
    audit = unmask_roundtrip(drifted_llm_output, masked.mapping)
    assert audit.clean_roundtrip is False
    assert "Sabine M\u00fcller" in audit.unmasked_text
    assert "sabine.mueller@mpg.de" in audit.unmasked_text
    assert valid_de_iban in audit.unmasked_text
    assert audit.exact_placeholders == ("[PERSON_2]", "[IBAN_1]")
    assert set(audit.altered_placeholders) == {"[person_1]", "EMAIL_1"}
    assert audit.invented_placeholders == ("[PERSON_9]",)
    assert audit.missing_placeholders == ("[IBAN_2]",)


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
