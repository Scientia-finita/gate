# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0
"""Layer 4 tests for PostgreSQL/SQLite RLS, durable WAL budgets, MCP v2, and PII guards."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from finitum_platform import (
    DurableEvalRunner,
    DurableEvalStore,
    EvalItem,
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
    enable_rls_sql,
    is_valid_iban,
    mask_pii,
    set_tenant_guc_sql,
    unmask_roundtrip,
)

from .conftest import TENANT_A, TENANT_B

if TYPE_CHECKING:
    from pathlib import Path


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
