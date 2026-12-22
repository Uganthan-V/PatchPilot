"""Deterministic unit tests for guardrails, surgical search/replace, deduplication, and routing."""

from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace

from github_publisher import (
    build_ops_issue_payload,
    build_pr_payload,
    publish_triage_result,
)
from graph import _route_after_classify, _route_after_validate, format_report
from guardrails import (
    apply_file_edits,
    run_guardrails,
    validate_anti_cheat,
    validate_diff_tiers,
    validate_paths,
)
from sandbox import load_dummy_env
from schemas import FileEdit, ParsedIncident, PatchProposal, TriageDecision, TriageState
from tools import _extract_usage, _format_dedup_chunks, retrieve_code_context


def _make_proposal(
    edits: list[FileEdit],
    *,
    test_file: str = "tests/repro.test.ts",
    test_code: str = "import { expect, test } from 'vitest'; test('x', () => { expect(1).toBe(1); });",
    is_multi: bool = False,
    justification: str = "",
) -> PatchProposal:
    return PatchProposal(
        root_cause="Null check missing",
        repro_test_file=test_file,
        repro_test_code=test_code,
        is_multi_file_fix=is_multi,
        multi_file_justification=justification,
        edits=edits,
    )


def test_anti_cheat_rejects_ts_ignore_and_empty_catch(tmp_path: Path) -> None:
    p1 = _make_proposal([FileEdit(file_path="a.ts", updated_content="// @ts-ignore\nconst x = 1;", reason="hack")])
    err1 = validate_anti_cheat(tmp_path, p1)
    assert err1 is not None and "@ts-ignore" in err1

    p2 = _make_proposal([FileEdit(file_path="a.ts", updated_content="try { f(); } catch (e) {}", reason="swallow")])
    err2 = validate_anti_cheat(tmp_path, p2)
    assert err2 is not None and "empty catch" in err2

    p3 = _make_proposal([FileEdit(file_path="a.ts", updated_content="const x: any = 1;", reason="any")])
    err3 = validate_anti_cheat(tmp_path, p3)
    assert err3 is not None and "any" in err3


def test_path_traversal_and_protected_files_rejected(tmp_path: Path) -> None:
    for bad in ("../outside.ts", ".git/config", "package-lock.json", ".env.local"):
        p = _make_proposal([FileEdit(file_path=bad, updated_content="x", reason="bad")])
        err = validate_paths(tmp_path, p)
        assert err is not None, f"Expected rejection for {bad}"


def test_tiered_multi_file_diff_guardrail(tmp_path: Path) -> None:
    p_small = _make_proposal([
        FileEdit(file_path="a.ts", updated_content="export const a = 1;", reason="fix"),
        FileEdit(file_path="b.ts", updated_content="export const b = 2;", reason="fix"),
    ])
    status, _ = validate_diff_tiers(tmp_path, p_small)
    assert status == "ok"

    edits_3 = [FileEdit(file_path=f"f{i}.ts", updated_content="export const x = 1;", reason="fix") for i in range(3)]
    status_retry, _ = validate_diff_tiers(tmp_path, _make_proposal(edits_3, is_multi=False))
    assert status_retry == "retry"

    status_ok, _ = validate_diff_tiers(
        tmp_path,
        _make_proposal(edits_3, is_multi=True, justification="Shared type update across 3 modules."),
    )
    assert status_ok == "ok"

    edits_6 = [FileEdit(file_path=f"f{i}.ts", updated_content="export const x = 1;", reason="fix") for i in range(6)]
    status_esc, _ = run_guardrails(
        tmp_path,
        _make_proposal(edits_6, is_multi=True, justification="Too many files."),
    )
    assert status_esc == "escalate"


def test_surgical_search_replace_exact_zero_and_multiple_matches(tmp_path: Path) -> None:
    target = tmp_path / "svc.ts"
    target.write_text(
        "function a(s?: string) {\n  return s.trim();\n}\n"
        "function b(s?: string) {\n  return s.trim();\n}\n",
        encoding="utf-8",
    )

    # 0 matches -> clear retry error
    _, err0 = apply_file_edits(
        tmp_path,
        [FileEdit(file_path="svc.ts", search_block="nonexistent()", replace_block="x", reason="fix")],
        dry_run=True,
    )
    assert err0 is not None and "did not match verbatim" in err0

    # >1 matches -> ambiguity error
    _, err_multi = apply_file_edits(
        tmp_path,
        [FileEdit(file_path="svc.ts", search_block="return s.trim();", replace_block="return s?.trim() ?? '';", reason="fix")],
        dry_run=True,
    )
    assert err_multi is not None and "matched multiple locations" in err_multi

    # Exact single match with surrounding context -> clean replacement
    resolved, err_ok = apply_file_edits(
        tmp_path,
        [
            FileEdit(
                file_path="svc.ts",
                search_block="function a(s?: string) {\n  return s.trim();\n}",
                replace_block="function a(s?: string) {\n  return s?.trim() ?? '';\n}",
                reason="guard undefined s",
            )
        ],
        dry_run=False,
    )
    assert err_ok is None
    assert "function a(s?: string) {\n  return s?.trim() ?? '';\n}" in resolved["svc.ts"]
    assert target.read_text(encoding="utf-8").count("s?.trim()") == 1


def test_deduplication_and_circuit_breaker() -> None:
    seen: set[str] = set()
    chunks = [
        {"file_path": "services/geminiService.ts", "chunk_index": 1, "start_line": 10, "end_line": 20, "code": "a"},
        {"file_path": "services/geminiService.ts", "chunk_index": 1, "start_line": 10, "end_line": 20, "code": "a"},
        {"file_path": "services/geminiService.ts", "chunk_index": 2, "start_line": 21, "end_line": 30, "code": "b"},
    ]
    text, added = _format_dedup_chunks(chunks, seen)
    assert added == 2
    assert len(seen) == 2
    assert "a" in text and "b" in text

    ctx, executed, count = asyncio.run(
        retrieve_code_context(["q"], [], seen, retrieval_attempts=2)
    )
    assert ctx == "" and executed == [] and count == 0


def test_non_code_routing_skips_sandbox() -> None:
    state: TriageState = {
        "incident_raw": "401 Unauthorized: API_KEY_INVALID when calling Gemini API",
        "parsed": None,
        "past_queries": [],
        "seen_chunk_ids": set(),
        "retrieved_context": "",
        "retrieval_attempts": 1,
        "decision": TriageDecision(
            category="config_error",
            confidence=0.98,
            reasoning="Invalid API key in environment config.",
            needs_more_context=False,
        ),
        "proposal": None,
        "sandbox_stage": "",
        "last_error": "",
        "patch_attempts": 0,
        "final_status": "",
        "trace_log": [],
    }
    assert _route_after_classify(state) == "emit_ops_report"
    state["final_status"] = "needs_human_review"
    assert _route_after_validate(state) == "emit_human_escalation"


def test_load_dummy_env_strips_real_secrets(tmp_path: Path) -> None:
    # Case 1: .env.example present -> reads keys only from .env.example
    (tmp_path / ".env.example").write_text(
        "# comment\nAPI_KEY=your-key-here\nexport SECOND_SECRET=placeholder\n",
        encoding="utf-8",
    )
    (tmp_path / ".env.local").write_text("REAL_SECRET=super-secret-value\n", encoding="utf-8")
    env1 = load_dummy_env(tmp_path)
    assert env1["CI"] == "true"
    assert env1["NODE_ENV"] == "test"
    assert env1["API_KEY"] == "test-dummy-value"
    assert env1["SECOND_SECRET"] == "test-dummy-value"
    assert "REAL_SECRET" not in env1
    assert "super-secret-value" not in env1.values()

    # Case 2: .env.example absent -> falls back to .env / .env.local keys, never copying values
    sub = tmp_path / "no_example"
    sub.mkdir()
    (sub / ".env.local").write_text("MY_TOKEN=live-secret-12345\n", encoding="utf-8")
    env2 = load_dummy_env(sub)
    assert env2["MY_TOKEN"] == "test-dummy-value"
    assert "live-secret-12345" not in env2.values()


def test_usage_metadata_and_report_cache_summary() -> None:
    fake_resp = SimpleNamespace(
        usage_metadata=SimpleNamespace(
            prompt_token_count=2000,
            cached_content_token_count=1500,
            candidates_token_count=120,
        )
    )
    usage = _extract_usage(fake_resp)
    assert usage == {"prompt_tokens": 2000, "cached_tokens": 1500, "output_tokens": 120}

    # Verify None cached_content_token_count defaults cleanly to 0
    fake_none = SimpleNamespace(
        usage_metadata=SimpleNamespace(
            prompt_token_count=500,
            cached_content_token_count=None,
            candidates_token_count=40,
        )
    )
    assert _extract_usage(fake_none) == {"prompt_tokens": 500, "cached_tokens": 0, "output_tokens": 40}

    state: TriageState = {
        "incident_raw": "test",
        "parsed": None,
        "past_queries": [],
        "seen_chunk_ids": set(),
        "retrieved_context": "",
        "retrieval_attempts": 1,
        "decision": None,
        "proposal": None,
        "sandbox_stage": "",
        "last_error": "",
        "patch_attempts": 0,
        "final_status": "ops_report:config_error",
        "trace_log": [],
        "total_prompt_tokens": 2500,
        "total_cached_tokens": 1500,
        "total_output_tokens": 160,
        "published_url": "",
    }
    report = format_report(state)
    assert "Prompt: 2500 | Cached: 1500 (60.0%) | Output: 160" in report


def test_github_publisher_dry_run_payloads() -> None:
    pr_state: TriageState = {
        "incident_raw": "TypeError in extractCleanContent",
        "parsed": ParsedIncident(
            error_type="TypeError",
            error_message="Cannot read trim",
            suspected_files=["services/geminiService.ts"],
            search_queries=["extractCleanContent"],
        ),
        "past_queries": [],
        "seen_chunk_ids": set(),
        "retrieved_context": "",
        "retrieval_attempts": 1,
        "decision": TriageDecision(
            category="code_bug",
            confidence=0.95,
            reasoning="Missing null check",
        ),
        "proposal": _make_proposal([
            FileEdit(file_path="services/geminiService.ts", search_block="a", replace_block="b", reason="fix")
        ]),
        "sandbox_stage": "passed",
        "last_error": "",
        "patch_attempts": 1,
        "final_status": "pr_ready",
        "trace_log": [],
        "total_prompt_tokens": 100,
        "total_cached_tokens": 0,
        "total_output_tokens": 50,
        "published_url": "",
    }
    pr_payload = build_pr_payload(pr_state, "--- a/x\n+++ b/x\n")
    assert pr_payload["branch"].startswith("fix/triage-")
    assert "Autonomous Triage Draft PR" in pr_payload["body"]
    dry_pr = publish_triage_result(pr_state, diff_text="--- a/x\n+++ b/x\n", publish=False)
    assert dry_pr.startswith("[dry-run] Would push branch fix/triage-")

    ops_state = dict(pr_state)
    ops_state["final_status"] = "ops_report:config_error"
    ops_state["decision"] = TriageDecision(
        category="config_error",
        confidence=0.98,
        reasoning="Invalid API key",
    )
    ops_payload = build_ops_issue_payload(ops_state)  # type: ignore[arg-type]
    assert ops_payload["label"] == "triage:ops"
    assert "[Triage Ops] config_error: TypeError" == ops_payload["title"]
    dry_ops = publish_triage_result(ops_state, publish=False)  # type: ignore[arg-type]
    assert dry_ops.startswith("[dry-run] Would open Ops Issue")
