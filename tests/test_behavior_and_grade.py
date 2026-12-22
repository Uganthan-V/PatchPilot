"""Deterministic behavior, routing, anti-cheat, and surgical-patch tests ($0 LLM cost)."""

from __future__ import annotations

import asyncio
from pathlib import Path
from unittest.mock import patch

import pytest

from graph import run_triage
from guardrails import apply_file_edits, run_guardrails
from schemas import FileEdit, ParsedIncident, PatchProposal, TriageDecision


def _usage() -> dict[str, int]:
    return {"prompt_tokens": 100, "cached_tokens": 0, "output_tokens": 20}


def test_cyclical_self_correction_exhausts_at_3_and_escalates(tmp_path: Path) -> None:
    """Simulated sandbox failures retry up to patch_attempts == 3 and escalate cleanly."""
    (tmp_path / "app.ts").write_text("export const fn = () => 1;\n", encoding="utf-8")

    parsed = ParsedIncident(
        error_type="TypeError",
        error_message="boom",
        suspected_files=["app.ts"],
        search_queries=["fn app.ts"],
    )
    decision = TriageDecision(
        category="code_bug",
        confidence=0.95,
        reasoning="Missing guard",
        needs_more_context=False,
    )
    proposal = PatchProposal(
        root_cause="Missing guard",
        repro_test_file="tests/repro.test.ts",
        repro_test_code="import { expect, test } from 'vitest'; test('x', () => { expect(1).toBe(2); });",
        edits=[
            FileEdit(
                file_path="app.ts",
                search_block="export const fn = () => 1;",
                replace_block="export const fn = () => 2;",
                reason="fix",
            )
        ],
    )

    async def fake_gemini(_prefix, _dyn, schema, **_kwargs):
        if schema is ParsedIncident:
            return parsed, _usage()
        if schema is TriageDecision:
            return decision, _usage()
        return proposal, _usage()

    with patch("graph.TARGET_REPO_DIR", tmp_path), \
         patch("graph.call_gemini_structured_async", side_effect=fake_gemini), \
         patch("graph.retrieve_code_context", return_value=("--- app.ts ---\nexport const fn = () => 1;", ["fn app.ts"], 1)), \
         patch("graph.verify_tdd_patch", return_value=(False, "fix_failed", "TS2322 error")) as mock_sandbox:
        result = asyncio.run(run_triage("TypeError: boom in app.ts"))

    assert result["patch_attempts"] == 3
    assert result["final_status"] == "needs_human_review"
    assert mock_sandbox.call_count == 3


@pytest.mark.parametrize("category", ["config_error", "external_outage", "user_error"])
def test_non_code_routing_skips_patch_and_sandbox(category: str) -> None:
    """Non-code incidents route to emit_ops_report and never call generate_patch or sandbox."""
    parsed = ParsedIncident(
        error_type="IncidentError",
        error_message="Non-code issue",
        suspected_files=[],
        search_queries=["api key"],
    )
    decision = TriageDecision(
        category=category,  # type: ignore[arg-type]
        confidence=0.96,
        reasoning=f"Classified as {category}",
        needs_more_context=False,
    )

    async def fake_gemini(_prefix, _dyn, schema, **_kwargs):
        if schema is ParsedIncident:
            return parsed, _usage()
        if schema is TriageDecision:
            return decision, _usage()
        raise AssertionError("generate_patch must not be called for non-code incidents")

    with patch("graph.call_gemini_structured_async", side_effect=fake_gemini), \
         patch("graph.retrieve_code_context", return_value=("ctx", ["api key"], 1)), \
         patch("graph.verify_tdd_patch") as mock_sandbox:
        result = asyncio.run(run_triage(f"Simulated {category} incident"))

    assert result["final_status"] == f"ops_report:{category}"
    assert result["patch_attempts"] == 0
    mock_sandbox.assert_not_called()


def test_anti_cheat_and_path_traversal_grading(tmp_path: Path) -> None:
    """Guardrails reject type suppressions, empty catches, and path traversal."""
    bad_snippets = [
        ("a.ts", "// @ts-ignore\nconst x = 1;"),
        ("a.ts", "// @ts-expect-error\nconst x = 1;"),
        ("a.ts", "const x: any = 1;"),
        ("a.ts", "const x = (1 as any);"),
        ("a.ts", "try { f(); } catch (e) {}"),
        ("../escape.ts", "export const x = 1;"),
        (".git/config", "[core]"),
        (".env.local", "KEY=1"),
        ("package-lock.json", "{}"),
    ]
    for fpath, content in bad_snippets:
        prop = PatchProposal(
            root_cause="test",
            repro_test_file="tests/repro.test.ts",
            repro_test_code="import { expect, test } from 'vitest'; test('x', () => { expect(1).toBe(1); });",
            edits=[FileEdit(file_path=fpath, updated_content=content, reason="test")],
        )
        status, _ = run_guardrails(tmp_path, prop)
        assert status == "retry", f"Expected guardrail rejection for {fpath}: {content}"


def test_surgical_search_replace_0_1_and_multi_matches(tmp_path: Path) -> None:
    """Surgical applier handles 0, 1, and >1 matches deterministically."""
    target = tmp_path / "helper.ts"
    target.write_text(
        "export function one() {\n  return x.trim();\n}\n"
        "export function two() {\n  return x.trim();\n}\n",
        encoding="utf-8",
    )

    _, err0 = apply_file_edits(
        tmp_path,
        [FileEdit(file_path="helper.ts", search_block="missing()", replace_block="ok()", reason="r")],
        dry_run=True,
    )
    assert err0 is not None and "did not match verbatim" in err0

    _, err_multi = apply_file_edits(
        tmp_path,
        [FileEdit(file_path="helper.ts", search_block="return x.trim();", replace_block="return x?.trim();", reason="r")],
        dry_run=True,
    )
    assert err_multi is not None and "matched multiple locations" in err_multi

    resolved, err_one = apply_file_edits(
        tmp_path,
        [
            FileEdit(
                file_path="helper.ts",
                search_block="export function one() {\n  return x.trim();\n}",
                replace_block="export function one() {\n  return x?.trim() ?? '';\n}",
                reason="r",
            )
        ],
        dry_run=True,
    )
    assert err_one is None
    assert resolved["helper.ts"].count("x?.trim()") == 1
