"""Cyclical LangGraph autonomous bug-triage and TDD patch verification engine."""

from __future__ import annotations

import argparse
import asyncio
import difflib
import os
import re
import sys
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from langgraph.graph import END, START, StateGraph

from github_publisher import publish_triage_result
from guardrails import apply_file_edits, run_guardrails
from sandbox import verify_tdd_patch
from schemas import ParsedIncident, PatchProposal, TriageDecision, TriageState
from tools import MAX_RETRIEVALS, call_gemini_structured_async, retrieve_code_context

for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

load_dotenv()
TARGET_REPO_DIR = Path(os.getenv("TARGET_REPO_DIR", ".")).resolve()
MAX_PATCH_ATTEMPTS = 3

# ── Static prompt prefixes (placed first for Gemini implicit caching) ─────────

_PARSE_PREFIX = """You are an expert incident parser for a TypeScript + Vite + React web application.
Extract the normalized error_type, error_message, suspected relative file paths, and 1 to 3 concise
semantic search queries for Code RAG."""

_CLASSIFY_PREFIX = """You are a senior staff engineer triaging an incident for a TypeScript + Vite + React app.
Classify the incident into exactly one category:
- "code_bug": reproducible defect or missing runtime/type guard in the repository's source code.
- "config_error": invalid/missing API key, environment variable, or deployment configuration (e.g. 401 API_KEY_INVALID).
- "external_outage": upstream third-party service downtime, network outage, or rate-limit outside our code.
- "user_error": invalid user input or misuse not caused by a bug.

Set needs_more_context=True ONLY if you genuinely need another retrieval hop to decide or locate the exact file."""

_PATCH_PREFIX = """You are a senior TypeScript engineer fixing a verified code_bug in a Vite + React project.
Return a PatchProposal with:
1. root_cause: concise explanation of the bug.
2. repro_test_file & repro_test_code: a self-contained Vitest test (importing from 'vitest') that asserts the EXPECTED FIXED behavior (e.g. `expect(fn(undefined)).toBe('')`), NOT `toThrow()` — so it FAILS on the unpatched code and PASSES after your edits. Do NOT use external network calls in tests.
3. edits: minimal surgical FileEdit(s):
   - When modifying an EXISTING file, provide `search_block` (exact verbatim lines copied from the file, with 2-3 surrounding lines if needed to be unique) and `replace_block`. Leave `updated_content` empty.
   - Only provide `updated_content` when creating a BRAND-NEW file that does not exist yet.
Rules:
- NEVER use @ts-ignore, @ts-nocheck, ': any', 'as any', or empty catch {} blocks.
- NEVER modify .git/, package-lock.json, or .env* files.
- If your repro test imports a helper from a module, ensure that helper is exported (e.g. `export const ...`) in your edit.
- If your repro test passes `undefined` or `null` to a function, widen the function's parameter type (e.g. `text?: string | null`) instead of using `as any` in the test.
- Keep edits minimal (1-2 files when possible). If >2 files or >120 changed lines are needed, set is_multi_file_fix=True with a clear multi_file_justification."""


# ── Helper ───────────────────────────────────────────────────────────────────

def get_repo_tree(repo_dir: Path) -> str:
    """Return sorted relative POSIX file paths in `repo_dir` (excluding .git/node_modules)."""
    skip = {".git", "node_modules", ".venv", "dist", "build"}
    paths: list[str] = []
    for dirpath, dirnames, filenames in os.walk(repo_dir):
        dirnames[:] = sorted(d for d in dirnames if d not in skip)
        for fname in sorted(filenames):
            p = Path(dirpath) / fname
            paths.append(p.relative_to(repo_dir).as_posix())
    return "\n".join(paths)


_SHARED_ROLE_PREFIX = """You are PatchPilot, a senior staff TypeScript + React engineer triaging and fixing production incidents.
Work strictly from the repository file tree and retrieved code context below.
Rules for code fixes:
- Use surgical `search_block` / `replace_block` edits with exact verbatim lines from the file (only use `updated_content` for brand-new files).
- NEVER use @ts-ignore, @ts-nocheck, @ts-expect-error, ': any', 'as any', or empty catch {} blocks.
- NEVER modify .git/, package-lock.json, or .env* files.
- If a repro test imports a helper from a module, ensure that helper is exported (e.g. `export const ...`).
- If a repro test passes `undefined` or `null` to a function, widen the parameter type (e.g. `text?: string | null`) instead of casting `as any`.
- Keep edits minimal (1-2 files when possible). If >2 files or >120 changed lines are needed, set is_multi_file_fix=True with a clear multi_file_justification."""


def _build_shared_system_instruction(retrieved_context: str) -> str:
    """Build an identical >1,024-token static prefix shared across classify and patch retries."""
    return (
        f"{_SHARED_ROLE_PREFIX}\n\n"
        f"REPO FILE TREE (use exact relative paths for imports):\n{get_repo_tree(TARGET_REPO_DIR)}\n\n"
        f"RETRIEVED CODE CONTEXT:\n{retrieved_context or '(none)'}"
    )


def _merge_line_windows(ranges: list[tuple[int, int]], total_lines: int) -> list[tuple[int, int]]:
    if not ranges:
        return []
    sorted_r = sorted(ranges)
    merged: list[tuple[int, int]] = [sorted_r[0]]
    for start, end in sorted_r[1:]:
        prev_s, prev_e = merged[-1]
        if start <= prev_e + 1:
            merged[-1] = (prev_s, max(prev_e, end))
        else:
            merged.append((start, end))
    return [(max(1, s), min(total_lines, e)) for s, e in merged]


def _read_existing_files(paths: list[str], retrieved_context: str = "") -> str:
    blocks: list[str] = []
    seen: set[str] = set()
    for rel in paths:
        norm = rel.replace("\\", "/").strip()
        if not norm or norm in seen:
            continue
        seen.add(norm)
        p = (TARGET_REPO_DIR / norm).resolve()
        try:
            p.relative_to(TARGET_REPO_DIR)
        except ValueError:
            continue
        if not p.is_file() or p.stat().st_size > 150_000:
            continue
        lines = p.read_text(encoding="utf-8", errors="replace").splitlines()
        total = len(lines)
        if total <= 250:
            blocks.append(f"=== FULL FILE: {norm} ===\n" + "\n".join(lines))
            continue

        # Large file (>250 lines): include top imports (1-45) + +-120 line windows around matched chunks
        windows: list[tuple[int, int]] = [(1, min(45, total))]
        pattern = re.compile(rf"--- {re.escape(norm)}:(\d+)-(\d+) ---")
        matched = pattern.findall(retrieved_context)
        if matched:
            for s_str, e_str in matched:
                windows.append((int(s_str) - 120, int(e_str) + 120))
        else:
            windows.append((max(1, total - 200), total))

        merged = _merge_line_windows(windows, total)
        sliced_parts = [f"// [lines {s}-{e} of {total}]\n" + "\n".join(lines[s - 1 : e]) for s, e in merged]
        blocks.append(f"=== SLICED FILE ({total} lines): {norm} ===\n" + "\n...\n".join(sliced_parts))
    return "\n\n".join(blocks)


def _build_unified_diffs(proposal: PatchProposal) -> str:
    resolved_map, err = apply_file_edits(TARGET_REPO_DIR, proposal.edits, dry_run=True)
    if err:
        return f"(diff unavailable: {err})"
    diffs: list[str] = []
    for rel_path, new_content in resolved_map.items():
        target = TARGET_REPO_DIR / rel_path
        old_lines = (
            target.read_text(encoding="utf-8", errors="replace").splitlines(keepends=True)
            if target.is_file()
            else []
        )
        new_lines = new_content.splitlines(keepends=True)
        diff = "".join(
            difflib.unified_diff(
                old_lines,
                new_lines,
                fromfile=f"a/{rel_path}",
                tofile=f"b/{rel_path}",
            )
        )
        diffs.append(diff or f"(new/unchanged file: {rel_path})")
    return "\n".join(diffs)


# ── Graph Nodes ──────────────────────────────────────────────────────────────

async def parse_incident(state: TriageState) -> dict[str, Any]:
    parsed, usage = await call_gemini_structured_async(
        _PARSE_PREFIX,
        f"INCIDENT:\n{state['incident_raw']}",
        ParsedIncident,
    )
    trace = list(state.get("trace_log", []))
    trace.append(f"parse_incident -> type={parsed.error_type}, files={parsed.suspected_files}")
    return {
        "parsed": parsed,
        "trace_log": trace,
        "total_prompt_tokens": state.get("total_prompt_tokens", 0) + usage["prompt_tokens"],
        "total_cached_tokens": state.get("total_cached_tokens", 0) + usage["cached_tokens"],
        "total_output_tokens": state.get("total_output_tokens", 0) + usage["output_tokens"],
    }


async def retrieve_code(state: TriageState) -> dict[str, Any]:
    parsed = state["parsed"]
    decision = state.get("decision")
    attempts = state.get("retrieval_attempts", 0)
    seen = set(state.get("seen_chunk_ids", set()))
    past_queries = list(state.get("past_queries", []))

    if attempts == 0 and parsed is not None:
        queries = [q for q in parsed.search_queries if q not in past_queries]
        follow_files = list(parsed.suspected_files)
    elif decision is not None:
        q = decision.follow_up_query.strip()
        queries = [q] if q and q not in past_queries else []
        follow_files = list(decision.follow_up_files)
    else:
        queries, follow_files = [], []

    new_context, executed, added_count = await retrieve_code_context(
        queries=queries,
        follow_up_files=follow_files,
        seen_chunk_ids=seen,
        retrieval_attempts=attempts,
    )

    combined_context = state.get("retrieved_context", "")
    if new_context:
        combined_context = f"{combined_context}\n\n{new_context}".strip()

    past_queries.extend(executed)
    new_attempts = attempts + 1
    trace = list(state.get("trace_log", []))
    trace.append(
        f"retrieve_code (hop {new_attempts}/{MAX_RETRIEVALS}) -> "
        f"queries={executed}, added_chunks={added_count}"
    )
    return {
        "retrieved_context": combined_context,
        "seen_chunk_ids": seen,
        "past_queries": past_queries,
        "retrieval_attempts": new_attempts,
        "trace_log": trace,
    }


async def classify_incident(state: TriageState) -> dict[str, Any]:
    parsed = state["parsed"]
    shared_sys = _build_shared_system_instruction(state.get("retrieved_context", ""))
    dynamic = (
        f"INCIDENT:\n{state['incident_raw']}\n\n"
        f"PARSED:\n{parsed.model_dump_json() if parsed else '{}'}\n\n"
        f"RETRIEVAL ATTEMPTS SO FAR: {state.get('retrieval_attempts', 0)}/{MAX_RETRIEVALS}"
    )
    decision, usage = await call_gemini_structured_async(
        _CLASSIFY_PREFIX,
        dynamic,
        TriageDecision,
        system_instruction=shared_sys,
    )
    trace = list(state.get("trace_log", []))
    trace.append(
        f"classify_incident -> category={decision.category} "
        f"(conf={decision.confidence:.2f}, more_ctx={decision.needs_more_context})"
    )
    return {
        "decision": decision,
        "trace_log": trace,
        "total_prompt_tokens": state.get("total_prompt_tokens", 0) + usage["prompt_tokens"],
        "total_cached_tokens": state.get("total_cached_tokens", 0) + usage["cached_tokens"],
        "total_output_tokens": state.get("total_output_tokens", 0) + usage["output_tokens"],
    }


async def generate_patch(state: TriageState) -> dict[str, Any]:
    parsed = state["parsed"]
    decision = state["decision"]
    retrieved = state.get("retrieved_context", "")
    shared_sys = _build_shared_system_instruction(retrieved)

    target_files: list[str] = []
    if parsed:
        target_files.extend(parsed.suspected_files)
    if decision:
        target_files.extend(decision.follow_up_files)
    full_files_ctx = _read_existing_files(target_files, retrieved)

    feedback = state.get("last_error", "").strip()
    feedback_section = f"\n\nPREVIOUS ATTEMPT FAILED — FIX THIS:\n{feedback}" if feedback else ""

    dynamic = (
        f"TARGET FILE WINDOW(S) ON DISK:\n{full_files_ctx or '(none)'}\n\n"
        f"INCIDENT:\n{state['incident_raw']}\n\n"
        f"TRIAGE REASONING:\n{decision.reasoning if decision else ''}"
        f"{feedback_section}"
    )
    proposal, usage = await call_gemini_structured_async(
        _PATCH_PREFIX,
        dynamic,
        PatchProposal,
        system_instruction=shared_sys,
    )
    attempts = state.get("patch_attempts", 0) + 1
    trace = list(state.get("trace_log", []))
    trace.append(
        f"generate_patch (attempt {attempts}/{MAX_PATCH_ATTEMPTS}) -> "
        f"edits={[e.file_path for e in proposal.edits]}, test={proposal.repro_test_file}"
    )
    return {
        "proposal": proposal,
        "patch_attempts": attempts,
        "trace_log": trace,
        "total_prompt_tokens": state.get("total_prompt_tokens", 0) + usage["prompt_tokens"],
        "total_cached_tokens": state.get("total_cached_tokens", 0) + usage["cached_tokens"],
        "total_output_tokens": state.get("total_output_tokens", 0) + usage["output_tokens"],
    }


async def validate_and_test(state: TriageState) -> dict[str, Any]:
    proposal = state["proposal"]
    trace = list(state.get("trace_log", []))
    assert proposal is not None

    status, reason = run_guardrails(TARGET_REPO_DIR, proposal)
    if status == "escalate":
        trace.append(f"validate_and_test -> GUARDRAIL ESCALATE: {reason}")
        return {
            "sandbox_stage": "escalated",
            "last_error": reason,
            "final_status": "needs_human_review",
            "trace_log": trace,
        }
    if status == "retry":
        trace.append(f"validate_and_test -> GUARDRAIL REJECT: {reason}")
        return {
            "sandbox_stage": "guardrail_rejected",
            "last_error": reason,
            "trace_log": trace,
        }

    passed, stage, output = await asyncio.to_thread(
        verify_tdd_patch,
        TARGET_REPO_DIR,
        proposal.repro_test_file,
        proposal.repro_test_code,
        proposal.edits,
    )
    if passed:
        trace.append("validate_and_test -> DOCKER TDD PASSED (Phase A failed, Phase B passed)")
        return {
            "sandbox_stage": "passed",
            "last_error": "",
            "final_status": "pr_ready",
            "trace_log": trace,
        }

    trace.append(f"validate_and_test -> DOCKER FAILED at {stage}")
    return {
        "sandbox_stage": stage,
        "last_error": f"[{stage}] {output[:3000]}",
        "trace_log": trace,
    }


async def emit_pr_ready_summary(state: TriageState) -> dict[str, Any]:
    trace = list(state.get("trace_log", []))
    trace.append("emit_pr_ready_summary -> DONE (pr_ready)")
    return {"final_status": "pr_ready", "trace_log": trace}


async def emit_ops_report(state: TriageState) -> dict[str, Any]:
    decision = state["decision"]
    cat = decision.category if decision else "non_code"
    trace = list(state.get("trace_log", []))
    trace.append(f"emit_ops_report -> DONE ({cat}, 0 code edits)")
    return {"final_status": f"ops_report:{cat}", "trace_log": trace}


async def emit_human_escalation(state: TriageState) -> dict[str, Any]:
    trace = list(state.get("trace_log", []))
    trace.append("emit_human_escalation -> DONE (needs_human_review)")
    return {"final_status": "needs_human_review", "trace_log": trace}


# ── Conditional Routers ──────────────────────────────────────────────────────

def _route_after_classify(state: TriageState) -> str:
    decision = state["decision"]
    if (
        decision is not None
        and decision.needs_more_context
        and state.get("retrieval_attempts", 0) < MAX_RETRIEVALS
    ):
        return "retrieve_code"
    if decision is not None and decision.category != "code_bug":
        return "emit_ops_report"
    return "generate_patch"


def _route_after_validate(state: TriageState) -> str:
    if state.get("final_status") == "pr_ready":
        return "emit_pr_ready_summary"
    if state.get("final_status") == "needs_human_review":
        return "emit_human_escalation"
    if state.get("patch_attempts", 0) < MAX_PATCH_ATTEMPTS:
        return "generate_patch"
    return "emit_human_escalation"


def build_triage_graph():
    builder = StateGraph(TriageState)
    builder.add_node("parse_incident", parse_incident)
    builder.add_node("retrieve_code", retrieve_code)
    builder.add_node("classify_incident", classify_incident)
    builder.add_node("generate_patch", generate_patch)
    builder.add_node("validate_and_test", validate_and_test)
    builder.add_node("emit_pr_ready_summary", emit_pr_ready_summary)
    builder.add_node("emit_ops_report", emit_ops_report)
    builder.add_node("emit_human_escalation", emit_human_escalation)

    builder.add_edge(START, "parse_incident")
    builder.add_edge("parse_incident", "retrieve_code")
    builder.add_edge("retrieve_code", "classify_incident")
    builder.add_conditional_edges(
        "classify_incident",
        _route_after_classify,
        {
            "retrieve_code": "retrieve_code",
            "emit_ops_report": "emit_ops_report",
            "generate_patch": "generate_patch",
        },
    )
    builder.add_edge("generate_patch", "validate_and_test")
    builder.add_conditional_edges(
        "validate_and_test",
        _route_after_validate,
        {
            "emit_pr_ready_summary": "emit_pr_ready_summary",
            "generate_patch": "generate_patch",
            "emit_human_escalation": "emit_human_escalation",
        },
    )
    builder.add_edge("emit_pr_ready_summary", END)
    builder.add_edge("emit_ops_report", END)
    builder.add_edge("emit_human_escalation", END)
    return builder.compile()


async def run_triage(incident_text: str) -> TriageState:
    app = build_triage_graph()
    initial: TriageState = {
        "incident_raw": incident_text,
        "parsed": None,
        "past_queries": [],
        "seen_chunk_ids": set(),
        "retrieved_context": "",
        "retrieval_attempts": 0,
        "decision": None,
        "proposal": None,
        "sandbox_stage": "",
        "last_error": "",
        "patch_attempts": 0,
        "final_status": "",
        "trace_log": [],
        "total_prompt_tokens": 0,
        "total_cached_tokens": 0,
        "total_output_tokens": 0,
        "published_url": "",
    }
    return await app.ainvoke(initial)


def format_report(state: TriageState) -> str:
    lines = [
        "=== TRIAGE REPORT ===",
        f"Status: {state.get('final_status')}",
    ]
    decision = state.get("decision")
    if decision:
        lines.append(f"Category: {decision.category} (confidence={decision.confidence:.2f})")
        lines.append(f"Reasoning: {decision.reasoning}")
    proposal = state.get("proposal")
    if proposal:
        lines.append(f"Root Cause: {proposal.root_cause}")
        lines.append(f"Repro Test: {proposal.repro_test_file}")
        lines.append(f"Sandbox Stage: {state.get('sandbox_stage')}")
        lines.append("\n--- DIFF ---")
        lines.append(_build_unified_diffs(proposal))
    if state.get("last_error"):
        lines.append(f"\nLast Error:\n{state['last_error']}")

    p_tok = state.get("total_prompt_tokens", 0)
    c_tok = state.get("total_cached_tokens", 0)
    o_tok = state.get("total_output_tokens", 0)
    pct = (c_tok / p_tok * 100.0) if p_tok > 0 else 0.0
    lines.append("\n--- TOKEN & CACHE SUMMARY ---")
    lines.append(f"Prompt: {p_tok} | Cached: {c_tok} ({pct:.1f}%) | Output: {o_tok}")

    if state.get("published_url"):
        lines.append(f"\nPublished: {state['published_url']}")

    lines.append("\n--- TRACE LOG ---")
    for step in state.get("trace_log", []):
        lines.append(f"  * {step}")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the LangGraph autonomous bug-triage engine.")
    parser.add_argument("incident", help="Incident error log or description")
    parser.add_argument(
        "--publish",
        action="store_true",
        help="Open a GitHub Draft PR (for pr_ready) or Ops Issue (for ops_report)",
    )
    args = parser.parse_args()

    result = asyncio.run(run_triage(args.incident))
    proposal = result.get("proposal")
    diff_text = _build_unified_diffs(proposal) if proposal else ""
    pub_out = publish_triage_result(result, diff_text=diff_text, publish=args.publish)
    if pub_out:
        result["published_url"] = pub_out
    print(format_report(result))


if __name__ == "__main__":
    main()
