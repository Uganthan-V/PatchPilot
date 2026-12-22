"""Golden agent grading runner for PatchPilot (live Gemini + Code RAG + Docker)."""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path

import pytest

from graph import run_triage

GOLDEN_PATH = Path(__file__).resolve().parent / "golden_cases.json"


def _grade_cases() -> tuple[list[dict], str]:
    cases = json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))
    rows: list[dict] = []

    for case in cases:
        state = asyncio.run(run_triage(case["incident"]))
        decision = state.get("decision")
        actual_cat = decision.category if decision else "unknown"
        routing_ok = actual_cat == case["expected_category"]
        f2p_ok = (state.get("final_status") == "pr_ready") if case["expect_pr_ready"] else (
            state.get("patch_attempts", 0) == 0
        )
        p_tok = state.get("total_prompt_tokens", 0)
        c_tok = state.get("total_cached_tokens", 0)
        cache_pct = (c_tok / p_tok * 100.0) if p_tok > 0 else 0.0

        rows.append(
            {
                "id": case["id"],
                "expected": case["expected_category"],
                "actual": actual_cat,
                "routing_ok": routing_ok,
                "f2p_ok": f2p_ok,
                "retries": state.get("patch_attempts", 0),
                "cache_pct": cache_pct,
                "status": state.get("final_status", ""),
            }
        )

    total = len(rows) or 1
    routing_acc = sum(1 for r in rows if r["routing_ok"]) / total * 100.0
    f2p_cases = [r for r in rows if r["status"] == "pr_ready" or r["expected"] == "code_bug"]
    f2p_rate = (
        sum(1 for r in f2p_cases if r["f2p_ok"]) / len(f2p_cases) * 100.0 if f2p_cases else 100.0
    )
    avg_retries = sum(r["retries"] for r in rows) / total
    avg_cache = sum(r["cache_pct"] for r in rows) / total

    lines = [
        "## PatchPilot Golden Eval Scorecard",
        "",
        f"- **Routing Accuracy:** {routing_acc:.1f}%",
        f"- **Fail-to-Pass Reproduction:** {f2p_rate:.1f}%",
        f"- **Avg Retries:** {avg_retries:.2f}",
        f"- **LLM Cache Hit %:** {avg_cache:.1f}%",
        "",
        "| Case | Expected | Actual | Routing | TDD / No-Edit | Retries | Cache % | Status |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        lines.append(
            f"| `{r['id']}` | `{r['expected']}` | `{r['actual']}` | "
            f"{'PASS' if r['routing_ok'] else 'FAIL'} | {'PASS' if r['f2p_ok'] else 'FAIL'} | "
            f"{r['retries']} | {r['cache_pct']:.1f}% | `{r['status']}` |"
        )
    return rows, "\n".join(lines)


@pytest.mark.live_eval
def test_golden_eval_suite() -> None:
    rows, markdown = _grade_cases()
    print("\n" + markdown)
    assert all(r["routing_ok"] for r in rows)


def main() -> None:
    _rows, markdown = _grade_cases()
    print(markdown)
    summary_path = os.getenv("GITHUB_STEP_SUMMARY")
    if summary_path:
        with open(summary_path, "a", encoding="utf-8") as fh:
            fh.write(markdown + "\n")


if __name__ == "__main__":
    main()
