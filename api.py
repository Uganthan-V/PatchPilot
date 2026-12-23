"""FastAPI SSE backend for the PatchPilot live demo dashboard."""

from __future__ import annotations

import asyncio
import json
import re
import time
import uuid
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import docker
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from fastmcp import Client
from pydantic import BaseModel, Field

from github_publisher import publish_triage_result
from graph import _build_unified_diffs, build_triage_graph, format_report
from schemas import TriageState
from tools import MCP_URL

GOLDEN_CASES_PATH = Path(__file__).resolve().parent / "evals" / "golden_cases.json"

_PRESET_META: dict[str, dict[str, str]] = {
    "code_bug_extract_clean_content": {
        "title": "TypeError: Cannot read 'trim' on undefined Gemini response",
        "description": "Triggers a TypeError in services/geminiService.ts when extractCleanContent receives undefined/empty text.",
        "badge": "Code Bug -> TDD Patch",
    },
    "code_bug_parse_code_empty": {
        "title": "Empty Markdown Code Fence Crash",
        "description": "Tests utils/parseCode.ts handling when markdown input is undefined or empty.",
        "badge": "Code Bug -> TDD Patch",
    },
    "ops_config_invalid_api_key": {
        "title": "401 Invalid VITE_GEMINI_API_KEY (Non-Code Ops Test)",
        "description": "Simulates an invalid API key; should route to Ops Report with 0 code edits.",
        "badge": "Config Error -> Ops Report",
    },
    "ops_external_outage_503": {
        "title": "503 Upstream Gemini Outage",
        "description": "Simulates an upstream 503 timeout; should route to Ops Report without touching code.",
        "badge": "External Outage -> Ops Report",
    },
}

app = FastAPI(title="PatchPilot Live Triage API", version="0.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

_RUN_QUEUES: dict[str, asyncio.Queue[dict[str, Any] | None]] = {}
_COMPLETED_RUNS: dict[str, tuple[TriageState, str]] = {}

_CHUNK_HEADER_RE = re.compile(r"^---\s+(.+?):(\d+)-(\d+)\s+---$", re.MULTILINE)


def _parse_retrieved_chunks(retrieved_context: str) -> list[dict[str, Any]]:
    chunks: list[dict[str, Any]] = []
    matches = list(_CHUNK_HEADER_RE.finditer(retrieved_context or ""))
    for idx, match in enumerate(matches):
        start_pos = match.end()
        end_pos = matches[idx + 1].start() if idx + 1 < len(matches) else len(retrieved_context)
        snippet = retrieved_context[start_pos:end_pos].strip()
        preview = "\n".join(snippet.splitlines()[:4])
        chunks.append(
            {
                "file_path": match.group(1),
                "start_line": int(match.group(2)),
                "end_line": int(match.group(3)),
                "preview": preview,
            }
        )
    return chunks


class TriageRequest(BaseModel):
    incident_text: str = Field(..., min_length=3, max_length=20000)
    publish: bool = Field(default=False)


async def _check_mcp_health() -> bool:
    try:
        async with asyncio.timeout(2.5):
            async with Client(MCP_URL) as client:
                await client.list_tools()
                return True
    except Exception:  # noqa: BLE001
        return False


def _check_docker_health() -> bool:
    try:
        docker.from_env().ping()
        return True
    except Exception:  # noqa: BLE001
        return False


@app.get("/api/health")
async def health() -> dict[str, Any]:
    mcp_ok, docker_ok = await asyncio.gather(
        _check_mcp_health(),
        asyncio.to_thread(_check_docker_health),
    )
    return {
        "status": "ok",
        "fastapi": True,
        "code_rag_mcp": mcp_ok,
        "docker": docker_ok,
        "mcp_url": MCP_URL,
    }


@app.get("/api/presets")
async def get_presets() -> list[dict[str, Any]]:
    raw_cases = json.loads(GOLDEN_CASES_PATH.read_text(encoding="utf-8"))
    presets: list[dict[str, Any]] = []
    for case in raw_cases:
        cid = case["id"]
        meta = _PRESET_META.get(
            cid,
            {
                "title": cid,
                "description": case["incident"][:120],
                "badge": case["expected_category"],
            },
        )
        presets.append(
            {
                "id": cid,
                "title": meta["title"],
                "description": meta["description"],
                "badge": meta["badge"],
                "expected_category": case["expected_category"],
                "incident_text": case["incident"],
            }
        )
    return presets


async def _run_triage_stream(run_id: str, incident_text: str, publish: bool) -> None:
    queue = _RUN_QUEUES[run_id]
    compiled = build_triage_graph()
    state: TriageState = {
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
    try:
        t_prev = time.perf_counter()
        await queue.put({"type": "node_start", "run_id": run_id, "node": "parse_incident"})
        async for chunk in compiled.astream(state, stream_mode="updates"):
            for node_name, update in chunk.items():
                now = time.perf_counter()
                node_duration = round(now - t_prev, 2)
                t_prev = now
                if isinstance(update, dict):
                    state.update(update)  # type: ignore[typeddict-item]
                await queue.put(
                    {
                        "type": "node_update",
                        "run_id": run_id,
                        "node": node_name,
                        "node_duration_sec": node_duration,
                        "trace_log": state.get("trace_log", []),
                        "patch_attempts": state.get("patch_attempts", 0),
                        "total_prompt_tokens": state.get("total_prompt_tokens", 0),
                        "total_cached_tokens": state.get("total_cached_tokens", 0),
                        "total_output_tokens": state.get("total_output_tokens", 0),
                        "sandbox_stage": state.get("sandbox_stage", ""),
                    }
                )

        proposal = state.get("proposal")
        unified_diff = _build_unified_diffs(proposal) if proposal else ""
        _COMPLETED_RUNS[run_id] = (dict(state), unified_diff)  # type: ignore[arg-type]
        pub_out = await asyncio.to_thread(
            publish_triage_result,
            state,
            diff_text=unified_diff,
            publish=publish,
        )
        if pub_out:
            state["published_url"] = pub_out

        decision = state.get("decision")
        github_url = pub_out if pub_out.startswith("http") else ""
        await queue.put(
            {
                "type": "complete",
                "run_id": run_id,
                "status": state.get("final_status", ""),
                "category": decision.category if decision else "",
                "reasoning": decision.reasoning if decision else "",
                "root_cause": proposal.root_cause if proposal else "",
                "repro_test_file": proposal.repro_test_file if proposal else "",
                "unified_diff": unified_diff,
                "github_url": github_url,
                "publish_note": pub_out,
                "report_text": format_report(state),
                "patch_attempts": state.get("patch_attempts", 0),
                "sandbox_stage": state.get("sandbox_stage", ""),
                "retrieved_chunks": _parse_retrieved_chunks(state.get("retrieved_context", "")),
                "total_prompt_tokens": state.get("total_prompt_tokens", 0),
                "total_cached_tokens": state.get("total_cached_tokens", 0),
                "total_output_tokens": state.get("total_output_tokens", 0),
                "trace_log": state.get("trace_log", []),
            }
        )
    except Exception as exc:  # noqa: BLE001
        await queue.put({"type": "error", "run_id": run_id, "detail": str(exc)})
    finally:
        await queue.put(None)


@app.post("/api/triage")
async def start_triage(req: TriageRequest) -> dict[str, str]:
    run_id = uuid.uuid4().hex[:12]
    _RUN_QUEUES[run_id] = asyncio.Queue()
    asyncio.create_task(_run_triage_stream(run_id, req.incident_text, req.publish))
    return {"run_id": run_id}


@app.get("/api/stream/{run_id}")
async def stream_triage(run_id: str) -> StreamingResponse:
    queue = _RUN_QUEUES.get(run_id)
    if queue is None:
        raise HTTPException(status_code=404, detail="Unknown run_id")

    async def event_generator() -> AsyncIterator[str]:
        try:
            while True:
                event = await queue.get()
                if event is None:
                    break
                yield f"data: {json.dumps(event)}\n\n"
        finally:
            _RUN_QUEUES.pop(run_id, None)

    return StreamingResponse(event_generator(), media_type="text/event-stream")


@app.post("/api/publish/{run_id}")
async def publish_run(run_id: str) -> dict[str, str]:
    completed = _COMPLETED_RUNS.get(run_id)
    if completed is None:
        raise HTTPException(status_code=404, detail="Completed run_id not found")
    state, unified_diff = completed
    status = state.get("final_status", "")
    if status != "pr_ready" and not status.startswith("ops_report:"):
        raise HTTPException(status_code=400, detail=f"Run status '{status}' is not publishable")

    pub_out = await asyncio.to_thread(
        publish_triage_result,
        state,
        diff_text=unified_diff,
        publish=True,
    )
    if pub_out:
        state["published_url"] = pub_out
    github_url = pub_out if pub_out.startswith("http") else ""
    return {
        "run_id": run_id,
        "github_url": github_url,
        "publish_note": pub_out,
    }
