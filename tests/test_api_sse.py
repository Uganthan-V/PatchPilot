"""Deterministic FastAPI & SSE stream tests ($0 LLM cost)."""

from __future__ import annotations

import json
from unittest.mock import AsyncMock, patch

from fastapi.testclient import TestClient

import api


class _FakeGraph:
    async def astream(self, _state, stream_mode="updates"):
        assert stream_mode == "updates"
        yield {
            "parse_incident": {
                "trace_log": ["parse_incident -> type=UnauthorizedError"],
                "total_prompt_tokens": 80,
                "total_cached_tokens": 0,
                "total_output_tokens": 25,
            }
        }
        yield {
            "classify_incident": {
                "final_status": "ops_report:config_error",
                "trace_log": [
                    "parse_incident -> type=UnauthorizedError",
                    "classify_incident -> category=config_error",
                ],
                "total_prompt_tokens": 3000,
                "total_cached_tokens": 1500,
                "total_output_tokens": 60,
            }
        }


def test_health_and_presets() -> None:
    with patch("api._check_mcp_health", new=AsyncMock(return_value=True)), \
         patch("api._check_docker_health", return_value=True):
        client = TestClient(api.app)
        h = client.get("/api/health")
        assert h.status_code == 200
        body = h.json()
        assert body["fastapi"] is True
        assert body["code_rag_mcp"] is True
        assert body["docker"] is True

        p = client.get("/api/presets")
        assert p.status_code == 200
        presets = p.json()
        assert len(presets) == 4
        assert any(item["expected_category"] == "code_bug" for item in presets)
        assert any(item["expected_category"] == "config_error" for item in presets)


def test_triage_sse_stream_end_to_end() -> None:
    with patch("api.build_triage_graph", return_value=_FakeGraph()), \
         patch("api.publish_triage_result", return_value="[dry-run] Would open Ops Issue"):
        client = TestClient(api.app)
        res = client.post(
            "/api/triage",
            json={"incident_text": "401 Unauthorized: API_KEY_INVALID", "publish": False},
        )
        assert res.status_code == 200
        run_id = res.json()["run_id"]

        events: list[dict] = []
        with client.stream("GET", f"/api/stream/{run_id}") as stream_resp:
            assert stream_resp.status_code == 200
            for line in stream_resp.iter_lines():
                if line.startswith("data: "):
                    events.append(json.loads(line[len("data: "):]))

    types = [e["type"] for e in events]
    assert types[0] == "node_start"
    assert "node_update" in types
    assert types[-1] == "complete"
    assert events[-1]["status"] == "ops_report:config_error"
    assert events[-1]["total_cached_tokens"] == 1500
    assert events[-1]["publish_note"].startswith("[dry-run]")


def test_stream_unknown_run_id_404() -> None:
    client = TestClient(api.app)
    resp = client.get("/api/stream/nonexistent-id")
    assert resp.status_code == 404


def test_parse_retrieved_chunks() -> None:
    raw = (
        "--- services/geminiService.ts:1280-1310 ---\n"
        "const extractCleanContent = (text: string): string => {\n"
        "  return text.trim();\n"
        "};\n"
        "--- utils/parseCode.ts:10-25 ---\n"
        "export function parseCode() {}"
    )
    chunks = api._parse_retrieved_chunks(raw)
    assert len(chunks) == 2
    assert chunks[0]["file_path"] == "services/geminiService.ts"
    assert chunks[0]["start_line"] == 1280
    assert chunks[0]["end_line"] == 1310
    assert "extractCleanContent" in chunks[0]["preview"]


def test_publish_run_endpoint_and_404() -> None:
    client = TestClient(api.app)
    missing = client.post("/api/publish/does-not-exist")
    assert missing.status_code == 404

    api._COMPLETED_RUNS["run123"] = (
        {"final_status": "pr_ready", "trace_log": []},  # type: ignore[typeddict-item]
        "--- a/foo.ts\n+++ b/foo.ts\n",
    )
    try:
        with patch(
            "api.publish_triage_result",
            return_value="https://github.com/Uganthan-V/Build_Site/pull/99",
        ):
            ok = client.post("/api/publish/run123")
            assert ok.status_code == 200
            data = ok.json()
            assert data["run_id"] == "run123"
            assert data["github_url"] == "https://github.com/Uganthan-V/Build_Site/pull/99"
    finally:
        api._COMPLETED_RUNS.pop("run123", None)
