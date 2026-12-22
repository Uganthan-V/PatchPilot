"""Code RAG MCP client wrapper and Gemini structured-output helper."""

from __future__ import annotations

import asyncio
import os
import time
from typing import TypeVar

from dotenv import load_dotenv
from fastmcp import Client
from google import genai
from google.genai import types
from pydantic import BaseModel

load_dotenv()

MCP_URL = os.getenv("CODE_RAG_MCP_URL", "http://127.0.0.1:8765/mcp")
CODE_RAG_REPO = os.getenv("CODE_RAG_REPO", "Built_site")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
MAX_RETRIEVALS = 2

TModel = TypeVar("TModel", bound=BaseModel)


def _format_dedup_chunks(
    chunks: list[dict],
    seen_chunk_ids: set[str],
) -> tuple[str, int]:
    """Format unseen chunks and update seen_chunk_ids in place."""
    lines: list[str] = []
    added = 0
    for c in chunks:
        cid = f"{c['file_path']}:{c.get('chunk_index', c.get('start_line', 0))}"
        if cid in seen_chunk_ids:
            continue
        seen_chunk_ids.add(cid)
        added += 1
        lines.append(
            f"--- {c['file_path']}:{c['start_line']}-{c['end_line']} ---\n{c['code']}"
        )
    return "\n\n".join(lines), added


async def retrieve_code_context(
    queries: list[str],
    follow_up_files: list[str],
    seen_chunk_ids: set[str],
    retrieval_attempts: int,
    *,
    mcp_url: str = MCP_URL,
    repo: str = CODE_RAG_REPO,
    limit: int = 4,
) -> tuple[str, list[str], int]:
    """Fetch deduplicated code chunks from Code RAG with a max_retrievals circuit breaker."""
    if retrieval_attempts >= MAX_RETRIEVALS:
        return "", [], 0

    sections: list[str] = []
    executed_queries: list[str] = []
    total_added = 0

    async with Client(mcp_url) as mcp:
        # Hop 2+: fetch full chunks for explicit follow-up files first
        for fpath in follow_up_files:
            res = await mcp.call_tool(
                "get_file_chunks",
                {"file_path": fpath, "repo": repo},
            )
            formatted, added = _format_dedup_chunks(res.data or [], seen_chunk_ids)
            if formatted:
                sections.append(formatted)
                total_added += added

        for q in queries:
            q_clean = q.strip()
            if not q_clean:
                continue
            res = await mcp.call_tool(
                "search_code",
                {"query": q_clean, "repo": repo, "limit": limit},
            )
            executed_queries.append(q_clean)
            formatted, added = _format_dedup_chunks(res.data or [], seen_chunk_ids)
            if formatted:
                sections.append(formatted)
                total_added += added

    return "\n\n".join(sections), executed_queries, total_added


def _extract_usage(response: object) -> dict[str, int]:
    meta = getattr(response, "usage_metadata", None)
    prompt = int(getattr(meta, "prompt_token_count", 0) or 0)
    cached = int(getattr(meta, "cached_content_token_count", 0) or 0)
    output = int(getattr(meta, "candidates_token_count", 0) or 0)
    pct = (cached / prompt * 100.0) if prompt > 0 else 0.0
    print(f"[LLM Cache] prompt={prompt} | cached={cached} ({pct:.1f}%) | out={output}", flush=True)
    return {"prompt_tokens": prompt, "cached_tokens": cached, "output_tokens": output}


def call_gemini_structured(
    system_prefix: str,
    dynamic_content: str,
    response_schema: type[TModel],
    *,
    model: str = GEMINI_MODEL,
    temperature: float = 0.1,
    max_retries: int = 4,
) -> tuple[TModel, dict[str, int]]:
    """Call Gemini with prefix-first prompt layout, cache telemetry, and 429/503 backoff."""
    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    prompt = f"{system_prefix.strip()}\n\n{dynamic_content.strip()}"

    delay = 2.0
    last_exc: Exception | None = None
    for attempt in range(max_retries):
        try:
            response = client.models.generate_content(
                model=model,
                contents=prompt,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    response_schema=response_schema,
                    temperature=temperature,
                ),
            )
            usage = _extract_usage(response)
            return response_schema.model_validate_json(response.text), usage
        except Exception as exc:
            last_exc = exc
            msg = str(exc).upper()
            if (
                "429" in msg
                or "RESOURCE_EXHAUSTED" in msg
                or "503" in msg
                or "UNAVAILABLE" in msg
            ) and attempt < max_retries - 1:
                time.sleep(delay)
                delay *= 2
                continue
            raise
    raise RuntimeError(f"Gemini call failed after {max_retries} attempts: {last_exc}")


async def call_gemini_structured_async(
    system_prefix: str,
    dynamic_content: str,
    response_schema: type[TModel],
    *,
    model: str = GEMINI_MODEL,
    temperature: float = 0.1,
) -> tuple[TModel, dict[str, int]]:
    return await asyncio.to_thread(
        call_gemini_structured,
        system_prefix,
        dynamic_content,
        response_schema,
        model=model,
        temperature=temperature,
    )
