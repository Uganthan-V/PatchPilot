"""Code RAG MCP client wrapper and Gemini structured-output helper."""

from __future__ import annotations

import asyncio
import hashlib
import os
import threading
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
MAX_CONTEXT_CHUNKS = 10

TModel = TypeVar("TModel", bound=BaseModel)

_CACHE_LOCK = threading.Lock()
# Key: sha256(model + system_instruction) -> (cached_content_name, expires_at_monotonic)
_EXPLICIT_CACHE_REGISTRY: dict[str, tuple[str, float]] = {}
_EXPLICIT_CACHE_TTL_SEC = 300
_MIN_EXPLICIT_CACHE_CHARS = 4096


def _format_dedup_chunks(
    chunks: list[dict],
    seen_chunk_ids: set[str],
    *,
    max_chunks: int = MAX_CONTEXT_CHUNKS,
) -> tuple[str, int]:
    """Format up to `max_chunks` unseen chunks and update seen_chunk_ids in place."""
    lines: list[str] = []
    added = 0
    for c in chunks:
        if added >= max_chunks:
            break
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
    max_chunks: int = MAX_CONTEXT_CHUNKS,
) -> tuple[str, list[str], int]:
    """Fetch up to `max_chunks` deduplicated code chunks from Code RAG."""
    if retrieval_attempts >= MAX_RETRIEVALS:
        return "", [], 0

    raw_candidates: list[dict] = []
    executed_queries: list[str] = []

    async with Client(mcp_url) as mcp:
        for q in queries:
            q_clean = q.strip()
            if not q_clean:
                continue
            res = await mcp.call_tool(
                "search_code",
                {"query": q_clean, "repo": repo, "limit": limit},
            )
            executed_queries.append(q_clean)
            raw_candidates.extend(res.data or [])

        # Sort semantic search hits by similarity descending before adding file chunks
        raw_candidates.sort(key=lambda c: float(c.get("similarity", 0.0)), reverse=True)

        for fpath in follow_up_files:
            if len(raw_candidates) >= max_chunks * 2:
                break
            res = await mcp.call_tool(
                "get_file_chunks",
                {"file_path": fpath, "repo": repo},
            )
            raw_candidates.extend(res.data or [])

    formatted, total_added = _format_dedup_chunks(
        raw_candidates,
        seen_chunk_ids,
        max_chunks=max_chunks,
    )
    return formatted, executed_queries, total_added


def _extract_usage(response: object) -> dict[str, int]:
    meta = getattr(response, "usage_metadata", None)
    prompt = int(getattr(meta, "prompt_token_count", 0) or 0)
    cached = int(getattr(meta, "cached_content_token_count", 0) or 0)
    output = int(getattr(meta, "candidates_token_count", 0) or 0)
    pct = (cached / prompt * 100.0) if prompt > 0 else 0.0
    print(f"[LLM Cache] prompt={prompt} | cached={cached} ({pct:.1f}%) | out={output}", flush=True)
    return {"prompt_tokens": prompt, "cached_tokens": cached, "output_tokens": output}


def _get_or_create_explicit_cache(
    client: genai.Client,
    model: str,
    system_instruction: str,
) -> str | None:
    """Create or reuse a Gemini explicit CachedContent for `system_instruction` (>= ~1024 tokens)."""
    if len(system_instruction) < _MIN_EXPLICIT_CACHE_CHARS:
        return None

    cache_key = hashlib.sha256(f"{model}|{system_instruction}".encode()).hexdigest()
    now = time.monotonic()
    with _CACHE_LOCK:
        entry = _EXPLICIT_CACHE_REGISTRY.get(cache_key)
        if entry is not None and now < entry[1] - 30.0:
            return entry[0]

    try:
        cached_obj = client.caches.create(
            model=model,
            config=types.CreateCachedContentConfig(
                system_instruction=system_instruction,
                contents=["Static repository context and system instructions."],
                ttl=f"{_EXPLICIT_CACHE_TTL_SEC}s",
            ),
        )
        cache_name = getattr(cached_obj, "name", None)
        if cache_name:
            with _CACHE_LOCK:
                _EXPLICIT_CACHE_REGISTRY[cache_key] = (
                    cache_name,
                    time.monotonic() + _EXPLICIT_CACHE_TTL_SEC,
                )
            return cache_name
    except Exception:  # noqa: BLE001
        return None
    return None


def call_gemini_structured(
    system_prefix: str,
    dynamic_content: str,
    response_schema: type[TModel],
    *,
    model: str = GEMINI_MODEL,
    temperature: float = 0.1,
    max_retries: int = 6,
    system_instruction: str | None = None,
) -> tuple[TModel, dict[str, int]]:
    """Call Gemini with explicit context caching, prefix-first layout, and 429/503 backoff."""
    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    contents = (
        f"{system_prefix.strip()}\n\n{dynamic_content.strip()}"
        if system_prefix.strip()
        else dynamic_content.strip()
    )

    cached_name = (
        _get_or_create_explicit_cache(client, model, system_instruction)
        if system_instruction
        else None
    )

    delay = 3.0
    last_exc: Exception | None = None
    for attempt in range(max_retries):
        try:
            config_kwargs: dict = {
                "response_mime_type": "application/json",
                "response_schema": response_schema,
                "temperature": temperature,
            }
            if cached_name:
                config_kwargs["cached_content"] = cached_name
            elif system_instruction is not None:
                config_kwargs["system_instruction"] = system_instruction
            response = client.models.generate_content(
                model=model,
                contents=contents,
                config=types.GenerateContentConfig(**config_kwargs),
            )
            usage = _extract_usage(response)
            return response_schema.model_validate_json(response.text), usage
        except Exception as exc:
            last_exc = exc
            msg = str(exc).upper()
            # If cached_content expired or is invalid, drop it and retry uncached
            if cached_name and ("CACHEDCONTENT" in msg or "NOT_FOUND" in msg or "EXPIRED" in msg):
                cached_name = None
                continue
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
    system_instruction: str | None = None,
) -> tuple[TModel, dict[str, int]]:
    return await asyncio.to_thread(
        call_gemini_structured,
        system_prefix,
        dynamic_content,
        response_schema,
        model=model,
        temperature=temperature,
        system_instruction=system_instruction,
    )
