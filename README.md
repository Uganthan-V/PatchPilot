# PatchPilot

Autonomous bug-triage and TDD patch verification engine built with **LangGraph**, **Gemini**, **Code RAG (MCP)**, deterministic **guardrails**, and an offline **Docker** sandbox.

## Architecture

1. **Incident Parsing (`parse_incident`)** — Extracts structured `error_type`, `error_message`, `suspected_files`, and semantic search queries (`ParsedIncident`).
2. **Code RAG Retrieval (`retrieve_code`)** — Queries the `code_rag` FastMCP server (`search_code` + `get_file_chunks`) with `seen_chunk_ids` deduplication and a `MAX_RETRIEVALS = 2` circuit breaker.
3. **Triage Classification Gate (`classify_incident`)** — Classifies into `code_bug`, `config_error`, `external_outage`, or `user_error`. Non-code incidents route straight to `emit_ops_report` (0 code edits, skipping Docker).
4. **Cyclical Reflexion Loop (`generate_patch` <-> `validate_and_test`)** — Produces surgical `search_block` / `replace_block` `FileEdit` proposals + a Vitest reproduction test, retrying up to `MAX_PATCH_ATTEMPTS = 3` on guardrail or sandbox failures before escalating to `needs_human_review`.
5. **Deterministic Guardrails (`guardrails.py`)** — Enforces path-traversal / protected-file blocks, anti-cheat checks (`@ts-ignore`, `@ts-nocheck`, `@ts-expect-error`, `: any`, `as any`, empty `catch {}`, deleted test assertions), and tiered diff limits (soft `>2` files / `>120` lines; hard `>5` files / `>300` lines).
6. **Offline 2-Phase TDD Docker Sandbox (`sandbox.py`)** — Mounts `node_modules` read-only (`network_mode="none"`):
   - **Phase A (before patch):** Writes `repro_test_file` and runs `vitest` — must **FAIL**.
   - **Phase B (after patch):** Applies surgical `FileEdit`s and runs `tsc --noEmit && vitest run` — must **PASS**.
7. **GitHub Publisher (`github_publisher.py`)** — With `--publish`, opens a **Draft PR** (`fix/triage-*`) for `pr_ready` or a deduplicated `triage:ops` **Issue** for `ops_report:*`.

## Quick Start

```bash
cp .env.example .env
# Edit .env with GEMINI_API_KEY, CODE_RAG_MCP_URL, and TARGET_REPO_DIR

uv venv --python 3.12
uv pip install -r requirements.txt

# Dry-run triage (default, never pushes to GitHub)
.venv/Scripts/python.exe graph.py "TypeError: Cannot read properties of undefined (reading 'trim') in services/geminiService.ts"

# Publish Draft PR or Ops Issue on verified outcome
.venv/Scripts/python.exe graph.py "..." --publish
```

## Tests & Evals

```bash
ruff check .
pytest -m "not live_eval" -v

# Live golden eval scorecard (requires GEMINI_API_KEY, Code RAG MCP, Docker)
python evals/eval_runner.py
```
