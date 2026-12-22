import asyncio
import os
import shutil
import tempfile
from pathlib import Path

from dotenv import load_dotenv
from fastmcp import Client
from google import genai
from google.genai import types
from pydantic import BaseModel, Field

from sandbox import _handle_remove_readonly, run_in_sandbox

load_dotenv()

MCP_URL = os.getenv("CODE_RAG_MCP_URL", "http://127.0.0")
REPO_DIR = Path(os.getenv("TARGET_REPO_DIR", r"c:\dev\sourcing\Built_site"))
ERROR_LOG = "services/geminiService.ts(1353,23): error TS2339: Property 'env' does not exist on type 'ImportMeta'."


class BugFixProposal(BaseModel):
    root_cause: str = Field(description="Clear explanation of why the TypeScript error happens.")
    target_file: str = Field(description="Relative path of the file to update or create (e.g. tsconfig.json or vite-env.d.ts).")
    updated_content: str = Field(description="Complete, valid file content to write to target_file.")


async def retrieve_relevant_code(query: str) -> str:
    async with Client(MCP_URL) as mcp:
        res = await mcp.call_tool("search_code", {"query": query, "repo": "Built_site", "limit": 4})
        chunks = res.data or []
    return "\n\n".join(
        f"--- {c['file_path']}:{c['start_line']}-{c['end_line']} ---\n{c['code']}" for c in chunks
    )


def generate_fix(error_log: str, retrieved_context: str, tsconfig_text: str) -> BugFixProposal:
    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    prompt = f"""You are a senior TypeScript engineer fixing a compiler error in a Vite + React project.

ERROR LOG:
{error_log}

RETRIEVED CODE CHUNKS (from Code RAG):
{retrieved_context}

CURRENT tsconfig.json:
{tsconfig_text}

Provide the minimal, idiomatic fix (for example, adding vite/client types via vite-env.d.ts or tsconfig.json) without weakening type safety."""

    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=BugFixProposal,
            temperature=0.1,
        ),
    )
    return BugFixProposal.model_validate_json(response.text)


def verify_fix_in_sandbox(proposal: BugFixProposal) -> tuple[int, str, str]:
    tmp_dir = Path(tempfile.mkdtemp(prefix="triage-verify-"))
    candidate_repo = tmp_dir / "Built_site"
    try:
        shutil.copytree(REPO_DIR, candidate_repo, ignore=shutil.ignore_patterns(".git"), symlinks=True)
        target = (candidate_repo / proposal.target_file).resolve()
        if not str(target).startswith(str(candidate_repo.resolve())):
            raise ValueError(f"Unsafe target_file path: {proposal.target_file}")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(proposal.updated_content, encoding="utf-8")
        return run_in_sandbox(candidate_repo, command="npx tsc --noEmit")
    finally:
        shutil.rmtree(tmp_dir, onerror=_handle_remove_readonly)


async def main() -> None:
    print("1. Querying Code RAG (repo='Built_site')...")
    context = await retrieve_relevant_code("ImportMeta env VITE_GEMINI_API_KEY tsconfig")
    tsconfig = (REPO_DIR / "tsconfig.json").read_text(encoding="utf-8")

    print("2. Asking Gemini for structured Pydantic fix...")
    proposal = generate_fix(ERROR_LOG, context, tsconfig)
    print(f"   Root cause: {proposal.root_cause}")
    print(f"   Target file: {proposal.target_file}")

    print("3. Verifying patch inside offline Docker sandbox...")
    exit_code, stdout, stderr = verify_fix_in_sandbox(proposal)
    print(f"   Sandbox exit_code: {exit_code}")
    if stdout.strip():
        print(stdout.strip())
    if stderr.strip():
        print(stderr.strip())


if __name__ == "__main__":
    asyncio.run(main())
