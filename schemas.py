"""Pydantic v2 schemas and LangGraph state definition for the triage engine."""

from __future__ import annotations

from typing import Literal, TypedDict

from pydantic import BaseModel, Field


class ParsedIncident(BaseModel):
    error_type: str = Field(description="Short error classification or exception/status type.")
    error_message: str = Field(description="Normalized core error message.")
    suspected_files: list[str] = Field(
        default_factory=list,
        description="Relative file paths mentioned or likely involved.",
    )
    search_queries: list[str] = Field(
        default_factory=list,
        description="1 to 3 focused semantic search queries for Code RAG.",
    )


class TriageDecision(BaseModel):
    category: Literal["code_bug", "config_error", "external_outage", "user_error"] = Field(
        description="Root-cause category of the incident."
    )
    confidence: float = Field(ge=0.0, le=1.0, description="Confidence score between 0 and 1.")
    reasoning: str = Field(description="Concise technical justification based on retrieved code.")
    needs_more_context: bool = Field(
        default=False,
        description="True only if retrieved code is insufficient to classify or patch.",
    )
    follow_up_files: list[str] = Field(
        default_factory=list,
        description="Specific relative file paths to fetch full chunks for on hop 2.",
    )
    follow_up_query: str = Field(
        default="",
        description="Optional refined semantic search query if more context is needed.",
    )


class FileEdit(BaseModel):
    file_path: str = Field(description="Relative path of the file to create or update.")
    search_block: str = Field(
        default="",
        description="Exact verbatim lines from the existing file to replace (required for existing files).",
    )
    replace_block: str = Field(
        default="",
        description="Replacement lines for search_block.",
    )
    updated_content: str = Field(
        default="",
        description="Complete file content ONLY when creating a brand-new file that does not exist yet.",
    )
    reason: str = Field(description="Why this file needs to be modified.")


class PatchProposal(BaseModel):
    root_cause: str = Field(description="Concise explanation of the bug root cause.")
    repro_test_file: str = Field(
        description="Relative path for the Vitest reproduction test (e.g. tests/repro_bug.test.ts)."
    )
    repro_test_code: str = Field(
        description="Complete Vitest test file that fails before the fix and passes after."
    )
    is_multi_file_fix: bool = Field(
        default=False,
        description="Must be True if more than 2 files or 120 lines are changed.",
    )
    multi_file_justification: str = Field(
        default="",
        description="Required explanation when is_multi_file_fix is True.",
    )
    edits: list[FileEdit] = Field(description="List of file edits implementing the fix.")


class TriageState(TypedDict):
    incident_raw: str
    parsed: ParsedIncident | None
    past_queries: list[str]
    seen_chunk_ids: set[str]
    retrieved_context: str
    retrieval_attempts: int
    decision: TriageDecision | None
    proposal: PatchProposal | None
    sandbox_stage: str
    last_error: str
    patch_attempts: int
    final_status: str
    trace_log: list[str]
    total_prompt_tokens: int
    total_cached_tokens: int
    total_output_tokens: int
    published_url: str
