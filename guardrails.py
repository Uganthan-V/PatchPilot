"""Deterministic code and safety guardrails + surgical patch applier (zero LLM calls)."""

from __future__ import annotations

import difflib
import re
from pathlib import Path
from typing import Literal

from schemas import FileEdit, PatchProposal

FORBIDDEN_PATHS = (".git", "package-lock.json")

_ANTI_CHEAT_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("@ts-ignore", re.compile(r"@ts-ignore\b")),
    ("@ts-nocheck", re.compile(r"@ts-nocheck\b")),
    ("@ts-expect-error", re.compile(r"@ts-expect-error\b")),
    ("explicit ': any' type", re.compile(r":\s*any\b")),
    ("explicit 'as any' cast", re.compile(r"\bas\s+any\b")),
    ("empty catch block", re.compile(r"\bcatch\s*(?:\([^)]*\))?\s*\{\s*\}")),
]

_ASSERTION_RE = re.compile(r"\b(expect|assert)\s*\(")


def _is_forbidden_path(rel_path: str) -> str | None:
    norm = rel_path.replace("\\", "/").strip()
    if not norm or norm.startswith("/") or Path(norm).is_absolute():
        return f"Absolute path not allowed: {rel_path}"
    parts = Path(norm).parts
    if ".." in parts:
        return f"Path traversal not allowed: {rel_path}"
    if any(p == ".git" for p in parts):
        return f"Modifying .git is forbidden: {rel_path}"
    if parts[-1] == "package-lock.json":
        return f"Modifying package-lock.json is forbidden: {rel_path}"
    if any(p.startswith(".env") for p in parts):
        return f"Modifying .env files is forbidden: {rel_path}"
    return None


def validate_paths(repo_dir: Path, proposal: PatchProposal) -> str | None:
    """Reject any path escaping repo_dir or touching protected files."""
    root = repo_dir.resolve()
    all_paths = [proposal.repro_test_file, *[e.file_path for e in proposal.edits]]
    for rel in all_paths:
        err = _is_forbidden_path(rel)
        if err:
            return err
        resolved = (root / rel).resolve()
        try:
            resolved.relative_to(root)
        except ValueError:
            return f"Path escapes workspace root: {rel}"
    return None


def apply_file_edits(
    repo_dir: Path,
    edits: list[FileEdit],
    *,
    dry_run: bool = False,
) -> tuple[dict[str, str], str | None]:
    """Resolve and optionally write surgical search/replace edits (or new files).

    Returns:
        (resolved_contents_by_path, error_message_or_none)
    """
    root = repo_dir.resolve()
    resolved_map: dict[str, str] = {}

    for edit in edits:
        rel = edit.file_path.replace("\\", "/").strip()
        target = root / rel

        if rel in resolved_map:
            current_text: str | None = resolved_map[rel]
        elif target.is_file():
            current_text = target.read_text(encoding="utf-8", errors="replace").replace("\r\n", "\n")
        else:
            current_text = None

        if current_text is not None:
            search = edit.search_block.replace("\r\n", "\n")
            replace = edit.replace_block.replace("\r\n", "\n")
            if not search:
                return {}, f"search_block must be non-empty when editing existing file {edit.file_path}"
            count = current_text.count(search)
            if count == 0:
                return {}, (
                    f"search_block did not match verbatim in {edit.file_path}; "
                    "copy exact lines from retrieved code"
                )
            if count > 1:
                return {}, (
                    f"search_block matched multiple locations in {edit.file_path}; "
                    "include 2-3 more surrounding lines to make it unique"
                )
            resolved_map[rel] = current_text.replace(search, replace, 1)
        else:
            new_text = (edit.updated_content or edit.replace_block).replace("\r\n", "\n")
            if not new_text.strip():
                return {}, f"Creating new file {edit.file_path} requires updated_content or replace_block"
            resolved_map[rel] = new_text

    if not dry_run:
        for rel, content in resolved_map.items():
            target = (root / rel).resolve()
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content, encoding="utf-8")

    return resolved_map, None


def _count_assertions(text: str) -> int:
    return len(_ASSERTION_RE.findall(text))


def _added_lines_text(repo_dir: Path, rel_path: str, new_content: str) -> str:
    """Return only newly added lines when editing an existing file (or full text if new)."""
    existing = repo_dir / rel_path
    if not existing.is_file():
        return new_content
    old_lines = existing.read_text(encoding="utf-8", errors="replace").splitlines()
    new_lines = new_content.splitlines()
    added: list[str] = []
    for line in difflib.unified_diff(old_lines, new_lines, n=0):
        if line.startswith("+++"):
            continue
        if line.startswith("+"):
            added.append(line[1:])
    return "\n".join(added)


def validate_anti_cheat(
    repo_dir: Path,
    proposal: PatchProposal,
    resolved_map: dict[str, str] | None = None,
) -> str | None:
    """Reject newly introduced type-suppression, empty catches, or deleted test assertions."""
    root = repo_dir.resolve()
    if resolved_map is None:
        resolved_map, err = apply_file_edits(root, proposal.edits, dry_run=True)
        if err:
            return err

    targets: list[tuple[str, str]] = [(proposal.repro_test_file, proposal.repro_test_code)]
    targets.extend(resolved_map.items())

    for rel_path, content in targets:
        text_to_scan = _added_lines_text(root, rel_path, content)
        for label, pattern in _ANTI_CHEAT_PATTERNS:
            if pattern.search(text_to_scan):
                return f"Anti-cheat guardrail rejected {rel_path}: introduced {label}."

        existing = root / rel_path
        if existing.is_file() and ("test" in rel_path.lower() or "spec" in rel_path.lower()):
            old_count = _count_assertions(existing.read_text(encoding="utf-8", errors="replace"))
            new_count = _count_assertions(content)
            if new_count < old_count:
                return (
                    f"Anti-cheat guardrail rejected {rel_path}: "
                    f"reduced test assertions from {old_count} to {new_count}."
                )
    return None


def _count_changed_lines(repo_dir: Path, rel_path: str, new_content: str) -> int:
    existing = repo_dir / rel_path
    new_lines = new_content.splitlines()
    if not existing.is_file():
        return len(new_lines)
    old_lines = existing.read_text(encoding="utf-8", errors="replace").splitlines()
    diff = difflib.unified_diff(old_lines, new_lines, n=0)
    changed = 0
    for line in diff:
        if line.startswith(("+++", "---", "@@")):
            continue
        if line.startswith(("+", "-")):
            changed += 1
    return changed


def validate_diff_tiers(
    repo_dir: Path,
    proposal: PatchProposal,
    resolved_map: dict[str, str] | None = None,
) -> tuple[Literal["ok", "retry", "escalate"], str]:
    """Enforce soft (>2 files or >120 lines) and hard (>5 files or >300 lines) diff limits."""
    if not proposal.edits:
        return "retry", "PatchProposal.edits must contain at least one file edit."

    if resolved_map is None:
        resolved_map, err = apply_file_edits(repo_dir, proposal.edits, dry_run=True)
        if err:
            return "retry", err

    num_files = len(resolved_map)
    total_changed_lines = sum(
        _count_changed_lines(repo_dir, rel_path, content)
        for rel_path, content in resolved_map.items()
    )

    if num_files > 5 or total_changed_lines > 300:
        return (
            "escalate",
            (
                f"Hard diff ceiling exceeded ({num_files} files, {total_changed_lines} changed lines). "
                "Escalating to human review."
            ),
        )

    if (num_files > 2 or total_changed_lines > 120) and (
        not proposal.is_multi_file_fix or len(proposal.multi_file_justification.strip()) < 10
    ):
        return (
            "retry",
            (
                f"Multi-file/large diff ({num_files} files, {total_changed_lines} changed lines) "
                "requires is_multi_file_fix=True and a clear multi_file_justification."
            ),
        )

    return "ok", ""


def run_guardrails(
    repo_dir: Path,
    proposal: PatchProposal,
) -> tuple[Literal["ok", "retry", "escalate"], str]:
    """Run all deterministic guardrails before launching Docker."""
    path_err = validate_paths(repo_dir, proposal)
    if path_err:
        return "retry", path_err

    resolved_map, apply_err = apply_file_edits(repo_dir, proposal.edits, dry_run=True)
    if apply_err:
        return "retry", apply_err

    cheat_err = validate_anti_cheat(repo_dir, proposal, resolved_map)
    if cheat_err:
        return "retry", cheat_err

    return validate_diff_tiers(repo_dir, proposal, resolved_map)
