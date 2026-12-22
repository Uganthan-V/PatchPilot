"""GitHub Draft PR and Ops Issue publisher for verified triage outcomes."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

from guardrails import apply_file_edits
from sandbox import _handle_remove_readonly
from schemas import TriageState

DEFAULT_GITHUB_REPO = os.getenv("TARGET_GITHUB_REPO", "Uganthan-V/Build_Site")


def _short_incident_id(state: TriageState) -> str:
    return hashlib.sha1(state["incident_raw"].encode("utf-8")).hexdigest()[:8]


def build_pr_payload(state: TriageState, diff_text: str) -> dict[str, str]:
    parsed = state.get("parsed")
    proposal = state.get("proposal")
    short_id = _short_incident_id(state)
    branch = f"fix/triage-{short_id}"
    err_type = parsed.error_type if parsed else "Bug"
    title = f"fix(triage): {err_type} ({short_id})"
    body = (
        f"## Autonomous Triage Draft PR\n\n"
        f"**Incident:** `{state['incident_raw']}`\n\n"
        f"### Root Cause\n{proposal.root_cause if proposal else ''}\n\n"
        f"### Reproduction Test\n`{proposal.repro_test_file if proposal else ''}` "
        f"(failed before patch, passed after patch in offline `node:20-alpine` Docker sandbox).\n\n"
        f"### Diff\n```diff\n{diff_text.strip()}\n```\n"
    )
    return {"branch": branch, "title": title, "body": body}


def build_ops_issue_payload(state: TriageState) -> dict[str, str]:
    parsed = state.get("parsed")
    decision = state.get("decision")
    cat = decision.category if decision else "ops"
    err_type = parsed.error_type if parsed else "Incident"
    title = f"[Triage Ops] {cat}: {err_type}"
    conf = decision.confidence if decision else 0.0
    body = (
        f"## Autonomous Ops Triage Report\n\n"
        f"**Category:** `{cat}` (confidence={conf:.2f})\n"
        f"**Incident:** `{state['incident_raw']}`\n\n"
        f"### Reasoning\n{decision.reasoning if decision else ''}\n\n"
        f"### Remediation Runbook\n"
        f"- Verify environment variables / secrets or upstream service health.\n"
        f"- No code changes were generated or pushed.\n"
    )
    return {"title": title, "body": body, "label": "triage:ops"}


def _run(cmd: list[str], cwd: Path | None = None) -> str:
    proc = subprocess.run(
        cmd,
        cwd=str(cwd) if cwd else None,
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"Command failed ({' '.join(cmd)}): {proc.stderr.strip() or proc.stdout.strip()}")
    return proc.stdout.strip()


def publish_triage_result(
    state: TriageState,
    diff_text: str = "",
    *,
    repo_slug: str = DEFAULT_GITHUB_REPO,
    base_branch: str = "main",
    publish: bool = False,
) -> str:
    """Publish a Draft PR (for pr_ready) or Ops Issue (for ops_report:*), or return dry-run preview."""
    status = state.get("final_status", "")

    if status == "pr_ready":
        payload = build_pr_payload(state, diff_text)
        if not publish:
            return f"[dry-run] Would push branch {payload['branch']} and open Draft PR on {repo_slug}: {payload['title']}"

        proposal = state.get("proposal")
        assert proposal is not None
        tmp_dir = Path(tempfile.mkdtemp(prefix="triage-pub-"))
        clone_dir = tmp_dir / "repo"
        try:
            _run(["git", "clone", "--depth", "1", "--branch", base_branch, f"https://github.com/{repo_slug}.git", str(clone_dir)])
            _run(["git", "checkout", "-b", payload["branch"]], cwd=clone_dir)

            repro_path = (clone_dir / proposal.repro_test_file).resolve()
            repro_path.parent.mkdir(parents=True, exist_ok=True)
            repro_path.write_text(proposal.repro_test_code, encoding="utf-8")

            _, err = apply_file_edits(clone_dir, proposal.edits, dry_run=False)
            if err:
                raise RuntimeError(f"Failed to apply edits for PR: {err}")

            _run(["git", "add", "-A"], cwd=clone_dir)
            _run(["git", "commit", "-m", payload["title"]], cwd=clone_dir)
            _run(["git", "push", "-u", "origin", payload["branch"]], cwd=clone_dir)

            pr_url = _run(
                [
                    "gh", "pr", "create",
                    "--repo", repo_slug,
                    "--base", base_branch,
                    "--head", payload["branch"],
                    "--draft",
                    "--title", payload["title"],
                    "--body", payload["body"],
                ],
                cwd=clone_dir,
            )
            return pr_url
        finally:
            shutil.rmtree(tmp_dir, onerror=_handle_remove_readonly)

    if status.startswith("ops_report:"):
        payload = build_ops_issue_payload(state)
        if not publish:
            return f"[dry-run] Would open Ops Issue on {repo_slug} ({payload['label']}): {payload['title']}"

        existing_raw = _run(
            ["gh", "issue", "list", "--repo", repo_slug, "--state", "open", "--json", "number,title,url"]
        )
        for item in json.loads(existing_raw or "[]"):
            if item.get("title") == payload["title"]:
                return str(item["url"])

        subprocess.run(
            ["gh", "label", "create", payload["label"], "--repo", repo_slug, "--color", "D93F0B", "--force"],
            capture_output=True,
            text=True,
            check=False,
        )
        return _run(
            [
                "gh", "issue", "create",
                "--repo", repo_slug,
                "--title", payload["title"],
                "--body", payload["body"],
                "--label", payload["label"],
            ]
        )

    return ""
