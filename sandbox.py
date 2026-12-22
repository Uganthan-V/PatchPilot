"""Ephemeral offline Docker sandbox for running TypeScript and Vitest checks."""

from __future__ import annotations

import argparse
import os
import re
import shutil
import stat
import tempfile
from pathlib import Path

import docker
from docker.errors import DockerException

from guardrails import apply_file_edits
from schemas import FileEdit

DEFAULT_IMAGE = "triage-sandbox:node20-alpine"
_ENV_KEY_RE = re.compile(r"^(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=")
_CODE_ENV_RE = re.compile(r"\b(?:import\.meta|process)\.env\.([A-Za-z_][A-Za-z0-9_]*)\b")


def load_dummy_env(repo_dir: Path) -> dict[str, str]:
    """Build an offline test env dict by extracting only key names from .env files and code.

    Never reads or copies real secret values.
    """
    dummy_env: dict[str, str] = {"CI": "true", "NODE_ENV": "test"}
    env_example = repo_dir / ".env.example"
    candidates = [env_example] if env_example.is_file() else [repo_dir / ".env", repo_dir / ".env.local"]

    for env_file in candidates:
        if not env_file.is_file():
            continue
        for raw_line in env_file.read_text(encoding="utf-8", errors="replace").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            match = _ENV_KEY_RE.match(line)
            if match:
                dummy_env[match.group(1)] = "test-dummy-value"

    skip_dirs = {".git", "node_modules", ".venv", "dist", "build"}
    for dirpath, dirnames, filenames in os.walk(repo_dir):
        dirnames[:] = [d for d in dirnames if d not in skip_dirs]
        for fname in filenames:
            if Path(fname).suffix.lower() in {".ts", ".tsx", ".js", ".jsx", ".mjs"}:
                text = (Path(dirpath) / fname).read_text(encoding="utf-8", errors="replace")
                for key in _CODE_ENV_RE.findall(text):
                    dummy_env.setdefault(key, "test-dummy-value")
    return dummy_env


def _handle_remove_readonly(func, path: str, _exc_info) -> None:
    os.chmod(path, stat.S_IWRITE)
    func(path)


def _patch_windows_bin_shims(workspace_dir: Path) -> None:
    """Replace Windows-generated node_modules/.bin shims so Alpine /bin/sh can execute them."""
    shims = {
        "tsc": b'#!/bin/sh\nexec node "$(dirname "$0")/../typescript/bin/tsc" "$@"\n',
        "vitest": b'#!/bin/sh\nexec node "$(dirname "$0")/../vitest/vitest.mjs" "$@"\n',
    }
    bin_dir = workspace_dir / "node_modules" / ".bin"
    if not bin_dir.is_dir():
        return
    for name, content in shims.items():
        shim = bin_dir / name
        if shim.is_file():
            shim.write_bytes(content)
            os.chmod(shim, 0o755)


def _exec_in_container(
    client: docker.DockerClient,
    workspace_dir: Path,
    command: str,
    image: str,
    timeout_sec: int,
    node_modules_dir: Path | None = None,
    env: dict[str, str] | None = None,
) -> tuple[int, str, str]:
    container = None
    volumes: dict[str, dict[str, str]] = {
        str(workspace_dir): {"bind": "/workspace", "mode": "rw"},
    }
    if node_modules_dir is not None and node_modules_dir.is_dir():
        volumes[str(node_modules_dir)] = {"bind": "/opt/repo/node_modules", "mode": "ro"}
        link_prefix = (
            "mkdir -p /workspace/node_modules && "
            "for p in /opt/repo/node_modules/* /opt/repo/node_modules/.[!.]*; do "
            "[ -e \"$p\" ] && ln -sfn \"$p\" \"/workspace/node_modules/$(basename \"$p\")\"; "
            "done && "
        )
        command = link_prefix + command
    try:
        container = client.containers.create(
            image=image,
            command=["sh", "-c", command],
            volumes=volumes,
            environment=env or {"CI": "true", "NODE_ENV": "test"},
            working_dir="/workspace",
            network_mode="none",
        )
        container.start()
        wait_result = container.wait(timeout=timeout_sec)
        exit_code = int(wait_result.get("StatusCode", 1))
        stdout = container.logs(stdout=True, stderr=False).decode("utf-8", errors="replace")
        stderr = container.logs(stdout=False, stderr=True).decode("utf-8", errors="replace")
        return exit_code, stdout, stderr
    finally:
        if container is not None:
            try:
                container.remove(force=True)
            except DockerException:
                pass


def run_in_sandbox(
    repo_dir: str | Path,
    command: str = "npx tsc --noEmit",
    image: str = DEFAULT_IMAGE,
    timeout_sec: int = 120,
    env: dict[str, str] | None = None,
) -> tuple[int, str, str]:
    """Copy `repo_dir` (excluding `.git`) to a temp dir and run `command` in an offline container."""
    src = Path(repo_dir).resolve()
    if not src.is_dir():
        raise FileNotFoundError(f"Repository directory not found: {src}")

    effective_env = env if env is not None else load_dummy_env(src)
    client = docker.from_env()
    tmp_dir = Path(tempfile.mkdtemp(prefix="triage-sandbox-"))
    workspace_dir = tmp_dir / "workspace"

    try:
        shutil.copytree(
            src,
            workspace_dir,
            ignore=shutil.ignore_patterns(".git", "node_modules"),
            symlinks=True,
        )
        return _exec_in_container(
            client,
            workspace_dir,
            command,
            image,
            timeout_sec,
            node_modules_dir=src / "node_modules",
            env=effective_env,
        )
    finally:
        shutil.rmtree(tmp_dir, onerror=_handle_remove_readonly)


def verify_tdd_patch(
    repo_dir: str | Path,
    test_file: str,
    test_code: str,
    edits: list[FileEdit],
    *,
    image: str = DEFAULT_IMAGE,
    timeout_sec: int = 120,
    env: dict[str, str] | None = None,
) -> tuple[bool, str, str]:
    """Run strict 2-phase TDD verification inside a single offline temp workspace.

    Phase A (before edits): write `test_file`, run `npx vitest run <test_file>`, must FAIL.
    Phase B (after edits): apply all `edits`, run `npx tsc --noEmit && npx vitest run`, must PASS.
    """
    src = Path(repo_dir).resolve()
    if not src.is_dir():
        raise FileNotFoundError(f"Repository directory not found: {src}")

    effective_env = env if env is not None else load_dummy_env(src)
    client = docker.from_env()
    tmp_dir = Path(tempfile.mkdtemp(prefix="triage-tdd-"))
    workspace_dir = tmp_dir / "workspace"

    try:
        shutil.copytree(
            src,
            workspace_dir,
            ignore=shutil.ignore_patterns(".git", "node_modules"),
            symlinks=True,
        )
        node_modules_dir = src / "node_modules"

        # Phase A: Reproduction test must fail BEFORE applying edits
        repro_path = (workspace_dir / test_file).resolve()
        repro_path.parent.mkdir(parents=True, exist_ok=True)
        repro_path.write_text(test_code, encoding="utf-8")

        repro_posix = test_file.replace("\\", "/")
        code_a, _out_a, _err_a = _exec_in_container(
            client,
            workspace_dir,
            f"node --preserve-symlinks --preserve-symlinks-main ./node_modules/vitest/vitest.mjs run {repro_posix}",
            image,
            timeout_sec,
            node_modules_dir=node_modules_dir,
            env=effective_env,
        )
        if code_a == 0:
            return (
                False,
                "repro_passed_before_patch",
                "Reproduction test passed before patch was applied; test must fail on unpatched code.",
            )

        # Phase B: Apply surgical edits and run tsc + full vitest suite
        _, apply_err = apply_file_edits(workspace_dir, edits, dry_run=False)
        if apply_err:
            return False, "apply_failed", apply_err

        code_b, out_b, err_b = _exec_in_container(
            client,
            workspace_dir,
            "node ./node_modules/typescript/bin/tsc --noEmit && node --preserve-symlinks --preserve-symlinks-main ./node_modules/vitest/vitest.mjs run",
            image,
            timeout_sec,
            node_modules_dir=node_modules_dir,
            env=effective_env,
        )
        combined = f"{out_b}\n{err_b}".strip()
        if code_b != 0:
            return False, "fix_failed", combined
        return True, "passed", combined
    finally:
        shutil.rmtree(tmp_dir, onerror=_handle_remove_readonly)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run TypeScript check in an offline Docker sandbox.")
    parser.add_argument(
        "repo",
        nargs="?",
        default=os.getenv("TARGET_REPO_DIR"),
        help="Path to target repo (defaults to TARGET_REPO_DIR env var)",
    )
    parser.add_argument("--cmd", default="npx tsc --noEmit", help="Command to run inside container")
    args = parser.parse_args()
    if not args.repo:
        parser.error("repo argument is required when TARGET_REPO_DIR is not set")

    exit_code, stdout, stderr = run_in_sandbox(args.repo, command=args.cmd)
    print(f"exit_code: {exit_code}")
    print("--- stdout ---")
    print(stdout.rstrip() or "(empty)")
    print("--- stderr ---")
    print(stderr.rstrip() or "(empty)")


if __name__ == "__main__":
    main()
