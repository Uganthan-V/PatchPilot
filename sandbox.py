"""Persistent warm Docker sandbox pool for parallel TypeScript and Vitest checks."""

from __future__ import annotations

import argparse
import atexit
import hashlib
import os
import re
import shutil
import stat
import tempfile
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import docker
from docker.errors import DockerException, NotFound

from guardrails import apply_file_edits
from schemas import FileEdit

DEFAULT_IMAGE = "triage-sandbox:node20-alpine"
SANDBOX_POOL_DIR = Path(tempfile.gettempdir()) / "patchpilot_sandbox_pool"
_ENV_KEY_RE = re.compile(r"^(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=")
_CODE_ENV_RE = re.compile(r"\b(?:import\.meta|process)\.env\.([A-Za-z_][A-Za-z0-9_]*)\b")

_POOL_LOCK = threading.Lock()
_WARM_CONTAINERS: dict[str, str] = {}


def load_dummy_env(repo_dir: Path) -> dict[str, str]:
    """Build an offline test env dict by extracting only key names from .env files and code.

    Never reads or copies real secret values.
    """
    dummy_env: dict[str, str] = {"CI": "true", "NODE_ENV": "test"}
    env_example = repo_dir / ".env.example"
    candidates = (
        [env_example]
        if env_example.is_file()
        else [repo_dir / ".env", repo_dir / ".env.local"]
    )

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


def _warm_container_name(repo_dir: Path, image: str) -> str:
    digest = hashlib.sha1(f"{repo_dir.resolve()}|{image}".encode()).hexdigest()[:10]
    return f"patchpilot-warm-{digest}"


def ensure_warm_container(
    client: docker.DockerClient,
    repo_dir: Path,
    image: str = DEFAULT_IMAGE,
) -> str:
    """Return a running persistent container for `repo_dir` with pre-cached ro node_modules."""
    SANDBOX_POOL_DIR.mkdir(parents=True, exist_ok=True)
    name = _warm_container_name(repo_dir, image)

    with _POOL_LOCK:
        try:
            existing = client.containers.get(name)
            existing.reload()
            if existing.status == "running":
                _WARM_CONTAINERS[name] = existing.id
                return name
            existing.remove(force=True)
        except NotFound:
            pass
        except DockerException:
            pass

        volumes: dict[str, dict[str, str]] = {
            str(SANDBOX_POOL_DIR): {"bind": "/runs", "mode": "rw"},
        }
        node_modules_dir = repo_dir / "node_modules"
        if node_modules_dir.is_dir():
            volumes[str(node_modules_dir)] = {
                "bind": "/opt/repo/node_modules",
                "mode": "ro",
            }

        container = client.containers.run(
            image=image,
            name=name,
            command=["sleep", "infinity"],
            volumes=volumes,
            network_mode="none",
            detach=True,
        )
        _WARM_CONTAINERS[name] = container.id
        return name


def shutdown_warm_containers() -> None:
    """Stop and remove all warm sandbox containers tracked by this process."""
    with _POOL_LOCK:
        names = list(_WARM_CONTAINERS.keys())
        _WARM_CONTAINERS.clear()
    if not names:
        return
    try:
        client = docker.from_env()
        for name in names:
            try:
                client.containers.get(name).remove(force=True)
            except DockerException:
                pass
    except DockerException:
        pass


atexit.register(shutdown_warm_containers)


def _exec_in_warm_container(
    client: docker.DockerClient,
    container_name: str,
    run_subdir: str,
    command: str,
    *,
    has_node_modules: bool,
    env: dict[str, str] | None = None,
) -> tuple[int, str, str]:
    """Execute `command` inside `/runs/<run_subdir>` of an already-running warm container."""
    if has_node_modules:
        link_prefix = (
            f"mkdir -p /runs/{run_subdir}/node_modules && "
            "for p in /opt/repo/node_modules/* /opt/repo/node_modules/.[!.]*; do "
            f"[ -e \"$p\" ] && ln -sfn \"$p\" \"/runs/{run_subdir}/node_modules/$(basename \"$p\")\"; "
            "done && "
        )
        command = link_prefix + command

    container = client.containers.get(container_name)
    exec_res = container.exec_run(
        cmd=["sh", "-c", command],
        workdir=f"/runs/{run_subdir}",
        environment=env or {"CI": "true", "NODE_ENV": "test"},
        demux=True,
    )
    exit_code = int(exec_res.exit_code or 0)
    out_bytes, err_bytes = exec_res.output if isinstance(exec_res.output, tuple) else (exec_res.output, b"")
    stdout = (out_bytes or b"").decode("utf-8", errors="replace")
    stderr = (err_bytes or b"").decode("utf-8", errors="replace")
    return exit_code, stdout, stderr


def run_in_sandbox(
    repo_dir: str | Path,
    command: str = "npx tsc --noEmit",
    image: str = DEFAULT_IMAGE,
    timeout_sec: int = 120,
    env: dict[str, str] | None = None,
) -> tuple[int, str, str]:
    """Copy `repo_dir` (excluding `.git` & `node_modules`) and exec inside warm container."""
    src = Path(repo_dir).resolve()
    if not src.is_dir():
        raise FileNotFoundError(f"Repository directory not found: {src}")

    effective_env = env if env is not None else load_dummy_env(src)
    client = docker.from_env()
    container_name = ensure_warm_container(client, src, image=image)

    run_subdir = f"run-{uuid.uuid4().hex[:10]}"
    workspace_dir = SANDBOX_POOL_DIR / run_subdir
    try:
        shutil.copytree(
            src,
            workspace_dir,
            ignore=shutil.ignore_patterns(".git", "node_modules"),
            symlinks=True,
        )
        return _exec_in_warm_container(
            client,
            container_name,
            run_subdir,
            command,
            has_node_modules=(src / "node_modules").is_dir(),
            env=effective_env,
        )
    finally:
        if workspace_dir.exists():
            shutil.rmtree(workspace_dir, onerror=_handle_remove_readonly)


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
    """Run parallel 2-phase TDD verification inside a warm container with ro node_modules.

    Phase A (unpatched workspace): write `test_file`, run Vitest on it, must FAIL.
    Phase B (patched workspace): write `test_file` + apply `edits`, run tsc & Vitest, must PASS.
    Both phases execute concurrently via `docker exec` in isolated `/runs/<id>-a` & `/runs/<id>-b`.
    """
    src = Path(repo_dir).resolve()
    if not src.is_dir():
        raise FileNotFoundError(f"Repository directory not found: {src}")

    effective_env = env if env is not None else load_dummy_env(src)
    batch_id = uuid.uuid4().hex[:10]
    run_a = f"tdd-{batch_id}-a"
    run_b = f"tdd-{batch_id}-b"
    dir_a = SANDBOX_POOL_DIR / run_a
    dir_b = SANDBOX_POOL_DIR / run_b

    try:
        SANDBOX_POOL_DIR.mkdir(parents=True, exist_ok=True)
        for target_dir in (dir_a, dir_b):
            shutil.copytree(
                src,
                target_dir,
                ignore=shutil.ignore_patterns(".git", "node_modules"),
                symlinks=True,
            )
            repro_path = (target_dir / test_file).resolve()
            repro_path.parent.mkdir(parents=True, exist_ok=True)
            repro_path.write_text(test_code, encoding="utf-8")

        # Apply edits to Phase B workspace before launching parallel Docker execs
        _, apply_err = apply_file_edits(dir_b, edits, dry_run=False)
        if apply_err:
            return False, "apply_failed", apply_err

        client = docker.from_env()
        container_name = ensure_warm_container(client, src, image=image)
        has_nm = (src / "node_modules").is_dir()
        repro_posix = test_file.replace("\\", "/")

        cmd_a = (
            f"node --preserve-symlinks --preserve-symlinks-main "
            f"./node_modules/vitest/vitest.mjs run {repro_posix}"
        )
        cmd_b = (
            "node ./node_modules/typescript/bin/tsc --noEmit && "
            "node --preserve-symlinks --preserve-symlinks-main "
            "./node_modules/vitest/vitest.mjs run"
        )

        with ThreadPoolExecutor(max_workers=2) as pool:
            fut_a = pool.submit(
                _exec_in_warm_container,
                client,
                container_name,
                run_a,
                cmd_a,
                has_node_modules=has_nm,
                env=effective_env,
            )
            fut_b = pool.submit(
                _exec_in_warm_container,
                client,
                container_name,
                run_b,
                cmd_b,
                has_node_modules=has_nm,
                env=effective_env,
            )
            code_a, _out_a, _err_a = fut_a.result()
            code_b, out_b, err_b = fut_b.result()

        if code_a == 0:
            return (
                False,
                "repro_passed_before_patch",
                "Reproduction test passed before patch was applied; test must fail on unpatched code.",
            )

        combined_b = f"{out_b}\n{err_b}".strip()
        if code_b != 0:
            return False, "fix_failed", combined_b
        return True, "passed", combined_b
    finally:
        for target_dir in (dir_a, dir_b):
            if target_dir.exists():
                shutil.rmtree(target_dir, onerror=_handle_remove_readonly)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a command in the warm offline Docker sandbox.")
    parser.add_argument(
        "--repo",
        default=os.getenv("TARGET_REPO_DIR", ""),
        help="Path to target repository (or set TARGET_REPO_DIR)",
    )
    parser.add_argument("--cmd", default="npx tsc --noEmit", help="Command to execute inside container")
    args = parser.parse_args()
    if not args.repo:
        raise SystemExit("Pass --repo <path> or set TARGET_REPO_DIR.")

    code, out, err = run_in_sandbox(args.repo, command=args.cmd)
    print(f"exit_code={code}")
    if out:
        print(f"--- STDOUT ---\n{out}")
    if err:
        print(f"--- STDERR ---\n{err}")
    raise SystemExit(code)


if __name__ == "__main__":
    main()
