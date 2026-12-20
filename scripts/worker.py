"""Single-GPU worker for multi-GPU dynamic work-stealing over shared + local storage.

Schema v2 storage split:
  - Shared root (lightweight metadata only): manifest/jobs.jsonl, locks/<job_id>/,
    results/<job_id>/{job_spec.json, metrics.npz, summary.json, DONE.json}
  - Local storage (heavy IO):                jax_cache/, checkpoints/<job_id>/, logs/<job_id>.log
"""

import argparse
import hashlib
import json
import os
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Any


def _sha256_file(path: Path) -> str:
    if not path.exists():
        return ""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL
        ).decode().strip()
    except Exception:
        return "unknown"


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    tmp.write_text(
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    os.replace(tmp, path)


def _is_done(nfs_results: Path, job: dict[str, Any]) -> bool:
    done_file = nfs_results / job["job_id"] / "DONE.json"
    if not done_file.exists():
        return False
    try:
        meta = json.loads(done_file.read_text(encoding="utf-8"))
        return meta.get("status") == "completed" and meta.get("config_hash") == job["config_hash"]
    except Exception:
        return False


def _try_claim(nfs_locks: Path, job_id: str, node_id: int, gpu_id: int) -> Path | None:
    lock_dir = nfs_locks / job_id
    try:
        os.mkdir(lock_dir)
    except FileExistsError:
        return None
    _write_json_atomic(
        lock_dir / "owner.json",
        {
            "job_id": job_id,
            "node_id": node_id,
            "gpu_id": gpu_id,
            "host": socket.gethostname(),
            "pid": os.getpid(),
            "started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        },
    )
    return lock_dir


def _release_lock(lock_dir: Path) -> None:
    try:
        for child in lock_dir.iterdir():
            child.unlink(missing_ok=True)
        lock_dir.rmdir()
    except OSError:
        pass


def _select_candidates(jobs: list[dict[str, Any]], node_id: int, max_wave: int) -> list[dict[str, Any]]:
    return sorted(
        (j for j in jobs if j["wave"] <= max_wave),
        key=lambda j: (
            j["wave"],
            j["group"] != "ablation_baseline_reset",
            j["preferred_node"] != node_id,
            -j["estimated_cost"],
            j["job_id"],
        ),
    )


def _run_job(
    job: dict[str, Any],
    *,
    nfs_results: Path,
    local_ssd: Path,
    gpu_id: int,
    node_id: int,
    dry_run: bool,
    runner_cmd: str,
) -> tuple[bool, float, str]:
    job_id = job["job_id"]
    nfs_out = nfs_results / job_id
    local_ckpt = local_ssd / "checkpoints" / job_id
    local_log = local_ssd / "logs" / f"{job_id}.log"
    local_cache = local_ssd / "jax_cache"

    if (nfs_out / "DONE.json").exists():
        return False, 0.0, "Existing DONE.json for a different or unreadable job spec; use a fresh result root"

    nfs_out.mkdir(parents=True, exist_ok=True)
    local_ckpt.mkdir(parents=True, exist_ok=True)
    local_log.parent.mkdir(parents=True, exist_ok=True)
    local_cache.mkdir(parents=True, exist_ok=True)

    spec_path = nfs_out / "job_spec.json"
    _write_json_atomic(spec_path, job)

    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    env["JAX_COMPILATION_CACHE_DIR"] = str(local_cache)
    env["JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES"] = "-1"
    env["JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS"] = "0"
    env["XLA_PYTHON_CLIENT_PREALLOCATE"] = "true"
    env["XLA_PYTHON_CLIENT_MEM_FRACTION"] = "0.28" if job["suite"] == "minatar" else "0.88"
    env.pop("XLA_PYTHON_CLIENT_ALLOCATOR", None)
    xla_flags = env.get("XLA_FLAGS", "")
    for flag in (
        "--xla_gpu_enable_triton_gemm=true",
        "--xla_gpu_triton_gemm_any=true",
        "--xla_gpu_enable_latency_hiding_scheduler=true",
    ):
        if flag not in xla_flags:
            xla_flags = f"{xla_flags} {flag}".strip()
    env["XLA_FLAGS"] = xla_flags

    cmd = [
        sys.executable, "-m", runner_cmd,
        "--config", str(spec_path),
        "--seeds", *[str(s) for s in job["seeds"]],
        "--output-dir", str(local_ckpt),
    ]

    if "log_stride" in job:
        cmd.extend(("--log-stride", str(job["log_stride"])))

    t0 = time.time()
    if dry_run:
        return True, 0.0, f"DRY_RUN: {' '.join(cmd)}"

    with local_log.open("w", encoding="utf-8") as log_fh:
        proc = subprocess.run(cmd, env=env, stdout=log_fh, stderr=subprocess.STDOUT)

    elapsed = round(time.time() - t0, 2)
    if proc.returncode != 0:
        tail = "\n".join(local_log.read_text(errors="replace").splitlines()[-40:])
        (nfs_out / "error.txt").write_text(tail, encoding="utf-8")
        return False, elapsed, f"exit={proc.returncode}"

    # Sync lightweight Schema v2 results (metrics.npz + summary.json) to shared root;
    # heavy final_state.msgpack.zlib remains on local storage.
    ckpt_file = local_ckpt / "final_state.msgpack.zlib"
    required = (local_ckpt / "metrics.npz", local_ckpt / "summary.json", ckpt_file)
    if not all(path.is_file() and path.stat().st_size > 0 for path in required):
        (nfs_out / "error.txt").write_text("Runner omitted a required artifact\n", encoding="utf-8")
        return False, elapsed, "missing artifacts"
    for src in required[:2]:
        tmp = nfs_out / f".{src.name}.{os.getpid()}.tmp"
        shutil.copyfile(src, tmp)
        os.replace(tmp, nfs_out / src.name)
    (nfs_out / "error.txt").unlink(missing_ok=True)
    _write_json_atomic(
        nfs_out / "DONE.json",
        {
            "schema_version": 2,
            "status": "completed",
            "job_id": job_id,
            "config_hash": job["config_hash"],
            "git_commit": _git_commit(),
            "node_id": node_id,
            "gpu_id": gpu_id,
            "host": socket.gethostname(),
            "metrics_sha256": _sha256_file(nfs_out / "metrics.npz"),
            "checkpoint_local_path": str(ckpt_file),
            "checkpoint_sha256": _sha256_file(ckpt_file),
            "elapsed_sec": elapsed,
            "finished_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        },
    )
    return True, elapsed, "ok"


def main():
    parser = argparse.ArgumentParser(description="GPU worker for multi-GPU execution with shared + local storage.")
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--nfs-root", required=True)
    parser.add_argument("--local-ssd", required=True)
    parser.add_argument("--node-id", type=int, default=0)
    parser.add_argument("--gpu-id", type=int, required=True)
    parser.add_argument("--max-wave", type=int, default=6, help="Highest wave to include (0–6)")
    parser.add_argument("--runner-module", default="source.entrypoints.run")
    parser.add_argument("--max-jobs", type=int, default=0)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    nfs_root = Path(args.nfs_root)
    nfs_locks = nfs_root / "locks"
    nfs_results = nfs_root / "results"
    nfs_locks.mkdir(parents=True, exist_ok=True)
    nfs_results.mkdir(parents=True, exist_ok=True)

    jobs = [json.loads(l) for l in Path(args.manifest).read_text(encoding="utf-8").splitlines() if l.strip()]
    ordered = _select_candidates(jobs, args.node_id, args.max_wave)

    ran = 0
    for job in ordered:
        if args.max_jobs and ran >= args.max_jobs:
            break
        if _is_done(nfs_results, job):
            continue
        lock_dir = _try_claim(nfs_locks, job["job_id"], args.node_id, args.gpu_id)
        if lock_dir is None:
            continue
        try:
            if _is_done(nfs_results, job):
                continue
            ok, elapsed, msg = _run_job(
                job,
                nfs_results=nfs_results,
                local_ssd=Path(args.local_ssd),
                gpu_id=args.gpu_id,
                node_id=args.node_id,
                dry_run=args.dry_run,
                runner_cmd=args.runner_module,
            )
            tag = "OK" if ok else "FAIL"
            print(f"[Node {args.node_id} GPU {args.gpu_id}] {tag} {job['job_id']} ({elapsed}s) {msg}", flush=True)
            ran += 1
        finally:
            _release_lock(lock_dir)


if __name__ == "__main__":
    main()
