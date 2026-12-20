"""Live progress dashboard and stale-lock cleaner for multi-GPU experiment runs."""

import argparse
import json
from collections import Counter
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description="Inspect multi-GPU experiment status.")
    parser.add_argument("--nfs-root", required=True)
    parser.add_argument("--clean-locks", action="store_true", help="Remove all lock dirs (only when no workers are running!)")
    args = parser.parse_args()

    nfs = Path(args.nfs_root)
    manifest = nfs / "manifest" / "jobs.jsonl"
    locks_dir = nfs / "locks"
    results_dir = nfs / "results"

    if args.clean_locks and locks_dir.exists():
        removed = 0
        for d in locks_dir.iterdir():
            if d.is_dir():
                for child in d.iterdir():
                    child.unlink(missing_ok=True)
                d.rmdir()
                removed += 1
        print(f"Cleaned {removed} lock directories.")
        return

    jobs = [json.loads(l) for l in manifest.read_text(encoding="utf-8").splitlines() if l.strip()]
    done_ids = {
        p.parent.name
        for p in results_dir.glob("*/DONE.json")
        if json.loads(p.read_text(encoding="utf-8")).get("status") == "completed"
    }
    failed_ids = {p.parent.name for p in results_dir.glob("*/error.txt")} - done_ids
    running = {}
    if locks_dir.exists():
        for d in locks_dir.iterdir():
            owner = d / "owner.json"
            if owner.exists():
                running[d.name] = json.loads(owner.read_text(encoding="utf-8"))

    print(f"Total jobs: {len(jobs)} | Done: {len(done_ids)} | Running: {len(running)} | Failed: {len(failed_ids)}")
    for wave in sorted({j["wave"] for j in jobs}):
        w_jobs = [j for j in jobs if j["wave"] == wave]
        w_done = sum(1 for j in w_jobs if j["job_id"] in done_ids)
        by_suite = Counter(j["suite"] for j in w_jobs)
        print(f"  Wave {wave}: {w_done}/{len(w_jobs)} done  ({dict(by_suite)})")

    if running:
        print("\nActive workers:")
        for jid, info in sorted(running.items()):
            print(f"  Node {info['node_id']} GPU {info['gpu_id']} ({info['host']}): {jid} since {info['started_at']}")
    if failed_ids:
        print("\nFailed jobs (check results/<job_id>/error.txt):")
        for jid in sorted(failed_ids):
            print(f"  - {jid}")


if __name__ == "__main__":
    main()
