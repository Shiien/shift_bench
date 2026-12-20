"""Aggregate Schema v2 metrics.npz with rliable-aligned Stratified Bootstrap CIs.

Computes for both EoP (diagonal) and FR (last row):
  - Raw Mean ± sample SD (ddof=1)
  - rliable-aligned IQM, Mean, Median, Optimality Gap + 95% Stratified Bootstrap CIs
  - Exports `rliable_scores.npz` with (num_seeds, num_tasks) matrices ready for
    `rliable.library.create_performance_profile` and `probability_of_improvement`.
"""

import argparse
import csv
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

MINATAR_GAME_SLOTS = [0, 1, 0, 1, 2, 0, 1, 2, 3]



def _discover_reset_references(
    results_dir: Path,
) -> tuple[dict[str, list[float]], dict[str, dict[str, str]]]:
    """Auto-extract per-suite normalization denominators from completed TIL baseline_reset jobs."""
    refs: dict[str, list[float]] = {}
    provenance: dict[str, dict[str, str]] = {}
    manifest = results_dir.parent / "manifest" / "jobs.jsonl"
    if not manifest.is_file():
        return refs, provenance
    jobs = [json.loads(line) for line in manifest.read_text(encoding="utf-8").splitlines() if line.strip()]
    expected = {
        job["job_id"]: job for job in jobs
        if job.get("wave") == 0 and job.get("group") == "ablation_baseline_reset"
        and job.get("regime") == "TIL" and job.get("method") == "baseline_reset"
        and job.get("seeds") == list(range(5))
    }
    for done_path in sorted(results_dir.glob("*/DONE.json")):
        done = json.loads(done_path.read_text(encoding="utf-8"))
        if done.get("status") != "completed":
            continue
        spec = json.loads((done_path.parent / "job_spec.json").read_text(encoding="utf-8"))
        job_id = done_path.parent.name
        if expected.get(job_id) == spec and done.get("job_id") == job_id and done.get("config_hash") == spec["config_hash"]:
            metrics_path = done_path.parent / "metrics.npz"
            sha256 = hashlib.sha256(metrics_path.read_bytes()).hexdigest()
            if done.get("metrics_sha256") != sha256:
                continue
            with np.load(metrics_path) as metrics:
                R = metrics["eval_return"]
            phases = {"minatar": 9, "domain_incremental_8": 8}.get(spec["suite"], 12)
            if R.shape != (5, phases, phases) or R.dtype != np.float32 or not np.isfinite(R).all():
                continue
            if spec["suite"] in refs:
                raise ValueError(f"Multiple Wave 0 reset references for {spec['suite']}")
            diag_len = min(R.shape[1], R.shape[2])
            diag_mean = np.mean(R[:, np.arange(diag_len), np.arange(diag_len)], axis=0)
            if spec["suite"] == "minatar" and diag_len == 9:
                # Average revisits per game into 4-game reference [0,1,0,1,2,0,1,2,3].
                slots = np.asarray(MINATAR_GAME_SLOTS, dtype=np.int64)
                refs["minatar"] = [float(np.mean(diag_mean[slots == g])) for g in range(4)]
            else:
                refs[spec["suite"]] = [float(x) for x in diag_mean]
            provenance[spec["suite"]] = {
                "reference_job_id": job_id,
                "reference_config_hash": spec["config_hash"],
                "reference_metrics_sha256": sha256,
            }
    return refs, provenance


def _normalize_matrix(R: np.ndarray, ref_diag: np.ndarray, suite: str) -> np.ndarray:
    ref = np.asarray(ref_diag, dtype=np.float64)
    if suite == "minatar" and R.shape[2] == 9 and ref.shape[0] == 4:
        ref = ref[np.asarray(MINATAR_GAME_SLOTS, dtype=np.int64)]
    denom = np.where(ref <= 1e-6, 1.0, ref)
    return R.astype(np.float64) / denom[None, None, :]


def _iqm(scores_2d: np.ndarray) -> float:
    """Interquartile Mean across combined (num_runs x num_tasks) scores."""
    flat = np.sort(scores_2d.reshape(-1))
    n = flat.size
    if n < 4:
        return float(np.mean(flat))
    lo = int(np.floor(0.25 * n))
    hi = int(np.ceil(0.75 * n))
    return float(np.mean(flat[lo:hi]))


def _optimality_gap(scores_2d: np.ndarray, gamma: float = 1.0) -> float:
    return float(np.mean(np.maximum(0.0, gamma - scores_2d)))


def stratified_bootstrap_ci(
    scores_2d: np.ndarray,
    *,
    reps: int = 5000,
    alpha: float = 0.05,
    seed: int = 0,
) -> dict[str, tuple[float, float, float]]:
    """Compute point estimates and 95% Stratified Bootstrap CIs matching google-research/rliable.

    Uses ``rliable`` directly if installed; otherwise runs an equivalent NumPy
    stratified bootstrap (resampling runs with replacement per task column).
    """
    scores_2d = np.asarray(scores_2d, dtype=np.float64)
    try:
        from rliable import library as rly
        from rliable import metrics as rmetrics

        agg_fn = lambda x: np.array([
            rmetrics.aggregate_iqm(x),
            rmetrics.aggregate_mean(x),
            rmetrics.aggregate_median(x),
            rmetrics.aggregate_optimality_gap(x),
        ])
        pts, cis = rly.get_interval_estimates({"m": scores_2d}, agg_fn, reps=reps)
        p, ci = pts["m"], cis["m"]
        names = ("iqm", "mean", "median", "opt_gap")
        return {n: (float(p[i]), float(ci[0, i]), float(ci[1, i])) for i, n in enumerate(names)}
    except ImportError:
        pass

    rng = np.random.default_rng(seed)
    n_runs, n_tasks = scores_2d.shape
    boot = np.empty((reps, 4), dtype=np.float64)
    col_idx = np.arange(n_tasks)[None, :]
    for r in range(reps):
        row_idx = rng.integers(0, n_runs, size=(n_runs, n_tasks))
        sample = scores_2d[row_idx, col_idx]
        boot[r, 0] = _iqm(sample)
        boot[r, 1] = float(np.mean(sample))
        boot[r, 2] = float(np.median(np.mean(sample, axis=0)))
        boot[r, 3] = _optimality_gap(sample)

    point = (
        _iqm(scores_2d),
        float(np.mean(scores_2d)),
        float(np.median(np.mean(scores_2d, axis=0))),
        _optimality_gap(scores_2d),
    )
    lo = np.quantile(boot, alpha / 2.0, axis=0)
    hi = np.quantile(boot, 1.0 - alpha / 2.0, axis=0)
    names = ("iqm", "mean", "median", "opt_gap")
    return {n: (point[i], float(lo[i]), float(hi[i])) for i, n in enumerate(names)}


def aggregate(
    nfs_root: Path,
    references: dict[str, list[float]] | None = None,
    *,
    reps: int = 5000,
) -> tuple[list[dict[str, Any]], dict[str, np.ndarray]]:
    results_dir = nfs_root / "results"
    fixed_refs, provenance = _discover_reset_references(results_dir)
    if references is not None and references != fixed_refs:
        raise ValueError("Provided references do not match the admitted Wave 0 reset references")
    references = fixed_refs
    rows: list[dict[str, Any]] = []
    rliable_export: dict[str, np.ndarray] = {}

    for done_path in sorted(results_dir.glob("*/DONE.json")):
        done = json.loads(done_path.read_text(encoding="utf-8"))
        if done.get("status") != "completed":
            continue
        job_dir = done_path.parent
        spec = json.loads((job_dir / "job_spec.json").read_text(encoding="utf-8"))
        metrics = np.load(job_dir / "metrics.npz")
        R_raw = metrics["eval_return"]  # (num_seeds, num_phases, num_eval_tasks)
        n_seeds, n_phases, n_tasks = R_raw.shape
        diag_len = min(n_phases, n_tasks)
        ddof = 1 if n_seeds > 1 else 0

        normalized = spec["suite"] in references
        normalized_fields = dict.fromkeys((
            "eop_mean", "eop_sd", "fr_mean", "fr_sd",
            "eop_iqm", "eop_iqm_ci_lo", "eop_iqm_ci_hi", "eop_opt_gap",
            "fr_iqm", "fr_iqm_ci_lo", "fr_iqm_ci_hi", "fr_opt_gap",
        ))
        if normalized:
            R_use = _normalize_matrix(R_raw, np.asarray(references[spec["suite"]]), spec["suite"])
            key_prefix = f"{spec['suite']}__{spec['regime']}__{spec['method']}__{spec['job_id']}"
            for metric, scores in (
                ("eop", R_use[:, np.arange(diag_len), np.arange(diag_len)]),
                ("fr", R_use[:, -1, :]),
            ):
                rliable_export[f"{key_prefix}__{metric}"] = scores.astype(np.float32)
                stats = stratified_bootstrap_ci(scores, reps=reps)
                iqm, lo, hi = stats["iqm"]
                seed_scores = scores.mean(axis=1)
                normalized_fields.update({
                    f"{metric}_mean": round(float(seed_scores.mean()), 4),
                    f"{metric}_sd": round(float(seed_scores.std(ddof=ddof)), 4),
                    f"{metric}_iqm": round(iqm, 4),
                    f"{metric}_iqm_ci_lo": round(lo, 4),
                    f"{metric}_iqm_ci_hi": round(hi, 4),
                    f"{metric}_opt_gap": round(stats["opt_gap"][0], 4),
                })
        raw_eop_seed = np.mean(R_raw[:, np.arange(diag_len), np.arange(diag_len)], axis=-1)
        raw_fr_seed = np.mean(R_raw[:, -1, :], axis=-1)

        rows.append({
            "wave": spec["wave"],
            "job_id": spec["job_id"],
            "suite": spec["suite"],
            "regime": spec["regime"],
            "method": spec["method"],
            "num_seeds": n_seeds,
            "normalized": normalized,
            **dict.fromkeys(("reference_job_id", "reference_config_hash", "reference_metrics_sha256")),
            **provenance.get(spec["suite"], {}),
            "raw_eop_mean": round(float(np.mean(raw_eop_seed)), 4),
            "raw_eop_sd": round(float(np.std(raw_eop_seed, ddof=ddof)), 4),
            "raw_fr_mean": round(float(np.mean(raw_fr_seed)), 4),
            "raw_fr_sd": round(float(np.std(raw_fr_seed, ddof=ddof)), 4),
            **normalized_fields,
            "elapsed_sec": done.get("elapsed_sec", ""),
            "host": done.get("host", ""),
        })

    rows.sort(key=lambda r: (r["wave"], r["suite"], r["regime"], r["method"], r["job_id"]))
    return rows, rliable_export


def main():
    parser = argparse.ArgumentParser(description="Aggregate Schema v2 metrics.npz with rliable Stratified Bootstrap CIs.")
    parser.add_argument("--nfs-root", required=True)
    parser.add_argument("--output", default="summary_table.csv")
    parser.add_argument("--rliable-out", default="rliable_scores.npz")
    parser.add_argument("--reference-json", default=None)
    parser.add_argument("--bootstrap-reps", type=int, default=5000)
    args = parser.parse_args()

    refs = json.loads(Path(args.reference_json).read_text(encoding="utf-8")) if args.reference_json else None
    rows, rliable_export = aggregate(Path(args.nfs_root), refs, reps=args.bootstrap_reps)
    if not rows:
        print("No completed DONE.json jobs found.")
        return

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    np.savez_compressed(args.rliable_out, **rliable_export)
    print(f"Aggregated {len(rows)} jobs -> {out} and {args.rliable_out}")
    for r in rows[:20]:
        if not r["normalized"]:
            print(f"  W{r['wave']} | {r['job_id']:30s} | normalization pending")
            continue
        print(
            f"  W{r['wave']} | {r['job_id']:30s} | "
            f"EoP IQM={r['eop_iqm']:.3f} [{r['eop_iqm_ci_lo']:.3f}, {r['eop_iqm_ci_hi']:.3f}] | "
            f"FR IQM={r['fr_iqm']:.3f} [{r['fr_iqm_ci_lo']:.3f}, {r['fr_iqm_ci_hi']:.3f}]"
        )


if __name__ == "__main__":
    main()
