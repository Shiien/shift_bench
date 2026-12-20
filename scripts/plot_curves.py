"""Plot and export rliable-style training return curves from Schema v2 metrics.npz.

Reads ``train_frames`` and ``train_return`` (num_seeds, num_points) from all
completed jobs under ``${NFS_ROOT}/results/``, computes per-timestep IQM + 95%
bootstrap CI (and Mean ± SD), saves one PNG/PDF figure per (suite, regime),
and exports a tidy ``training_curves.csv`` for LaTeX/PGFPlots.
"""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _iqm_1d(vals: np.ndarray) -> np.ndarray:
    """IQM along axis 0 (seeds) for array of shape (..., num_seeds, T)."""
    s = np.sort(vals, axis=-2)
    n = s.shape[-2]
    ranks = np.arange(n, dtype=np.float64)
    weights = np.clip(
        np.minimum(ranks + 1, 0.75 * n) - np.maximum(ranks, 0.25 * n),
        0.0,
        None,
    )
    return np.sum(s * weights[:, None], axis=-2) / weights.sum()


def _smooth(arr: np.ndarray, window: int) -> np.ndarray:
    if window <= 1 or arr.shape[-1] < window:
        return arr
    kernel = np.ones(window, dtype=np.float64) / window
    return np.apply_along_axis(lambda x: np.convolve(x, kernel, mode="same"), -1, arr)


def _bootstrap_curve(
    curves: np.ndarray, *, reps: int = 1000, alpha: float = 0.05, seed: int = 0
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute IQM, 95% bootstrap CI (lo, hi), Mean, and sample SD along seed axis."""
    curves = np.asarray(curves, dtype=np.float64)  # (num_seeds, T)
    n_seeds, _ = curves.shape
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_seeds, size=(reps, n_seeds))
    boot_iqm = _iqm_1d(curves[idx])  # (reps, T)
    iqm = _iqm_1d(curves)
    lo = np.quantile(boot_iqm, alpha / 2.0, axis=0)
    hi = np.quantile(boot_iqm, 1.0 - alpha / 2.0, axis=0)
    mean = np.mean(curves, axis=0)
    sd = np.std(curves, axis=0, ddof=1 if n_seeds > 1 else 0)
    return iqm, lo, hi, mean, sd


def main():
    parser = argparse.ArgumentParser(description="Export and plot training return curves from NFS metrics.npz.")
    parser.add_argument("--nfs-root", required=True)
    parser.add_argument("--out-dir", default="plots/training_curves")
    parser.add_argument("--smooth", type=int, default=1, help="Moving-average window over logged points")
    parser.add_argument("--bootstrap-reps", type=int, default=1000)
    parser.add_argument("--format", default="png", choices=["png", "pdf"])
    args = parser.parse_args()

    results_dir = Path(args.nfs_root) / "results"
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    grouped = defaultdict(list)
    for done_path in sorted(results_dir.glob("*/DONE.json")):
        done = json.loads(done_path.read_text(encoding="utf-8"))
        if done.get("status") != "completed":
            continue
        job_dir = done_path.parent
        spec = json.loads((job_dir / "job_spec.json").read_text(encoding="utf-8"))
        m = np.load(job_dir / "metrics.npz")
        grouped[(spec["suite"], spec["regime"])].append((spec["method"], m["train_frames"], m["train_return"]))

    if not grouped:
        print("No completed DONE.json jobs found.")
        return

    csv_rows = []
    for (suite, regime), entries in sorted(grouped.items()):
        fig, ax = plt.subplots(figsize=(7.5, 4.5), dpi=180)
        for method, frames, returns in sorted(entries, key=lambda e: e[0]):
            smoothed = _smooth(returns.astype(np.float64), args.smooth)
            iqm, lo, hi, mean, sd = _bootstrap_curve(smoothed, reps=args.bootstrap_reps)
            x_m = frames.astype(np.float64) / 1e6
            ax.plot(x_m, iqm, label=method, linewidth=1.8)
            ax.fill_between(x_m, lo, hi, alpha=0.18)
            for t in range(len(frames)):
                csv_rows.append({
                    "suite": suite,
                    "regime": regime,
                    "method": method,
                    "frame": int(frames[t]),
                    "iqm": round(float(iqm[t]), 4),
                    "ci_lo": round(float(lo[t]), 4),
                    "ci_hi": round(float(hi[t]), 4),
                    "mean": round(float(mean[t]), 4),
                    "sd": round(float(sd[t]), 4),
                })

        ax.set_title(f"{suite} — {regime} (Training Return IQM ± 95% Bootstrap CI)")
        ax.set_xlabel("Environment Frames (Millions)")
        ax.set_ylabel("Training Episode Return (IQM)")
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.legend(frameon=False, ncol=2, fontsize=8)
        fig.tight_layout()
        fig_path = out_dir / f"{suite}_{regime}_train_curves.{args.format}"
        fig.savefig(fig_path)
        plt.close(fig)
        print(f"Saved {fig_path}")

    csv_path = out_dir / "training_curves.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(csv_rows[0].keys()))
        writer.writeheader()
        writer.writerows(csv_rows)
    print(f"Exported {len(csv_rows)} curve points -> {csv_path}")


if __name__ == "__main__":
    main()
