"""Generate the 106 ShiftBench PQN benchmark configurations.

The four TIL baseline-reset references are scheduled first in Wave 0.
All configurations use five independent seeds [0, 1, 2, 3, 4].
"""

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

SEEDS = [0, 1, 2, 3, 4]
SCHEDULING_KEYS = ("wave", "preferred_node", "estimated_cost", "config_hash")

NATIVE_MOB_CAPACITIES = {
    "max_melee_mobs": 3,
    "max_ranged_mobs": 2,
    "max_passive_mobs": 3,
}

SUITE_COST = {
    "task_incremental_12": 12.0,
    "compositional": 10.0,
    "domain_incremental_8": 8.0,
    "minatar": 1.0,
}

METHOD_COST = {
    "dceo+ewc": 3.2,
    "dceo": 2.8,
    "metra": 2.8,
    "diayn+replay": 2.6,
    "diayn": 2.4,
    "replay": 1.5,
    "supsup": 1.4,
    "packnet": 1.3,
    "ewc": 1.2,
    "cb": 1.1,
    "baseline": 1.0,
    "baseline_reset": 1.0,
    "multi_head": 1.0,
}

SUITE_PREFERRED_NODE = {
    "task_incremental_12": 0,
    "minatar": 0,
    "compositional": 1,
    "domain_incremental_8": 1,
}

SUITES = [
    ("Q_TI", "task_incremental_12"),
    ("Q_Com", "compositional"),
    ("Q_N2DI", "domain_incremental_8"),
    ("Q_M", "minatar"),
]

REGIME_PRIORITY = {"TIL": 1, "CIL": 2, "Online": 3}

REGIME_METHODS = {
    "TIL": ["baseline", "ewc", "cb", "packnet", "supsup", "replay", "dceo", "diayn", "metra"],
    "CIL": ["baseline", "ewc", "cb", "replay", "dceo", "diayn", "metra"],
    "Online": ["baseline", "ewc", "cb", "replay", "dceo", "diayn", "metra"],
}


def _job(
    *,
    priority: int,
    group: str,
    prefix: str,
    suite: str,
    regime: str,
    method: str,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    extra = dict(extra or {})
    suffix = extra.pop("suffix", "")
    if method != "baseline_reset":
        extra["lr_decay_scope"] = "constant" if regime == "Online" else "phase"
        if regime != "Online":
            extra["reset_pqn_optimizer_on_phase"] = True
    if suite == "minatar":
        extra.setdefault("freeway_max_steps_in_episode", 1000)
    else:
        extra.setdefault("mob_capacities", dict(NATIVE_MOB_CAPACITIES))
        if regime == "Online":
            extra["navigation_phase_transition"] = "in_place_v1"
    if method.startswith("dceo"):
        extra.setdefault("num_options", 8)
        extra["rep_dim"] = 5
        extra["dceo_rep_dim_applied"] = True
        extra["dceo_direction_mapping"] = "paired_nontrivial"
    if "replay" in method:
        extra.setdefault("replay_policy", "reservoir_uniform")

    job_id = f"{prefix}_{regime}_{method.replace('+', '_')}{suffix}"
    est_cost = round(SUITE_COST[suite] * METHOD_COST.get(method, 1.0), 2)
    payload: dict[str, Any] = {
        "job_id": job_id,
        "priority": priority,
        "group": group,
        "suite": suite,
        "regime": regime,
        "algorithm": "pqn",
        "method": method,
        "seeds": list(SEEDS),
        "num_envs": 128 if suite == "minatar" else 256,
        "bf16_compute": True,
        "optimistic_reset_ratio": 8 if suite == "minatar" else 16,
        "estimated_cost": est_cost,
        "preferred_node": SUITE_PREFERRED_NODE[suite],
        "extra": extra,
    }
    if suite == "minatar":
        payload["log_stride"] = 1
    return payload


def build_manifest(*, public_only: bool = False) -> list[dict[str, Any]]:
    jobs: list[dict[str, Any]] = []

    # 92 main grid configurations (4 suites x [9 TIL + 7 CIL + 7 Online])
    for prefix, suite in SUITES:
        for regime, methods in REGIME_METHODS.items():
            for method in methods:
                jobs.append(
                    _job(
                        priority=REGIME_PRIORITY[regime],
                        group=f"main_{regime.lower()}",
                        prefix=prefix,
                        suite=suite,
                        regime=regime,
                        method=method,
                    )
                )

    # 4 TIL reset references (Wave 0) and 4 TIL multi-head ablations
    for prefix, suite in SUITES:
        jobs.append(
            _job(
                priority=0,
                group="ablation_baseline_reset",
                prefix=f"abl_rst_{prefix}",
                suite=suite,
                regime="TIL",
                method="baseline_reset",
                extra={"reset_on_phase": True},
            )
        )
        jobs.append(
            _job(
                priority=1,
                group="ablation_multi_head",
                prefix=f"abl_mh_{prefix}",
                suite=suite,
                regime="TIL",
                method="multi_head",
                extra={"multi_head": True},
            )
        )

    # 2 DCEO option-count ablations on DR (num_options=8 is in the main grid)
    for count in (2, 4):
        jobs.append(
            _job(
                priority=4,
                group="dceo_option_count",
                prefix="Q_TI",
                suite="task_incremental_12",
                regime="TIL",
                method="dceo",
                extra={"suffix": f"_opt{count}", "num_options": count},
            )
        )

    # 4 hybrid configurations on MinAtar and ES
    for prefix, suite in (("Q_M", "minatar"), ("Q_N2DI", "domain_incremental_8")):
        for method in ("dceo+ewc", "diayn+replay"):
            jobs.append(
                _job(
                    priority=5,
                    group="hybrids",
                    prefix=prefix,
                    suite=suite,
                    regime="TIL",
                    method=method,
                )
            )

    jobs.sort(key=lambda j: (j["priority"], -j["estimated_cost"], j["job_id"]))
    for index, job in enumerate(jobs):
        del job["priority"]
        job["wave"] = index // 16
        job["config_hash"] = hashlib.sha256(
            json.dumps(job, sort_keys=True).encode("utf-8")
        ).hexdigest()[:12]
        if public_only:
            for key in SCHEDULING_KEYS:
                job.pop(key, None)
    return jobs


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate the 106 ShiftBench PQN benchmark configurations."
    )
    parser.add_argument("--output", default="configs/jobs.jsonl")
    parser.add_argument(
        "--public-only",
        action="store_true",
        help="Omit scheduling metadata (wave, preferred_node, estimated_cost, config_hash).",
    )
    args = parser.parse_args()

    jobs = build_manifest(public_only=args.public_only)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as fh:
        for job in jobs:
            fh.write(json.dumps(job, sort_keys=True) + "\n")
    print(f"Wrote {len(jobs)} job specifications to {out}")


if __name__ == "__main__":
    main()
