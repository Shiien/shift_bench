"""JSON/dict config loader supporting raw TrainConfig and multi-phase worker job_spec.json."""

import json
import math
from dataclasses import asdict, fields, is_dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Type, TypeVar

from source.config.schema import (
    NAVIGATION_CRAFTAX_NAME,
    ContinualSchedule,
    ContinualTask,
    EnvironmentConfig,
    ModelConfig,
    NavigationCraftaxConfig,
    NavigationCraftaxStaticConfig,
    NavigationCraftaxTaskConfig,
    ObservationLayout,
    OptimizerConfig,
    PQNConfig,
    RolloutConfig,
    TrainConfig,
)

T = TypeVar("T")

MINATAR_GAME_SLOTS = (0, 1, 0, 1, 2, 0, 1, 2, 3)
MINATAR_SEQUENCE = (
    ("Breakout-MinAtar", 3),
    ("Freeway-MinAtar", 3),
    ("Breakout-MinAtar", 3),
    ("Freeway-MinAtar", 3),
    ("SpaceInvaders-MinAtar", 4),
    ("Breakout-MinAtar", 3),
    ("Freeway-MinAtar", 3),
    ("SpaceInvaders-MinAtar", 4),
    ("Asterix-MinAtar", 5),
)
DR_ACHIEVEMENTS = (0, 3, 4, 2, 7, 11, 15, 9, 1, 17, 5, 6)
CR_ACHIEVEMENTS = (0, 1, 5, 9, 17, 6, 8, 10, 12, 13, 14, 16)
SUITE_FRAMES_PER_PHASE = {
    "minatar": 15_000_000,
    "task_incremental_12": 20_000_000,
    "compositional": 20_000_000,
    "domain_incremental_8": 20_000_000,
}


def _minatar_action_spec(local_count: int) -> tuple[tuple[bool, ...], tuple[int, ...]]:
    mask = tuple(i < local_count for i in range(5))
    g2l = tuple(i if i < local_count else -1 for i in range(5))
    return mask, g2l


def _craftax_action_spec() -> tuple[tuple[bool, ...], tuple[int, ...]]:
    return (True,) * 43, tuple(range(43))


def _build(cls: Type[T], data: dict[str, Any] | None) -> T:
    if data is None:
        return cls()
    valid = {f.name for f in fields(cls)}
    unknown = set(data) - valid
    if unknown:
        raise ValueError(f"Unknown fields for {cls.__name__}: {sorted(unknown)}")
    return cls(**data)


def _build_phase_config(
    spec: dict[str, Any],
    *,
    phase_index: int,
    phase_count: int,
    env_name: str,
    layout: ObservationLayout,
    action_mask: tuple[bool, ...],
    global_to_local: tuple[int, ...],
    navigation: NavigationCraftaxConfig | None,
    eps_finish: float,
    eps_decay: float,
    num_updates: int,
) -> TrainConfig:
    suite = spec["suite"]
    regime = spec.get("regime", "TIL")
    method = spec.get("method", "baseline")
    extra = dict(spec.get("extra") or {})
    num_envs = int(spec.get("num_envs", 128 if suite == "minatar" else 256))
    bf16 = bool(spec.get("bf16_compute", True))

    is_til = regime == "TIL"
    phase_id_count = phase_count if is_til else 0
    task_head_slots: tuple[int, ...] = ()
    if is_til and (extra.get("multi_head") or method == "multi_head"):
        task_head_slots = MINATAR_GAME_SLOTS if suite == "minatar" else tuple(range(phase_count))

    is_online = regime == "Online"
    pqn_cfg = PQNConfig(
        eps_start=0.01 if is_online else 1.0,
        eps_finish=0.01 if is_online else eps_finish,
        eps_decay=1.0 if is_online else eps_decay,
    )

    total_updates = num_updates * phase_count
    method_kwargs: dict[str, Any] = {}
    if is_online and "ewc" in method.split("+"):
        method_kwargs["ewc"] = {
            "consolidation_interval": extra.get("ewc_consolidation_interval", 1024),
        }
    if "cb" in method.split("+") or "replacement" in method.split("+"):
        method_kwargs["replacement"] = {
            "maturity_threshold": max(1, int(total_updates * 0.1)),
            "reset_frequency": max(1, int(total_updates * 0.05)),
            "reset_fraction": float(extra.get("reset_fraction", 0.2)),
            "protocol": str(extra.get("cb_protocol", "encoder-unit-replacement-v2")),
        }
    if "replay" in method:
        method_kwargs["replay"] = {
            "buffer": {
                "capacity": int(extra.get("replay_capacity", 10_000)),
                "sample_batch_size": int(extra.get("replay_batch_size", 64)),
                "min_size": int(extra.get("replay_min_size", 256)),
                "add_per_update": int(extra.get("replay_add_per_update", 64)),
            }
        }
    if any(k in method for k in ("dceo", "diayn", "metra")):
        method_kwargs[method.split("+")[0]] = {
            "num_options": int(extra.get("num_options", 8)),
            "termination_prob": float(extra.get("termination_prob", 0.2)),
            "max_option_steps": int(extra.get("max_option_steps", 8)),
        }
        if method.split("+")[0] == "dceo" and "dceo_direction_mapping" in extra:
            method_kwargs["dceo"]["direction_mapping"] = extra["dceo_direction_mapping"]
        if method.startswith("dceo") and "rep_dim" in extra:
            method_kwargs[method.split("+")[0]]["rep_dim"] = int(extra["rep_dim"])

    return TrainConfig(
        environment=EnvironmentConfig(
            name=env_name,
            observation_layout=layout,
            action_mask=action_mask,
            global_to_local=global_to_local,
            navigation=navigation,
            max_steps_in_episode=(
                extra.get("freeway_max_steps_in_episode")
                if env_name == "Freeway-MinAtar"
                else None
            ),
        ),
        rollout=RolloutConfig(
            num_envs=num_envs,
            num_steps=int(extra.get("num_steps", 32)),
            num_updates=num_updates,
            num_updates_decay=num_updates,
        ),
        optimizer=OptimizerConfig(linear_decay=not is_online),
        pqn=pqn_cfg,
        model=ModelConfig(
            phase_id_count=phase_id_count,
            task_head_slots=task_head_slots,
            minatar_channels=8,
            bf16_compute=bf16,
        ),
        phase_id=phase_index if is_til else 0,
        method=method,
        method_kwargs=method_kwargs,
    )


def job_spec_to_schedule(spec: dict[str, Any]) -> ContinualSchedule:
    """Expand a worker ``job_spec.json`` into its full multi-phase ContinualSchedule."""
    suite = spec["suite"]
    regime = spec.get("regime", "TIL")
    extra = dict(spec.get("extra") or {})
    capacities = extra.get("mob_capacities", {})
    if "mob_capacities" in extra:
        fields = {"max_melee_mobs", "max_ranged_mobs", "max_passive_mobs"}
        if (suite == "minatar" or not isinstance(capacities, dict)
                or set(capacities) != fields
                or any(type(n) is not int or n < 0 for n in capacities.values())):
            raise ValueError(f"Invalid Craftax mob capacities: {capacities!r}")
    reset_ratio = spec.get("optimistic_reset_ratio", 8 if suite == "minatar" else 16)
    num_envs = int(spec.get("num_envs", 128 if suite == "minatar" else 256))
    num_steps = int(extra.get("num_steps", 32))
    frames_per_phase = int(extra.get("frames_per_phase", SUITE_FRAMES_PER_PHASE[suite]))
    num_updates = int(extra["num_updates"]) if "num_updates" in extra else math.ceil(frames_per_phase / (num_envs * num_steps))
    tasks: list[ContinualTask] = []

    if suite == "minatar":
        phase_count = len(MINATAR_SEQUENCE)
        for i, (game_name, local_actions) in enumerate(MINATAR_SEQUENCE):
            mask, g2l = _minatar_action_spec(local_actions)
            cfg = _build_phase_config(
                spec,
                phase_index=i,
                phase_count=phase_count,
                env_name=game_name,
                layout=ObservationLayout.NHWC,
                action_mask=mask,
                global_to_local=g2l,
                navigation=None,
                eps_finish=0.01,
                eps_decay=0.5,
                num_updates=num_updates,
            )
            tasks.append(ContinualTask(name=f"phase_{i}_{game_name}", config=cfg, num_updates=num_updates, world_index=MINATAR_GAME_SLOTS[i]))
    elif suite in ("task_incremental_12", "compositional", "domain_incremental_8"):
        mask, g2l = _craftax_action_spec()
        phase_count = 8 if suite == "domain_incremental_8" else 12
        for i in range(phase_count):
            if suite == "task_incremental_12":
                nav_task = NavigationCraftaxTaskConfig(target_achievements=(DR_ACHIEVEMENTS[i],), player_level=0, task_id=i)
                use_orig = False
            elif suite == "compositional":
                nav_task = NavigationCraftaxTaskConfig(target_achievements=CR_ACHIEVEMENTS[: i + 1], player_level=0, task_id=i)
                use_orig = False
            else:
                nav_task = NavigationCraftaxTaskConfig(target_achievements=(), player_level=i, task_id=i)
                use_orig = True
            nav = NavigationCraftaxConfig(
                task=nav_task,
                static=NavigationCraftaxStaticConfig(
                    **capacities,
                    use_original_reward=use_orig,
                    optimistic_reset_ratio=reset_ratio,
                ),
            )
            cfg = _build_phase_config(
                spec,
                phase_index=i,
                phase_count=phase_count,
                env_name=NAVIGATION_CRAFTAX_NAME,
                layout=ObservationLayout.VECTOR,
                action_mask=mask,
                global_to_local=g2l,
                navigation=nav,
                eps_finish=0.005,
                eps_decay=0.1,
                num_updates=num_updates,
            )
            tasks.append(ContinualTask(name=f"phase_{i}", config=cfg, num_updates=num_updates, world_index=i))
    else:
        raise ValueError(f"Unsupported suite in job_spec: {suite!r}")

    return ContinualSchedule(
        tasks=tuple(tasks),
        continuous_mode=(regime == "Online"),
        eval_max_steps=int(extra.get("eval_max_steps", 1000)),
        suite=suite,
        regime=regime,
        job_id=spec.get("job_id", ""),
    )


def job_spec_to_config(spec: dict[str, Any]) -> TrainConfig:
    """Return phase-0 TrainConfig for a worker ``job_spec.json``."""
    return job_spec_to_schedule(spec).tasks[0].config


def parse_config(raw: dict[str, Any]) -> TrainConfig:
    if "job_id" in raw and "suite" in raw:
        return job_spec_to_config(raw)

    data = dict(raw)
    env_raw = dict(data.pop("environment", {}))
    if "observation_layout" in env_raw and isinstance(env_raw["observation_layout"], str):
        env_raw["observation_layout"] = ObservationLayout(env_raw["observation_layout"])
    if "action_mask" in env_raw and env_raw["action_mask"] is not None:
        env_raw["action_mask"] = tuple(bool(x) for x in env_raw["action_mask"])
    if "global_to_local" in env_raw and env_raw["global_to_local"] is not None:
        env_raw["global_to_local"] = tuple(int(x) for x in env_raw["global_to_local"])
    if "local_action_names" in env_raw and env_raw["local_action_names"] is not None:
        env_raw["local_action_names"] = tuple(env_raw["local_action_names"])
    if env_raw.get("navigation") is not None:
        nav = dict(env_raw["navigation"])
        task_raw = dict(nav.pop("task", {}))
        if "target_achievements" in task_raw:
            task_raw["target_achievements"] = tuple(int(x) for x in task_raw["target_achievements"])
        static_raw = dict(nav.pop("static", {}))
        if static_raw.get("map_size") is not None:
            static_raw["map_size"] = tuple(int(x) for x in static_raw["map_size"])
        env_raw["navigation"] = NavigationCraftaxConfig(
            task=_build(NavigationCraftaxTaskConfig, task_raw),
            static=_build(NavigationCraftaxStaticConfig, static_raw),
        )

    model_raw = dict(data.pop("model", {}))
    if "task_head_slots" in model_raw:
        model_raw["task_head_slots"] = tuple(int(x) for x in model_raw["task_head_slots"])

    cfg = TrainConfig(
        environment=_build(EnvironmentConfig, env_raw),
        rollout=_build(RolloutConfig, data.pop("rollout", None)),
        optimizer=_build(OptimizerConfig, data.pop("optimizer", None)),
        pqn=_build(PQNConfig, data.pop("pqn", None)),
        model=_build(ModelConfig, model_raw),
        **data,
    )
    if cfg.rollout.num_envs % cfg.rollout.num_minibatches != 0:
        raise ValueError("rollout.num_minibatches must divide rollout.num_envs")
    return cfg


def load_config(path: str | Path) -> TrainConfig:
    return parse_config(json.loads(Path(path).read_text(encoding="utf-8")))


def load_schedule(path: str | Path) -> ContinualSchedule:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if "job_id" in raw and "suite" in raw:
        return job_spec_to_schedule(raw)
    tasks = tuple(
        ContinualTask(
            name=t["name"],
            config=parse_config(t["config"]),
            num_updates=int(t["num_updates"]),
            world_index=t.get("world_index"),
        )
        for t in raw["tasks"]
    )
    return ContinualSchedule(
        tasks=tasks,
        continuous_mode=bool(raw.get("continuous_mode", False)),
        eval_max_steps=int(raw.get("eval_max_steps", 1000)),
        suite=raw.get("suite", ""),
        regime=raw.get("regime", "TIL"),
        job_id=raw.get("job_id", ""),
    )


def to_dict(obj: Any) -> Any:
    if is_dataclass(obj):
        return {k: to_dict(v) for k, v in asdict(obj).items()}
    if isinstance(obj, Enum):
        return obj.value
    if isinstance(obj, (list, tuple)):
        return [to_dict(v) for v in obj]
    if isinstance(obj, dict):
        return {k: to_dict(v) for k, v in obj.items()}
    return obj
