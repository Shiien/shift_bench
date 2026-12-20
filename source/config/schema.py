"""Minimal PQN-only configuration schema with L40S-friendly defaults."""

from dataclasses import dataclass, field
from enum import Enum
from typing import Any

NAVIGATION_CRAFTAX_NAME = "Navigation-Craftax-Symbolic-v1"


class ObservationLayout(str, Enum):
    NHWC = "nhwc"
    VECTOR = "vector"


@dataclass(frozen=True)
class NavigationCraftaxTaskConfig:
    target_achievements: tuple[int, ...] = ()
    player_level: int = 0
    task_id: int | None = None


@dataclass(frozen=True)
class NavigationCraftaxStaticConfig:
    map_size: tuple[int, int] | None = None
    max_timesteps: int | None = None
    max_melee_mobs: int = 0
    max_ranged_mobs: int = 0
    max_passive_mobs: int = 0
    remove_stone: bool = False
    remove_ores: bool = False
    remove_water: bool = False
    remove_trees: bool = False
    forbid_ascend: bool = False
    lock_player_level: bool = False
    use_original_reward: bool = False
    optimistic_reset_ratio: int | None = 16


@dataclass(frozen=True)
class NavigationCraftaxConfig:
    task: NavigationCraftaxTaskConfig = field(default_factory=NavigationCraftaxTaskConfig)
    static: NavigationCraftaxStaticConfig = field(default_factory=NavigationCraftaxStaticConfig)


@dataclass(frozen=True)
class EnvironmentConfig:
    name: str = "Craftax-Symbolic-v1"
    observation_layout: ObservationLayout = ObservationLayout.VECTOR
    action_mask: tuple[bool, ...] | None = None
    global_to_local: tuple[int, ...] | None = None
    local_action_names: tuple[str, ...] | None = None
    navigation: NavigationCraftaxConfig | None = None
    max_steps_in_episode: int | None = None


@dataclass(frozen=True)
class RolloutConfig:
    num_envs: int = 256
    num_steps: int = 32
    num_updates: int = 1000
    num_updates_decay: int = 1000
    num_epochs: int = 2
    num_minibatches: int = 4
    gamma: float = 0.99

    @property
    def transitions_per_update(self) -> int:
        return self.num_envs * self.num_steps


@dataclass(frozen=True)
class OptimizerConfig:
    learning_rate: float = 3e-4
    max_grad_norm: float = 1.0
    linear_decay: bool = True


@dataclass(frozen=True)
class PQNConfig:
    td_lambda: float = 0.65
    eps_start: float = 1.0
    eps_finish: float = 0.05
    eps_decay: float = 0.2


@dataclass(frozen=True)
class ModelConfig:
    hidden_size: int = 256
    encoder_layers: int = 2
    input_renorm: bool = False
    add_last_reward: bool = False
    phase_id_count: int = 0
    task_head_slots: tuple[int, ...] = ()
    minatar_channels: int = 8
    bf16_compute: bool = True


@dataclass(frozen=True)
class TrainConfig:
    environment: EnvironmentConfig = field(default_factory=EnvironmentConfig)
    rollout: RolloutConfig = field(default_factory=RolloutConfig)
    optimizer: OptimizerConfig = field(default_factory=OptimizerConfig)
    pqn: PQNConfig = field(default_factory=PQNConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    phase_id: int = 0
    cache_dir: str = ".jax_cache"
    method: str = "baseline"
    method_kwargs: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ContinualTask:
    name: str
    config: TrainConfig
    num_updates: int
    world_index: int | None = None


@dataclass(frozen=True)
class ContinualSchedule:
    tasks: tuple[ContinualTask, ...]
    continuous_mode: bool = False  # True = skip on_phase_end (task-agnostic)
    eval_max_steps: int = 1000
    suite: str = ""
    regime: str = "TIL"
    job_id: str = ""
