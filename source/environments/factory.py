"""Minimal validated environment factory for L40S experiments."""

import jax.numpy as jnp

from source.actions.schedule import resolved_action_mapping
from source.config.schema import NAVIGATION_CRAFTAX_NAME, ObservationLayout, TrainConfig
from source.environments.native import (
    MINATAR_SPECS,
    create_craftax_environment,
    create_minatar_environment,
)
from source.environments.navigation_craftax import NavigationCraftaxEnvironment


def _local_action_ids(environment):
    _, mapping = resolved_action_mapping(environment)
    return tuple(sorted(value for value in mapping if value >= 0))


def _require_actions(environment, expected, name: str):
    if _local_action_ids(environment) != tuple(expected):
        raise ValueError(f"{name} has an invalid resolved local action set")


def _minatar_kind(config: TrainConfig) -> str:
    env = config.environment
    if env.observation_layout is not ObservationLayout.NHWC:
        raise ValueError("MinAtar environments require observation_layout='nhwc'")
    _require_actions(env, range(MINATAR_SPECS[env.name].action_count), env.name)
    return "minatar"


def _navigation_kind(config: TrainConfig) -> str:
    env = config.environment
    if env.observation_layout is not ObservationLayout.VECTOR:
        raise ValueError("NavigationCraftax requires observation_layout='vector'")
    static = env.navigation.static
    expected = (
        index
        for index in range(43)
        if not (
            (static.lock_player_level and index in (18, 19))
            or (static.forbid_ascend and index == 19)
        )
    )
    _require_actions(env, expected, NAVIGATION_CRAFTAX_NAME)
    return "navigation-craftax"


def _craftax_kind(config: TrainConfig) -> str:
    env = config.environment
    if env.observation_layout is not ObservationLayout.VECTOR:
        raise ValueError("Craftax environments require observation_layout='vector'")
    _require_actions(env, range(43), "Craftax symbolic")
    return "craftax"


def environment_kind(config: TrainConfig) -> str:
    """Validate layout and resolved actions before optional imports."""
    env = config.environment
    if env.action_mask is None:
        raise ValueError("standalone training requires a resolved action_mask")
    if env.name in MINATAR_SPECS:
        return _minatar_kind(config)
    if env.name == NAVIGATION_CRAFTAX_NAME:
        return _navigation_kind(config)
    if env.name == "Craftax-Symbolic-v1":
        return _craftax_kind(config)
    raise ValueError(f"unsupported environment: {env.name!r}")


def create_navigation_craftax_environment(
    config,
    num_envs: int = 256,
    *,
    default_task_id: int = 0,
    optimistic_reset_ratio: int | None = 16,
    obs_dtype=jnp.bfloat16,
) -> NavigationCraftaxEnvironment:
    """Construct NavigationCraftax with L40S-friendly defaults."""
    try:
        from source.environments.navigation_craftax_core import (
            create_navigation_craftax_core,
        )
    except ImportError as error:
        raise ImportError("Craftax is required to construct NavigationCraftax") from error
    core, parameters = create_navigation_craftax_core(config, obs_dtype=obs_dtype)
    ratio = (
        config.static.optimistic_reset_ratio
        if config.static.optimistic_reset_ratio is not None
        else (
            optimistic_reset_ratio
            if optimistic_reset_ratio is not None and num_envs % optimistic_reset_ratio == 0
            else None
        )
    )
    return NavigationCraftaxEnvironment(
        core,
        parameters,
        config,
        num_envs,
        default_task_id=default_task_id,
        optimistic_reset_ratio=ratio,
    )


def create_training_environment(
    config: TrainConfig,
    *,
    optimistic_reset_ratio: int | None = None,
    obs_dtype=jnp.bfloat16,
):
    """Create the validated training environment adapter."""
    kind = environment_kind(config)
    num_envs = config.rollout.num_envs
    if kind == "minatar":
        return create_minatar_environment(
            config.environment.name,
            num_envs,
            optimistic_reset_ratio=8 if optimistic_reset_ratio is None else optimistic_reset_ratio,
            obs_dtype=obs_dtype,
            max_steps_in_episode=config.environment.max_steps_in_episode,
        )
    if kind == "craftax":
        return create_craftax_environment(
            config.environment.name,
            num_envs,
            optimistic_reset_ratio=16 if optimistic_reset_ratio is None else optimistic_reset_ratio,
            obs_dtype=obs_dtype,
        )
    return create_navigation_craftax_environment(
        config.environment.navigation,
        num_envs,
        default_task_id=config.phase_id,
        optimistic_reset_ratio=16 if optimistic_reset_ratio is None else optimistic_reset_ratio,
        obs_dtype=obs_dtype,
    )
