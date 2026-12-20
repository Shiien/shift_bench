"""Minimal batched adapters for MinAtar and standard Craftax on L40S."""

from dataclasses import dataclass
from types import MappingProxyType

import jax.numpy as jnp

from source.actions.schedule import MINATAR_LOCAL_ACTION_NAMES
from source.environments.transition import (
    BatchedLogWrapper,
    FINAL_OBSERVATION_KEY,
    OptimisticTimeLimitAutoReset,
)

# Padded to 8 (up from 7) to align NHWC channels for Ada Lovelace Tensor Cores.
MAX_OBSERVATION_CHANNELS = 8
MAX_ACTIONS = 5


@dataclass(frozen=True)
class MinAtarSpec:
    observation_channels: int
    action_names: tuple[str, ...]

    @property
    def action_count(self) -> int:
        return len(self.action_names)


MINATAR_SPECS = MappingProxyType(
    {
        name: MinAtarSpec(channels, MINATAR_LOCAL_ACTION_NAMES[name])
        for name, channels in (
            ("Breakout-MinAtar", 4),
            ("Freeway-MinAtar", 7),
            ("SpaceInvaders-MinAtar", 6),
            ("Asterix-MinAtar", 4),
        )
    }
)


def _spec(game_name: str) -> MinAtarSpec:
    try:
        return MINATAR_SPECS[game_name]
    except KeyError as error:
        raise ValueError(f"unsupported MinAtar game: {game_name!r}") from error


def pad_minatar_observation(observation, game_name: str):
    """Pad the final NHWC channel axis to 8 for Tensor Core alignment."""
    observation = jnp.asarray(observation)
    spec = _spec(game_name)
    if observation.ndim < 3 or observation.shape[-3:-1] != (10, 10):
        raise ValueError("MinAtar observation must use NHWC (..., 10, 10, C)")
    if observation.shape[-1] != spec.observation_channels:
        raise ValueError(
            f"MinAtar observation expects {spec.observation_channels} channels for {game_name}"
        )
    pad_width = MAX_OBSERVATION_CHANNELS - spec.observation_channels
    if pad_width == 0:
        return observation
    padding = [(0, 0)] * observation.ndim
    padding[-1] = (0, pad_width)
    return jnp.pad(observation, padding)


def minatar_action_mask(game_name: str):
    """Return the static padded-action mask for one MinAtar game."""
    return jnp.arange(MAX_ACTIONS) < _spec(game_name).action_count


class GymnaxMinAtarEnvironment:
    """Batched MinAtar adapter with optimistic reset and 8-channel NHWC padding."""

    def __init__(self, environment, game_name: str):
        self.environment = environment
        self.game_name = game_name
        self.num_envs = environment.num_envs
        self.capabilities = environment.capabilities

    def reset(self, rng):
        obs, state = self.environment.reset(rng)
        return pad_minatar_observation(obs, self.game_name), state

    def step(self, rng, state, action):
        obs, state, reward, done, info = self.environment.step(rng, state, action)
        if FINAL_OBSERVATION_KEY in info:
            info = {
                **info,
                FINAL_OBSERVATION_KEY: pad_minatar_observation(
                    info[FINAL_OBSERVATION_KEY], self.game_name
                ),
            }
        return pad_minatar_observation(obs, self.game_name), state, reward, done, info


def create_minatar_environment(
    game_name: str,
    num_envs: int = 128,
    *,
    optimistic_reset_ratio: int | None = 8,
    obs_dtype=jnp.bfloat16,
    max_steps_in_episode: int | None = None,
) -> GymnaxMinAtarEnvironment:
    """Create a batched MinAtar adapter with optimistic auto-reset."""
    _spec(game_name)
    try:
        import gymnax
    except ImportError as error:
        raise ImportError("Gymnax is required to construct a MinAtar environment") from error
    env, params = gymnax.make(game_name)
    if max_steps_in_episode is not None:
        if type(max_steps_in_episode) is not int or max_steps_in_episode <= 0:
            raise ValueError("max_steps_in_episode must be a positive integer")
        params = params.replace(max_steps_in_episode=max_steps_in_episode)
    ratio = (
        optimistic_reset_ratio
        if optimistic_reset_ratio is not None and num_envs % optimistic_reset_ratio == 0
        else None
    )
    batched = BatchedLogWrapper(
        OptimisticTimeLimitAutoReset(
            env,
            params,
            num_envs,
            clock="time",
            optimistic_reset_ratio=ratio,
            obs_dtype=obs_dtype,
        )
    )
    return GymnaxMinAtarEnvironment(batched, game_name)


class CraftaxEnvironment:
    """Batched Craftax adapter backed by auto_reset=False + optimistic reset."""

    def __init__(self, environment):
        self.environment = environment
        self.num_envs = environment.num_envs
        self.capabilities = environment.capabilities

    def reset(self, rng):
        return self.environment.reset(rng)

    def step(self, rng, state, action):
        return self.environment.step(rng, state, action)


def create_craftax_environment(
    game_name: str = "Craftax-Symbolic-v1",
    num_envs: int = 256,
    *,
    optimistic_reset_ratio: int | None = 16,
    obs_dtype=jnp.bfloat16,
) -> CraftaxEnvironment:
    """Create a batched Craftax adapter avoiding per-lane unconditional resets."""
    try:
        from craftax.craftax_env import make_craftax_env_from_name
    except ImportError as error:
        raise ImportError("Craftax is required to construct a Craftax environment") from error
    env = make_craftax_env_from_name(game_name, auto_reset=False)
    ratio = (
        optimistic_reset_ratio
        if optimistic_reset_ratio is not None and num_envs % optimistic_reset_ratio == 0
        else None
    )
    batched = OptimisticTimeLimitAutoReset(
        env,
        env.default_params,
        num_envs,
        clock="timestep",
        optimistic_reset_ratio=ratio,
        obs_dtype=obs_dtype,
    )
    return CraftaxEnvironment(batched)


def craftax_action_mask(action_count: int = 43):
    if action_count <= 0:
        raise ValueError("action_count must be positive")
    return jnp.ones((action_count,), dtype=jnp.bool_)
