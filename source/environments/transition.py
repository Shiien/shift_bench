"""Minimal environment transition contracts, disk cache, and batched optimistic reset."""

from dataclasses import dataclass
from typing import Any, Dict, Mapping, Protocol, Tuple

import jax
import jax.numpy as jnp
from flax import struct

FINAL_OBSERVATION_KEY = "final_observation"
FINAL_OBSERVATION_VALID_KEY = "_final_observation"


def enable_compilation_cache(
    cache_dir: str = ".jax_cache",
    *,
    min_compile_time_secs: float = 0.0,
) -> None:
    """Persist XLA executables and GPU fusion kernels to disk across runs."""
    jax.config.update("jax_compilation_cache_dir", cache_dir)
    jax.config.update("jax_persistent_cache_min_entry_size_bytes", -1)
    jax.config.update(
        "jax_persistent_cache_min_compile_time_secs", min_compile_time_secs
    )
    jax.config.update(
        "jax_persistent_cache_enable_xla_caches",
        "xla_gpu_per_fusion_kernels",
    )


class Environment(Protocol):
    """Minimal batched functional environment contract."""

    def reset(self, rng: jax.Array) -> Tuple[jax.Array, Any]:
        ...

    def step(
        self,
        rng: jax.Array,
        state: Any,
        action: jax.Array,
    ) -> Tuple[jax.Array, Any, jax.Array, jax.Array, Dict[str, Any]]:
        ...


@dataclass(frozen=True)
class TransitionCapabilities:
    """Static guarantees made by an environment adapter."""

    distinguishes_termination_and_truncation: bool
    reports_true_truncation: bool
    supports_truncation_bootstrap: bool
    reads_final_observation_info: bool


LEGACY_DONE_CAPABILITIES = TransitionCapabilities(False, False, False, True)
TIME_LIMIT_CAPABILITIES = TransitionCapabilities(True, True, True, True)


@struct.dataclass
class EnvironmentStep:
    """Normalized post-step data with independent episode-end semantics."""

    observation: Any
    environment_state: Any
    reward_channels: Any
    terminated: Any
    truncated: Any
    discount: Any
    reset: Any
    bootstrap_observation: Any


Transition = EnvironmentStep


def _reward_channels(reward: Any, reward_is_channels: bool) -> jax.Array:
    reward = jnp.asarray(reward, dtype=jnp.float32)
    if reward_is_channels:
        if reward.ndim < 2:
            raise ValueError("explicit reward channels require shape [batch, channels]")
        return reward
    if reward.ndim < 1:
        raise ValueError("reward requires a leading batch dimension")
    return reward[..., None]


def _bootstrap_observation(observation: jax.Array, done: jax.Array, info: Any) -> jax.Array:
    if not isinstance(info, Mapping) or FINAL_OBSERVATION_KEY not in info:
        return observation
    final_obs = jnp.asarray(info[FINAL_OBSERVATION_KEY], dtype=observation.dtype)
    valid = done
    if FINAL_OBSERVATION_VALID_KEY in info:
        valid = jnp.asarray(info[FINAL_OBSERVATION_VALID_KEY], dtype=jnp.bool_) & done
    expanded = valid.reshape(valid.shape + (1,) * (observation.ndim - valid.ndim))
    return jnp.where(expanded, final_obs, observation)


def normalize_legacy_step(
    step_result: tuple[Any, Any, Any, Any, Any],
    *,
    reward_is_channels: bool = False,
) -> EnvironmentStep:
    """Map a five-tuple step output into EnvironmentStep without upcasting obs."""
    observation, environment_state, reward, done, info = step_result
    observation = jnp.asarray(observation)
    done = jnp.asarray(done, dtype=jnp.bool_)
    reward_channels = _reward_channels(reward, reward_is_channels)
    truncated = jnp.zeros_like(done)
    if isinstance(info, Mapping) and "truncated" in info:
        if FINAL_OBSERVATION_KEY not in info:
            raise ValueError("truncation metadata requires a pre-reset final_observation")
        truncated = jnp.asarray(info["truncated"], dtype=jnp.bool_) & done
    terminated = done & ~truncated
    return EnvironmentStep(
        observation=observation,
        environment_state=environment_state,
        reward_channels=reward_channels,
        terminated=terminated,
        truncated=truncated,
        discount=(~terminated).astype(jnp.float32),
        reset=done,
        bootstrap_observation=_bootstrap_observation(observation, done, info),
    )


def optimistic_reset_indices(done: jax.Array, num_resets: int) -> jax.Array:
    """Assign unique reset pool slots via O(N) prefix sum (no sorting/RNG)."""
    return (jnp.cumsum(done, dtype=jnp.int32) - 1) % num_resets


def select_reset(done: jax.Array, on_reset: Any, on_step: Any) -> Any:
    """Select pytree leaves along the leading batch axis."""
    def _select(reset_leaf, step_leaf):
        suffix = (1,) * (reset_leaf.ndim - done.ndim)
        return jnp.where(done.reshape(done.shape + suffix), reset_leaf, step_leaf)

    return jax.tree_util.tree_map(_select, on_reset, on_step)


class OptimisticTimeLimitAutoReset:
    """Batched auto-reset with optimistic reset pool and exact truncation metadata.

    Wraps an unbatched Gymnax/Craftax environment (auto_reset=False) so world
    generation only runs for ``num_envs // optimistic_reset_ratio`` candidates
    instead of every lane on every step.
    """

    capabilities = TIME_LIMIT_CAPABILITIES

    def __init__(
        self,
        environment: Any,
        parameters: Any,
        num_envs: int,
        *,
        clock: str,
        optimistic_reset_ratio: int | None = None,
        obs_dtype: Any = jnp.bfloat16,
    ):
        if num_envs <= 0:
            raise ValueError("num_envs must be positive")
        if clock not in ("time", "timestep"):
            raise ValueError("clock must be 'time' or 'timestep'")
        if optimistic_reset_ratio is not None:
            if optimistic_reset_ratio <= 0 or num_envs % optimistic_reset_ratio:
                raise ValueError("optimistic_reset_ratio must divide num_envs")
        self.environment = environment
        self.parameters = parameters
        self.num_envs = num_envs
        self.clock = clock
        self.reset_ratio = optimistic_reset_ratio
        self.num_resets = (
            num_envs if optimistic_reset_ratio is None else num_envs // optimistic_reset_ratio
        )
        self.obs_dtype = obs_dtype
        self._step_params = (
            parameters.replace(max_steps_in_episode=jnp.iinfo(jnp.int32).max)
            if clock == "time"
            else parameters
        )

    def _cast_obs(self, obs: jax.Array) -> jax.Array:
        return obs if self.obs_dtype is None else obs.astype(self.obs_dtype)

    def reset(self, rng: jax.Array) -> Tuple[jax.Array, Any]:
        keys = jax.random.split(rng, self.num_envs)
        obs, state = jax.vmap(self.environment.reset_env, in_axes=(0, None))(
            keys, self.parameters
        )
        return self._cast_obs(obs), state

    def _step_single(self, key: jax.Array, state: Any, action: jax.Array):
        if self.clock == "time":
            final_obs, stepped, reward, terminal, info = self.environment.step_env(
                key, state, action, self._step_params
            )
            done = terminal | (stepped.time >= self.parameters.max_steps_in_episode)
        else:
            final_obs, stepped, reward, done, info = self.environment.step_env(
                key, state, action, self.parameters
            )
            without_timeout = stepped.replace(timestep=jnp.zeros_like(stepped.timestep))
            terminal = self.environment.is_terminal(without_timeout, self.parameters)
        return final_obs, stepped, reward, done, terminal, info

    def _reset_pool(self, rng: jax.Array, done: jax.Array):
        keys = jax.random.split(rng, self.num_resets)
        obs_pool, state_pool = jax.vmap(self.environment.reset_env, in_axes=(0, None))(
            keys, self.parameters
        )
        obs_pool = self._cast_obs(obs_pool)
        if self.reset_ratio is None:
            return obs_pool, state_pool
        indices = optimistic_reset_indices(done, self.num_resets)
        obs_re = obs_pool[indices]
        state_re = jax.tree_util.tree_map(lambda x: x[indices], state_pool)
        return obs_re, state_re

    def step(
        self, rng: jax.Array, state: Any, action: jax.Array
    ) -> Tuple[jax.Array, Any, jax.Array, jax.Array, Dict[str, Any]]:
        step_rng, reset_rng = jax.random.split(rng)
        step_keys = jax.random.split(step_rng, self.num_envs)
        final_obs, stepped, reward, done, terminal, info = jax.vmap(
            self._step_single, in_axes=(0, 0, 0)
        )(step_keys, state, action.astype(jnp.int32))
        final_obs = self._cast_obs(final_obs)

        reset_obs, reset_state = jax.lax.cond(
            jnp.any(done),
            lambda _: self._reset_pool(reset_rng, done),
            lambda _: (final_obs, stepped),
            operand=None,
        )
        next_state = select_reset(done, reset_state, stepped)
        next_obs = select_reset(done, reset_obs, final_obs)
        out_info = {
            **info,
            "discount": (~terminal).astype(jnp.float32),
            "truncated": done & ~terminal,
            FINAL_OBSERVATION_KEY: final_obs,
            FINAL_OBSERVATION_VALID_KEY: done,
        }
        return next_obs, next_state, reward.astype(jnp.float32), done, out_info


@struct.dataclass
class EpisodeLogState:
    """Strong-typed batched episode return/length tracker."""

    env_state: Any
    episode_returns: jax.Array
    episode_lengths: jax.Array
    returned_episode_returns: jax.Array
    returned_episode_lengths: jax.Array
    timestep: jax.Array


class BatchedLogWrapper:
    """Minimal batched episode logger without Gymnax weak_type pitfalls."""

    def __init__(self, environment: Any):
        self.environment = environment
        self.num_envs = environment.num_envs
        self.capabilities = getattr(environment, "capabilities", LEGACY_DONE_CAPABILITIES)

    def reset(self, rng: jax.Array) -> Tuple[jax.Array, EpisodeLogState]:
        obs, env_state = self.environment.reset(rng)
        zeros_f = jnp.zeros(self.num_envs, dtype=jnp.float32)
        zeros_i = jnp.zeros(self.num_envs, dtype=jnp.int32)
        return obs, EpisodeLogState(
            env_state=env_state,
            episode_returns=zeros_f,
            episode_lengths=zeros_i,
            returned_episode_returns=zeros_f,
            returned_episode_lengths=zeros_i,
            timestep=zeros_i,
        )

    def step(
        self, rng: jax.Array, state: EpisodeLogState, action: jax.Array
    ) -> Tuple[jax.Array, EpisodeLogState, jax.Array, jax.Array, Dict[str, Any]]:
        obs, env_state, reward, done, info = self.environment.step(
            rng, state.env_state, action
        )
        ep_ret = state.episode_returns + reward
        ep_len = state.episode_lengths + 1
        ret_ret = jnp.where(done, ep_ret, state.returned_episode_returns)
        ret_len = jnp.where(done, ep_len, state.returned_episode_lengths)
        timestep = state.timestep + 1
        logged = EpisodeLogState(
            env_state=env_state,
            episode_returns=jnp.where(done, jnp.float32(0.0), ep_ret),
            episode_lengths=jnp.where(done, jnp.int32(0), ep_len),
            returned_episode_returns=ret_ret,
            returned_episode_lengths=ret_len,
            timestep=timestep,
        )
        out_info = {
            **info,
            "returned_episode_returns": ret_ret,
            "returned_episode_lengths": ret_len,
            "timestep": timestep,
            "returned_episode": done,
        }
        return obs, logged, reward, done, out_info