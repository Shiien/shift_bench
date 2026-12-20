"""Retained multi-world wrapper for synchronous-phase continual RL on L40S.

All seeds share the same active world index at any given phase, so no traced
``active`` state or ``jax.lax.switch`` is needed. Homogeneous NavigationCraftax
worlds are stored contiguously as ``(num_worlds, num_envs, ...)`` to preserve
GDDR6 memory coalescing and allow in-place slice updates with buffer donation.
"""

from collections.abc import Mapping
from typing import Any

import jax
import jax.numpy as jnp
from flax import struct

from source.environments.transition import (
    FINAL_OBSERVATION_KEY,
    FINAL_OBSERVATION_VALID_KEY,
    LEGACY_DONE_CAPABILITIES,
    TIME_LIMIT_CAPABILITIES,
    normalize_legacy_step,
)


def _strong_arrays(tree):
    """Strip JAX weak_type once at reset so checkpoints never trigger retrace."""
    return jax.tree_util.tree_map(
        lambda x: jnp.asarray(x, dtype=jnp.asarray(x).dtype), tree
    )


@struct.dataclass
class RetainedWorldState:
    worlds: Any
    observations: Any


class RetainedWorldEnvironment:
    """Hold multiple worlds in memory and step only the synchronously active one."""

    def __init__(self, environments, *, share_navigation_kernel: bool = True):
        self.environments = tuple(environments)
        if not self.environments:
            raise ValueError("at least one world is required")
        self.capabilities = (
            TIME_LIMIT_CAPABILITIES
            if all(
                getattr(e, "capabilities", LEGACY_DONE_CAPABILITIES).reports_true_truncation
                for e in self.environments
            )
            else LEGACY_DONE_CAPABILITIES
        )
        self.num_envs = self.environments[0].num_envs
        if any(e.num_envs != self.num_envs for e in self.environments):
            raise ValueError("worlds must have the same num_envs")

        from source.environments.navigation_craftax import (
            NavigationCraftaxEnvironment,
        )

        first = self.environments[0]
        self.shared_navigation = share_navigation_kernel and all(
            type(e) is NavigationCraftaxEnvironment
            and e.config.static == first.config.static
            and e.reset_ratio == first.reset_ratio
            for e in self.environments
        )

    def reset(self, rng):
        keys = jax.random.split(rng, len(self.environments))
        if self.shared_navigation:
            from source.environments.navigation_craftax import achievement_mask

            phases = []
            for e in self.environments:
                task = e.initial_task
                phases.append(
                    (
                        achievement_mask(task.target_achievements),
                        jnp.int32(len(task.target_achievements)),
                        jnp.int32(
                            e.default_task_id if task.task_id is None else task.task_id
                        ),
                        jnp.int32(task.player_level),
                    )
                )
            phases = jax.tree_util.tree_map(lambda *xs: jnp.stack(xs), *phases)
            # Keep contiguous (num_worlds, num_envs, ...) layout; no swapaxes!
            observations, worlds = jax.vmap(
                lambda k, p: self.environments[0].reset_with_phase(k, *p)
            )(keys, phases)
            state = RetainedWorldState(_strong_arrays(worlds), observations)
            return observations[0], state

        pairs = [e.reset(k) for e, k in zip(self.environments, keys)]
        observations, worlds = zip(*pairs)
        if any(
            (o.shape, o.dtype) != (observations[0].shape, observations[0].dtype)
            for o in observations
        ):
            raise ValueError("world observations must share shape and dtype")
        state = RetainedWorldState(_strong_arrays(tuple(worlds)), tuple(observations))
        return observations[0], state

    def select(self, state: RetainedWorldState, index: int):
        """Return the cached observation for world ``index`` without resetting."""
        if type(index) is not int or not 0 <= index < len(self.environments):
            raise ValueError("world index must be an in-range Python integer")
        return state.observations[index]

    def _pack_info(self, raw):
        transition = normalize_legacy_step(raw)
        observation, world, reward, done, info = raw
        final_mask = (
            info.get(FINAL_OBSERVATION_VALID_KEY, done)
            if isinstance(info, Mapping) and FINAL_OBSERVATION_KEY in info
            else jnp.zeros_like(done)
        )
        return observation, world, reward, done, {
            "truncated": transition.truncated,
            FINAL_OBSERVATION_KEY: transition.bootstrap_observation,
            FINAL_OBSERVATION_VALID_KEY: final_mask,
        }

    def step(self, rng, state: RetainedWorldState, action, world_index: int = 0):
        """Step the active world synchronously across all seeds (no lax.switch)."""
        if self.shared_navigation:
            # Supports both Python int and scalar int32 so all phases share one XLA binary.
            world = jax.tree_util.tree_map(lambda a: a[world_index], state.worlds)
            raw = self.environments[0].step(rng, world, action)
            obs, next_world, reward, done, info = self._pack_info(raw)
            worlds = jax.tree_util.tree_map(
                lambda a, v: a.at[world_index].set(v), state.worlds, next_world
            )
            observations = state.observations.at[world_index].set(obs)
            return obs, RetainedWorldState(worlds, observations), reward, done, info

        if type(world_index) is not int or not 0 <= world_index < len(self.environments):
            raise ValueError("heterogeneous step requires an in-range Python int world_index")
        raw = self.environments[world_index].step(rng, state.worlds[world_index], action)
        obs, next_world, reward, done, info = self._pack_info(raw)
        worlds = list(state.worlds)
        observations = list(state.observations)
        worlds[world_index] = next_world
        observations[world_index] = obs
        return obs, RetainedWorldState(tuple(worlds), tuple(observations)), reward, done, info