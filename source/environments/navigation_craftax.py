"""Batched NavigationCraftax state, reward retargeting, and optimistic reset."""

from typing import Any

import jax
import jax.numpy as jnp
from flax import struct

from source.config.schema import NavigationCraftaxConfig
from source.environments.transition import (
    FINAL_OBSERVATION_KEY,
    FINAL_OBSERVATION_VALID_KEY,
    LEGACY_DONE_CAPABILITIES,
    optimistic_reset_indices,
    select_reset,
)

NUM_ACHIEVEMENTS = 67
NUM_LEVELS = 9
DESCEND_ACTION = 18
ASCEND_ACTION = 19
NOOP_ACTION = 0


@struct.dataclass
class NavigationEnvState:
    base_state: Any
    achievement_mask: jax.Array
    num_target_achievements: jax.Array
    task_id: jax.Array
    phase_start_level: jax.Array

    @property
    def player_level(self):
        return self.base_state.player_level

    @property
    def player_position(self):
        return self.base_state.player_position


@struct.dataclass
class NavigationLogState:
    """Minimal carry state: only fields read across steps are stored."""

    env_state: NavigationEnvState
    episode_returns: jax.Array
    episode_lengths: jax.Array
    returned_episode_returns: jax.Array
    returned_episode_lengths: jax.Array
    timestep: jax.Array
    returned_episode: jax.Array


@struct.dataclass
class NavigationOutcome:
    reward: jax.Array
    done: jax.Array
    reached_goal: jax.Array
    newly_unlocked: jax.Array
    newly_unlocked_count: jax.Array
    achievements_completed: jax.Array


def achievement_mask(targets):
    """Materialize one fixed-shape target mask from integer achievement IDs."""
    mask = jnp.zeros(NUM_ACHIEVEMENTS, dtype=jnp.bool_)
    return mask.at[jnp.asarray(targets, dtype=jnp.int32)].set(True)


def navigation_action(action, forbid_ascend, lock_player_level=False):
    """Translate statically forbidden floor transitions to NOOP."""
    action = jnp.asarray(action)
    locked = jnp.asarray(lock_player_level, dtype=jnp.bool_) & (
        (action == DESCEND_ACTION) | (action == ASCEND_ACTION)
    )
    ascend = jnp.asarray(forbid_ascend, dtype=jnp.bool_) & (action == ASCEND_ACTION)
    return jnp.where(locked | ascend, jnp.asarray(NOOP_ACTION, dtype=action.dtype), action)


def navigation_outcome(
    previous, current, mask, base_reward, base_done, use_original_reward
):
    """Compute constant-per-target reward and goal termination."""
    newly_unlocked = (~previous) & current & mask
    count = jnp.sum(newly_unlocked, dtype=jnp.int32)
    completed = jnp.sum(current & mask, dtype=jnp.int32)
    original_reward = jnp.asarray(use_original_reward, dtype=jnp.bool_)
    reached_goal = ~original_reward & jnp.any(mask) & jnp.all(current | ~mask)
    reward = jnp.where(
        original_reward,
        jnp.asarray(base_reward, dtype=jnp.float32),
        count.astype(jnp.float32),
    )
    return NavigationOutcome(
        reward=reward,
        done=jnp.logical_or(reached_goal, base_done),
        reached_goal=reached_goal,
        newly_unlocked=newly_unlocked,
        newly_unlocked_count=count,
        achievements_completed=completed,
    )


def _broadcast(value, target):
    return jnp.broadcast_to(jnp.asarray(value, dtype=target.dtype), target.shape)


def _broadcast_mask(mask, target):
    mask = jnp.asarray(mask, dtype=jnp.bool_)
    if mask.shape == target.shape:
        return mask
    if mask.shape != (NUM_ACHIEVEMENTS,):
        raise ValueError("achievement_mask must have shape (67,) or state shape")
    return jnp.broadcast_to(mask, target.shape)


def _spawn_positions(base_state, levels):
    surface = jnp.asarray(base_state.map.shape[-2:], dtype=jnp.int32) // 2
    if levels.ndim == 0:
        return jnp.where(levels == 0, surface, base_state.up_ladders[levels])
    ladders = jax.vmap(lambda values, level: values[level])(
        base_state.up_ladders, levels
    )
    return jnp.where((levels == 0)[:, None], surface, ladders)


def set_navigation_phase(state, mask, num_targets, task_id, player_level):
    """Apply fixed-shape phase values without Python-state mutation or retrace."""
    wrapped = isinstance(state, NavigationLogState)
    navigation = state.env_state if wrapped else state
    level = _broadcast(player_level, navigation.phase_start_level)
    spawn = _spawn_positions(navigation.base_state, level)
    navigation = navigation.replace(
        base_state=navigation.base_state.replace(
            player_level=level, player_position=spawn
        ),
        achievement_mask=_broadcast_mask(mask, navigation.achievement_mask),
        num_target_achievements=_broadcast(num_targets, navigation.num_target_achievements),
        task_id=_broadcast(task_id, navigation.task_id),
        phase_start_level=level,
    )
    return state.replace(env_state=navigation) if wrapped else navigation


def retarget_navigation_reward(state, mask, num_targets):
    """Switch reward objectives without resetting the world or episode."""
    wrapped = isinstance(state, NavigationLogState)
    navigation = state.env_state if wrapped else state
    changed = navigation.replace(
        achievement_mask=_broadcast_mask(mask, navigation.achievement_mask),
        num_target_achievements=_broadcast(num_targets, navigation.num_target_achievements),
    )
    return state.replace(env_state=changed) if wrapped else changed


def preserve_phase_on_reset(reset_state, stepped_state):
    """Copy runtime phase identity and respawn at its authoritative floor."""
    return set_navigation_phase(
        reset_state,
        stepped_state.achievement_mask,
        stepped_state.num_target_achievements,
        stepped_state.task_id,
        stepped_state.phase_start_level,
    )


def initialize_navigation_log(state: NavigationEnvState) -> NavigationLogState:
    batch = state.task_id.shape
    zeros_f = jnp.zeros(batch, dtype=jnp.float32)
    zeros_i = jnp.zeros(batch, dtype=jnp.int32)
    zeros_b = jnp.zeros(batch, dtype=jnp.bool_)
    return NavigationLogState(
        env_state=state,
        episode_returns=zeros_f,
        episode_lengths=zeros_i,
        returned_episode_returns=zeros_f,
        returned_episode_lengths=zeros_i,
        timestep=zeros_i,
        returned_episode=zeros_b,
    )


def update_navigation_log(state: NavigationLogState, env_state, reward, done):
    ep_ret = state.episode_returns + reward
    ep_len = state.episode_lengths + 1
    return NavigationLogState(
        env_state=env_state,
        episode_returns=jnp.where(done, jnp.float32(0.0), ep_ret),
        episode_lengths=jnp.where(done, jnp.int32(0), ep_len),
        returned_episode_returns=jnp.where(done, ep_ret, state.returned_episode_returns),
        returned_episode_lengths=jnp.where(done, ep_len, state.returned_episode_lengths),
        timestep=state.timestep + 1,
        returned_episode=done,
    )


def navigation_log_info(state: NavigationLogState, transition_info, final_observation, done):
    return {
        **transition_info,
        "returned_episode_returns": state.returned_episode_returns,
        "returned_episode_lengths": state.returned_episode_lengths,
        "timestep": state.timestep,
        "returned_episode": state.returned_episode,
        FINAL_OBSERVATION_KEY: final_observation,
        FINAL_OBSERVATION_VALID_KEY: done,
    }


class NavigationCraftaxEnvironment:
    """Dense batched NavigationCraftax adapter with optimistic auto-reset."""

    def __init__(
        self,
        core,
        parameters,
        config: NavigationCraftaxConfig,
        num_envs: int,
        *,
        default_task_id: int = 0,
        optimistic_reset_ratio: int | None = None,
    ):
        if not isinstance(config, NavigationCraftaxConfig):
            raise TypeError("config must be a NavigationCraftaxConfig")
        if num_envs <= 0:
            raise ValueError("num_envs must be positive")
        ratio = (
            config.static.optimistic_reset_ratio
            if optimistic_reset_ratio is None
            else optimistic_reset_ratio
        )
        if ratio is not None and (ratio <= 0 or num_envs % ratio):
            raise ValueError("optimistic_reset_ratio must divide num_envs")
        self.capabilities = getattr(core, "capabilities", LEGACY_DONE_CAPABILITIES)
        self.core = core
        self.parameters = parameters
        self.config = config
        self.initial_task = config.task
        self.num_envs = num_envs
        self.reset_ratio = ratio
        self.num_resets = num_envs if ratio is None else num_envs // ratio
        self.default_task_id = default_task_id

    def _reset_many(self, keys):
        return jax.vmap(self.core.reset_state, in_axes=(0, None))(keys, self.parameters)

    def reset(self, rng):
        task = self.initial_task
        identifier = self.default_task_id if task.task_id is None else task.task_id
        return self.reset_with_phase(
            rng,
            achievement_mask(task.target_achievements),
            jnp.int32(len(task.target_achievements)),
            jnp.int32(identifier),
            jnp.int32(task.player_level),
        )

    def reset_with_phase(self, rng, mask, num_targets, task_id, player_level):
        """Initialize a fresh batched world with dynamic phase values."""
        keys = jax.random.split(rng, self.num_envs)
        navigation = set_navigation_phase(
            self._reset_many(keys), mask, num_targets, task_id, player_level
        )
        observation = jax.vmap(self.core.observe)(navigation)
        return observation, initialize_navigation_log(navigation)

    def retarget_reward(self, state, mask, num_targets):
        return retarget_navigation_reward(state, mask, num_targets)

    def switch_phase(self, observation, state, *, shift_floor: bool):
        """Apply the new stream phase to the live world and episode."""
        task = self.initial_task
        identifier = self.default_task_id if task.task_id is None else task.task_id
        mask = achievement_mask(task.target_achievements)
        count = len(task.target_achievements)
        if shift_floor:
            state = set_navigation_phase(state, mask, count, identifier, task.player_level)
            return jax.vmap(self.core.observe)(state.env_state), state

        state = self.retarget_reward(state, mask, count)
        navigation = state.env_state
        return observation, state.replace(
            env_state=navigation.replace(task_id=_broadcast(identifier, navigation.task_id))
        )

    def _reset_candidates(self, reset_rng, stepped, done):
        keys = jax.random.split(reset_rng, self.num_resets)
        reset_pool = self._reset_many(keys)
        if self.reset_ratio is not None:
            indices = optimistic_reset_indices(done, self.num_resets)
            reset_pool = jax.tree_util.tree_map(lambda x: x[indices], reset_pool)
        reset_state = preserve_phase_on_reset(reset_pool, stepped)
        return jax.vmap(self.core.observe)(reset_state), reset_state

    def step(self, rng, state: NavigationLogState, action):
        step_rng, reset_rng = jax.random.split(rng)
        step_keys = jax.random.split(step_rng, self.num_envs)
        final_obs, stepped, reward, done, transition_info = jax.vmap(
            self.core.step, in_axes=(0, 0, 0, None)
        )(step_keys, state.env_state, action.astype(jnp.int32), self.parameters)

        reset_obs, reset_state = jax.lax.cond(
            jnp.any(done),
            lambda _: self._reset_candidates(reset_rng, stepped, done),
            lambda _: (final_obs, stepped),
            operand=None,
        )
        next_state = select_reset(done, reset_state, stepped)
        obs = select_reset(done, reset_obs, final_obs)
        logged = update_navigation_log(state, next_state, reward, done)
        info = navigation_log_info(logged, transition_info, final_obs, done)
        return obs, logged, reward, done, info
