"""L40S-optimized vectorized FIFO & Reservoir replay buffer (BF16 obs, zero lax.scan)."""

from dataclasses import dataclass
from enum import Enum
from typing import Any

import jax
import jax.numpy as jnp
from flax import struct


class ReplacementPolicy(str, Enum):
    FIFO = "fifo"
    RESERVOIR = "reservoir"


class SamplingPolicy(str, Enum):
    UNIFORM = "uniform"
    TASK_BALANCED = "task_balanced"


@dataclass(frozen=True)
class ReplayBufferConfig:
    capacity: int
    sample_batch_size: int
    min_size: int
    add_per_update: int
    replacement: ReplacementPolicy = ReplacementPolicy.RESERVOIR
    sampling: SamplingPolicy = SamplingPolicy.UNIFORM
    num_tasks: int = 1
    obs_dtype: Any = jnp.bfloat16


@struct.dataclass
class ReplayItem:
    observation: jax.Array
    action: jax.Array
    q_values: jax.Array
    last_done: jax.Array
    last_action: jax.Array
    last_reward: jax.Array
    action_mask: jax.Array
    task_id: jax.Array
    phase_id: jax.Array
    recurrent: Any


@struct.dataclass
class ReplayBufferState:
    observation: jax.Array
    action: jax.Array
    q_values: jax.Array
    last_done: jax.Array
    last_action: jax.Array
    last_reward: jax.Array
    action_mask: jax.Array
    task_id: jax.Array
    phase_id: jax.Array
    recurrent: Any
    next_index: jax.Array
    size: jax.Array
    total_seen: jax.Array


def initialize_replay_buffer(
    config: ReplayBufferConfig,
    *,
    observation_shape: tuple[int, ...],
    action_count: int,
    recurrent_example: Any = None,
) -> ReplayBufferState:
    """Allocate buffer with BF16 observations (50% less GDDR6 VRAM & bandwidth on L40S)."""
    slots = config.num_tasks if config.sampling is SamplingPolicy.TASK_BALANCED else 1
    cap = max(1, config.capacity // slots)
    prefix = (slots, cap)
    obs_dtype = jnp.bfloat16 if config.obs_dtype is None else config.obs_dtype
    return ReplayBufferState(
        observation=jnp.zeros(prefix + tuple(observation_shape), dtype=obs_dtype),
        action=jnp.zeros(prefix, dtype=jnp.int32),
        q_values=jnp.zeros(prefix + (action_count,), dtype=jnp.float32),
        last_done=jnp.zeros(prefix, dtype=jnp.bool_),
        last_action=jnp.zeros(prefix, dtype=jnp.int32),
        last_reward=jnp.zeros(prefix, dtype=jnp.float32),
        action_mask=jnp.zeros(prefix + (action_count,), dtype=jnp.bool_),
        task_id=jnp.full(prefix, -1, dtype=jnp.int32),
        phase_id=jnp.zeros(prefix, dtype=jnp.int32),
        recurrent=jax.tree_util.tree_map(
            lambda x: jnp.zeros(prefix + x.shape, dtype=x.dtype),
            recurrent_example,
        ),
        next_index=jnp.zeros(slots, dtype=jnp.int32),
        size=jnp.zeros(slots, dtype=jnp.int32),
        total_seen=jnp.int32(0),
    )


def _scatter_write(state: ReplayBufferState, slots: jax.Array, positions: jax.Array, items: ReplayItem):
    """Single vectorized scatter kernel (replaces per-item lax.scan writes)."""
    obs = items.observation.astype(state.observation.dtype)
    rec = jax.tree_util.tree_map(
        lambda buf, val: buf.at[slots, positions].set(val.astype(buf.dtype), mode="drop"),
        state.recurrent,
        items.recurrent,
    )
    return state.replace(
        observation=state.observation.at[slots, positions].set(obs, mode="drop"),
        action=state.action.at[slots, positions].set(items.action, mode="drop"),
        q_values=state.q_values.at[slots, positions].set(items.q_values.astype(jnp.float32), mode="drop"),
        last_done=state.last_done.at[slots, positions].set(items.last_done, mode="drop"),
        last_action=state.last_action.at[slots, positions].set(items.last_action, mode="drop"),
        last_reward=state.last_reward.at[slots, positions].set(items.last_reward.astype(jnp.float32), mode="drop"),
        action_mask=state.action_mask.at[slots, positions].set(items.action_mask, mode="drop"),
        task_id=state.task_id.at[slots, positions].set(items.task_id, mode="drop"),
        phase_id=state.phase_id.at[slots, positions].set(items.phase_id, mode="drop"),
        recurrent=rec,
    )


def add_replay_items(
    state: ReplayBufferState,
    items: ReplayItem,
    config: ReplayBufferConfig,
    rng: jax.Array,
) -> ReplayBufferState:
    """Vectorized 1-shot batch FIFO or Reservoir write (zero sequential lax.scan)."""
    count = items.observation.shape[0]
    cap = state.observation.shape[1]
    offsets = jnp.arange(count, dtype=jnp.int32)

    if config.replacement is ReplacementPolicy.FIFO:
        slot = (
            jnp.clip(items.task_id[0], 0, state.size.shape[0] - 1)
            if config.sampling is SamplingPolicy.TASK_BALANCED
            else jnp.int32(0)
        )
        start = state.next_index[slot]
        positions = (start + offsets) % cap
        slots = jnp.full((count,), slot, dtype=jnp.int32)
        state = _scatter_write(state, slots, positions, items)
        return state.replace(
            next_index=state.next_index.at[slot].set((start + count) % cap),
            size=state.size.at[slot].set(jnp.minimum(state.size[slot] + count, cap)),
            total_seen=state.total_seen + count,
        )

    # Vectorized Reservoir sampling: rejected items map to out-of-bounds index `cap` (mode='drop').
    arrivals = state.total_seen + 1 + offsets
    k_acc, k_pos = jax.random.split(rng)
    not_full = arrivals <= cap
    probs = jnp.float32(cap) / arrivals.astype(jnp.float32)
    accept = not_full | (jax.random.uniform(k_acc, (count,)) < probs)
    rand_pos = jax.random.randint(k_pos, (count,), 0, cap)
    positions = jnp.where(not_full, arrivals - 1, jnp.where(accept, rand_pos, cap))
    slots = jnp.zeros((count,), dtype=jnp.int32)
    state = _scatter_write(state, slots, positions, items)
    return state.replace(
        size=state.size.at[0].set(jnp.minimum(state.total_seen + count, cap)),
        total_seen=state.total_seen + count,
    )


def sample_replay(
    state: ReplayBufferState,
    config: ReplayBufferConfig,
    rng: jax.Array,
) -> tuple[ReplayItem, jax.Array]:
    """Sample a batch of ``sample_batch_size`` transitions + validity mask."""
    bs = config.sample_batch_size
    num_slots = state.size.shape[0]
    k_slot, k_pos = jax.random.split(rng)

    if config.sampling is SamplingPolicy.TASK_BALANCED and num_slots > 1:
        active = state.size > 0
        logits = jnp.where(active, jnp.float32(0.0), jnp.float32(-1e9))
        slots = jax.random.categorical(k_slot, logits, shape=(bs,)).astype(jnp.int32)
    else:
        slots = jnp.zeros((bs,), dtype=jnp.int32)

    slot_sizes = jnp.maximum(state.size[slots], 1)
    u = jax.random.uniform(k_pos, (bs,))
    positions = jnp.floor(u * slot_sizes.astype(jnp.float32)).astype(jnp.int32)
    valid = jnp.sum(state.size) >= config.min_size

    item = ReplayItem(
        observation=state.observation[slots, positions],
        action=state.action[slots, positions],
        q_values=state.q_values[slots, positions],
        last_done=state.last_done[slots, positions],
        last_action=state.last_action[slots, positions],
        last_reward=state.last_reward[slots, positions],
        action_mask=state.action_mask[slots, positions],
        task_id=state.task_id[slots, positions],
        phase_id=state.phase_id[slots, positions],
        recurrent=jax.tree_util.tree_map(lambda x: x[slots, positions], state.recurrent),
    )
    return item, valid
