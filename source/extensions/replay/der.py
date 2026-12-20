"""Minimal PQN Dark Experience Replay (DER) distillation loss."""

from dataclasses import dataclass
from typing import Any, Callable

import jax
import jax.numpy as jnp

from source.extensions.replay.buffer import (
    ReplayBufferConfig,
    ReplayBufferState,
    ReplayItem,
    add_replay_items,
    sample_replay,
)


@dataclass(frozen=True)
class DERConfig:
    buffer: ReplayBufferConfig
    enabled: bool = True
    coefficient: float = 1.0


def pqn_der_loss(
    params: Any,
    apply_fn: Callable,
    buffer: ReplayBufferState,
    config: DERConfig,
    rng: jax.Array,
) -> jax.Array:
    """Compute masked MSE distillation loss between current Q and replayed Q-values."""
    if not config.enabled:
        return jnp.float32(0.0)
    batch, valid = sample_replay(buffer, config.buffer, rng)

    def _compute(_):
        recurrent = jax.tree_util.tree_map(
            lambda x: x.astype(jnp.float32) if jnp.issubdtype(x.dtype, jnp.floating) else x,
            batch.recurrent,
        )
        _, pred_q = apply_fn(
            params,
            recurrent,
            batch.observation,
            batch.last_done,
            batch.last_action,
            batch.last_reward,
            batch.phase_id,
        )
        diff = pred_q.astype(jnp.float32) - batch.q_values.astype(jnp.float32)
        mask = batch.action_mask.astype(jnp.float32)
        per_item = jnp.sum(jnp.square(diff) * mask, axis=-1) / jnp.maximum(jnp.sum(mask, axis=-1), 1.0)
        return jnp.float32(config.coefficient) * jnp.mean(per_item)

    return jax.lax.cond(valid, _compute, lambda _: jnp.float32(0.0), operand=None)


def ingest_rollout_to_replay(
    buffer: ReplayBufferState,
    rollout_batch: Any,
    q_values: jax.Array,
    recurrent: Any,
    action_mask: jax.Array,
    task_id: jax.Array,
    phase_id: jax.Array,
    config: DERConfig,
    rng: jax.Array,
) -> ReplayBufferState:
    """Subsample ``add_per_update`` transitions from a (T, N) rollout into the buffer."""
    T, N = rollout_batch.action.shape[:2]
    count = config.buffer.add_per_update
    k_sel, k_add = jax.random.split(rng)
    flat_idx = jax.random.randint(k_sel, (count,), 0, T * N)
    t_idx, n_idx = flat_idx // N, flat_idx % N

    items = ReplayItem(
        observation=rollout_batch.obs[t_idx, n_idx],
        action=rollout_batch.action[t_idx, n_idx],
        q_values=q_values[t_idx, n_idx],
        last_done=rollout_batch.last_done[t_idx, n_idx],
        last_action=rollout_batch.last_action[t_idx, n_idx],
        last_reward=rollout_batch.last_reward[t_idx, n_idx],
        action_mask=jnp.broadcast_to(action_mask, (count,) + action_mask.shape),
        task_id=jnp.full((count,), task_id, dtype=jnp.int32),
        phase_id=jnp.full((count,), phase_id, dtype=jnp.int32),
        recurrent=jax.tree_util.tree_map(lambda x: x[t_idx, n_idx], recurrent),
    )
    return add_replay_items(buffer, items, config.buffer, k_add)
