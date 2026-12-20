"""Minimal PQN continual regularizers: L2, EWC, and MAS (FP32, full RNN sequence)."""

from dataclasses import dataclass
from typing import Any, Callable

import jax
import jax.numpy as jnp
from flax import struct


@dataclass(frozen=True)
class L2Config:
    enabled: bool = True
    coefficient: float = 1.0


@dataclass(frozen=True)
class EWCConfig:
    enabled: bool = True
    coefficient: float = 100.0
    online_decay: float = 1.0
    fisher_samples: int = 32  # number of rollout trajectories to scan
    consolidation_interval: int | None = None

    def __post_init__(self):
        interval = self.consolidation_interval
        if interval is not None and (type(interval) is not int or interval <= 0):
            raise ValueError("EWC consolidation_interval must be a positive integer")


@dataclass(frozen=True)
class MASConfig:
    enabled: bool = True
    coefficient: float = 100.0
    online_decay: float = 1.0
    importance_samples: int = 32


@struct.dataclass
class EWCState:
    reference_params: Any
    importance: Any
    completed_tasks: jax.Array


@struct.dataclass
class MASState:
    reference_params: Any
    importance: Any
    completed_tasks: jax.Array


def l2_penalty(params: Any, reference_params: Any, config: L2Config) -> jax.Array:
    if not config.enabled:
        return jnp.float32(0.0)
    sq_sum = sum(
        jnp.sum(jnp.square(p.astype(jnp.float32) - r.astype(jnp.float32)))
        for p, r in zip(jax.tree_util.tree_leaves(params), jax.tree_util.tree_leaves(reference_params))
    )
    return jnp.float32(0.5 * config.coefficient) * sq_sum


def _weighted_quadratic_penalty(params: Any, ref: Any, importance: Any, coeff: float) -> jax.Array:
    total = sum(
        jnp.sum(imp.astype(jnp.float32) * jnp.square(p.astype(jnp.float32) - r.astype(jnp.float32)))
        for p, r, imp in zip(
            jax.tree_util.tree_leaves(params),
            jax.tree_util.tree_leaves(ref),
            jax.tree_util.tree_leaves(importance),
        )
    )
    return jnp.float32(0.5 * coeff) * total


def ewc_penalty(params: Any, state: EWCState, config: EWCConfig) -> jax.Array:
    if not config.enabled:
        return jnp.float32(0.0)
    return jnp.where(
        state.completed_tasks > 0,
        _weighted_quadratic_penalty(params, state.reference_params, state.importance, config.coefficient),
        jnp.float32(0.0),
    )


def mas_penalty(params: Any, state: MASState, config: MASConfig) -> jax.Array:
    if not config.enabled:
        return jnp.float32(0.0)
    return jnp.where(
        state.completed_tasks > 0,
        _weighted_quadratic_penalty(params, state.reference_params, state.importance, config.coefficient),
        jnp.float32(0.0),
    )


def _sample_trajectories(batch: Any, initial_recurrent: Any, num_envs_to_sample: int, rng: jax.Array):
    """Subsample ``M`` full-horizon (T,) trajectories along the env axis."""
    N = batch.action.shape[1]
    m = min(num_envs_to_sample, N)
    env_idx = jax.random.choice(rng, N, shape=(m,), replace=False)
    return (
        batch.obs[:, env_idx],
        batch.last_done[:, env_idx],
        batch.last_action[:, env_idx],
        batch.last_reward[:, env_idx],
        batch.action[:, env_idx],
        jax.tree_util.tree_map(lambda x: x[env_idx], initial_recurrent),
    )


def _scan_q_sequence(apply_fn, params, init_rec, obs_seq, l_done, l_act, l_rew, phase_id):
    def _step(rec, inputs):
        o, ld, la, lr = inputs
        return apply_fn(params, rec, o, ld, la, lr, phase_id)

    _, q_seq = jax.lax.scan(_step, init_rec, (obs_seq, l_done, l_act, l_rew))
    return q_seq.astype(jnp.float32)


def ewc_importance(
    params: Any,
    apply_fn: Callable,
    batch: Any,
    initial_recurrent: Any,
    config: EWCConfig,
    *,
    phase_id: jax.Array,
    rng: jax.Array,
) -> Any:
    """Empirical diagonal Fisher over true recurrent trajectories (T, M)."""
    obs, l_done, l_act, l_rew, act, rec_m = _sample_trajectories(
        batch, initial_recurrent, config.fisher_samples, rng
    )
    num_steps, num_trajectories = act.shape
    zeros = jax.tree_util.tree_map(lambda p: jnp.zeros(p.shape, jnp.float32), params)

    # Reduce inside both loops so XLA never materializes a gradient per sample.
    def _traj_fisher(env_idx, total):
        init_r = jax.tree_util.tree_map(lambda x: x[env_idx][None], rec_m)
        o_m, ld_m, la_m, lr_m = (
            x[:, env_idx, None] for x in (obs, l_done, l_act, l_rew)
        )
        actions = act[:, env_idx]

        def _time_fisher(t_idx, subtotal):
            def _score(p):
                q_seq = _scan_q_sequence(apply_fn, p, init_r, o_m, ld_m, la_m, lr_m, phase_id)
                return q_seq[t_idx, 0, actions[t_idx]]

            grads = jax.grad(_score)(params)
            return jax.tree_util.tree_map(
                lambda acc, grad: acc + jnp.square(grad.astype(jnp.float32)),
                subtotal,
                grads,
            )

        subtotal = jax.lax.fori_loop(0, num_steps, _time_fisher, zeros)
        return jax.tree_util.tree_map(jnp.add, total, subtotal)

    total = jax.lax.fori_loop(0, num_trajectories, _traj_fisher, zeros)
    return jax.tree_util.tree_map(lambda x: x / (num_steps * num_trajectories), total)


def mas_importance(
    params: Any,
    apply_fn: Callable,
    batch: Any,
    initial_recurrent: Any,
    config: MASConfig,
    *,
    phase_id: jax.Array,
    rng: jax.Array,
) -> Any:
    """Recurrent MAS importance: mean |d ||Q(s_t)||_2^2 / d theta| over (T, M)."""
    obs, l_done, l_act, l_rew, _, rec_m = _sample_trajectories(
        batch, initial_recurrent, config.importance_samples, rng
    )
    T = obs.shape[0]

    def _traj_mas(init_r, o_m, ld_m, la_m, lr_m):
        init_r = jax.tree_util.tree_map(lambda x: x[None], init_r)
        o_m, ld_m, la_m, lr_m = (x[:, None] for x in (o_m, ld_m, la_m, lr_m))

        def _time_mas(t_idx):
            def _norm(p):
                q_seq = _scan_q_sequence(apply_fn, p, init_r, o_m, ld_m, la_m, lr_m, phase_id)
                return jnp.sum(jnp.square(q_seq[t_idx, 0]))

            g = jax.grad(_norm)(params)
            return jax.tree_util.tree_map(lambda x: jnp.abs(x.astype(jnp.float32)), g)

        abs_t = jax.lax.map(_time_mas, jnp.arange(T))
        return jax.tree_util.tree_map(lambda x: jnp.mean(x, axis=0), abs_t)

    abs_m = jax.vmap(_traj_mas, in_axes=(0, 1, 1, 1, 1))(rec_m, obs, l_done, l_act, l_rew)
    return jax.tree_util.tree_map(lambda x: jnp.mean(x, axis=0), abs_m)


def consolidate_importance(old_imp: Any, new_imp: Any, online_decay: float = 1.0) -> Any:
    decay = jnp.float32(online_decay)
    return jax.tree_util.tree_map(lambda old, cur: decay * old + cur, old_imp, new_imp)
