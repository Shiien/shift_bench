"""Unbiased multi-seed vmap evaluation using first-episode-only log masking.

Zero environment lane freezing and zero select_lanes pytree copies on L40S.
"""

from typing import Any, Callable

import jax
import jax.numpy as jnp
from flax import struct


@struct.dataclass
class EvalMetrics:
    mean_return: jax.Array
    mean_length: jax.Array
    completed_fraction: jax.Array


def make_eval_fn(
    env: Any,
    apply_fn: Callable,
    init_recurrent_fn: Callable,
    *,
    max_steps: int = 1000,
    world_index: int | None = None,
):
    """Build a jitted multi-seed vmap evaluator recording exactly 1 episode per lane."""
    num_envs = env.num_envs

    def _eval_one(params, rng, action_mask, phase_id):
        reset_rng, run_rng = jax.random.split(rng)
        obs, env_state = env.reset(reset_rng)
        recurrent = init_recurrent_fn(num_envs)
        init_carry = (
            run_rng,
            env_state,
            obs,
            recurrent,
            jnp.zeros(num_envs, dtype=jnp.int32),    # last_action
            jnp.zeros(num_envs, dtype=jnp.float32),  # last_reward
            jnp.ones(num_envs, dtype=jnp.bool_),     # last_done
            jnp.zeros(num_envs, dtype=jnp.float32),  # cur_return
            jnp.zeros(num_envs, dtype=jnp.int32),    # cur_length
            jnp.zeros(num_envs, dtype=jnp.bool_),    # finished_once
            jnp.zeros(num_envs, dtype=jnp.float32),  # final_return
            jnp.zeros(num_envs, dtype=jnp.float32),  # final_length
        )

        def _step(carry, _):
            (
                key, estate, ob, rec, l_act, l_rew, l_done,
                c_ret, c_len, finished, f_ret, f_len,
            ) = carry
            key, env_key = jax.random.split(key)
            next_rec, q_values = apply_fn(params, rec, ob, l_done, l_act, l_rew, phase_id)
            action = jnp.argmax(jnp.where(action_mask, q_values, -jnp.inf), axis=-1).astype(jnp.int32)
            if world_index is None:
                next_ob, next_estate, rew, done, _ = env.step(env_key, estate, action)
            else:
                next_ob, next_estate, rew, done, _ = env.step(env_key, estate, action, world_index)
            rew = jnp.asarray(rew, dtype=jnp.float32)
            done = jnp.asarray(done, dtype=jnp.bool_)
            c_ret = c_ret + rew
            c_len = c_len + 1
            first_done = done & ~finished
            f_ret = jnp.where(first_done, c_ret, f_ret)
            f_len = jnp.where(first_done, c_len.astype(jnp.float32), f_len)
            finished = finished | done
            c_ret = jnp.where(done, jnp.float32(0.0), c_ret)
            c_len = jnp.where(done, jnp.int32(0), c_len)
            return (
                key, next_estate, next_ob, next_rec, action, rew, done,
                c_ret, c_len, finished, f_ret, f_len,
            ), None

        final_carry, _ = jax.lax.scan(_step, init_carry, None, length=max_steps)
        finished, f_ret, f_len = final_carry[-3], final_carry[-2], final_carry[-1]
        count = jnp.maximum(jnp.sum(finished), 1.0)
        return EvalMetrics(
            mean_return=jnp.sum(f_ret * finished) / count,
            mean_length=jnp.sum(f_len * finished) / count,
            completed_fraction=jnp.mean(finished.astype(jnp.float32)),
        )

    return jax.jit(jax.vmap(_eval_one, in_axes=(0, 0, None, None)))
