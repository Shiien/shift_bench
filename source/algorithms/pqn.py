"""Minimal FP32 TD(lambda) targets and selected-action PQN objective."""

import jax
import jax.numpy as jnp
from flax import struct


def td_lambda_targets(
    rewards: jax.Array,
    dones: jax.Array,
    values: jax.Array,
    last_value: jax.Array,
    gamma: float | jax.Array,
    td_lambda: float | jax.Array,
) -> jax.Array:
    """Compute exact TD(lambda) returns in float32 from scalar max-Q values (T, B).

    Truncation bootstrapping is folded into ``rewards`` on-the-fly during rollout,
    so ``dones`` cleanly cuts multi-step traces at episode boundaries without
    storing full ``(T, B, A)`` Q-tensors or ``bootstrap_observation``.
    """
    rewards = jnp.asarray(rewards, dtype=jnp.float32)
    dones = jnp.asarray(dones, dtype=jnp.bool_)
    values = jnp.asarray(values, dtype=jnp.float32)
    last_value = jnp.asarray(last_value, dtype=jnp.float32)
    gamma = jnp.asarray(gamma, dtype=jnp.float32)
    lam = jnp.asarray(td_lambda, dtype=jnp.float32)

    def _backward(carry, step_in):
        next_return, next_value = carry
        rew_t, done_t, val_t = step_in
        mixed = (
            jnp.where(lam == 1.0, jnp.float32(0.0), (1.0 - lam) * next_value)
            + jnp.where(lam == 0.0, jnp.float32(0.0), lam * next_return)
        )
        ret_t = rew_t + gamma * jnp.where(done_t, jnp.float32(0.0), mixed)
        return (ret_t, val_t), ret_t

    _, targets = jax.lax.scan(
        _backward,
        (last_value, last_value),
        (rewards, dones, values),
        reverse=True,
    )
    return targets


@struct.dataclass
class PQNLoss:
    total_loss: jax.Array
    q_loss: jax.Array
    selected_q: jax.Array


def selected_q_values(q_values: jax.Array, actions: jax.Array) -> jax.Array:
    """Gather Q(s, a) along the final action axis."""
    q_values = jnp.asarray(q_values, dtype=jnp.float32)
    actions = jnp.asarray(actions, dtype=jnp.int32)
    return jnp.take_along_axis(q_values, actions[..., None], axis=-1).squeeze(-1)


def pqn_loss(q_values: jax.Array, actions: jax.Array, targets: jax.Array) -> PQNLoss:
    """Half MSE loss on selected actions in strict float32."""
    selected_q = selected_q_values(q_values, actions)
    error = selected_q - jax.lax.stop_gradient(jnp.asarray(targets, dtype=jnp.float32))
    q_loss = jnp.float32(0.5) * jnp.mean(jnp.square(error))
    return PQNLoss(total_loss=q_loss, q_loss=q_loss, selected_q=selected_q)
