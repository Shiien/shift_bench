"""Minimal PQN Option algorithms (DCEO, DIAYN, METRA) + vectorized K-option PQN update."""

from dataclasses import dataclass
from typing import Any, Callable

import flax.linen as nn
import jax
import jax.numpy as jnp
import optax
from flax import struct

from source.algorithms.pqn import selected_q_values, td_lambda_targets
from source.extensions.options.policy_bank import (
    OptionBankState,
)
from source.extensions.representation.laplacian import (
    LaplacianConfig,
    LaplacianState,
    initialize_laplacian,
    update_laplacian,
)


# ---------------------------------------------------------------------------
# Intrinsic Rewards & Behavior-Switch Cut (FP32)
# ---------------------------------------------------------------------------
def dceo_intrinsic_reward(
    phi_t: jax.Array, phi_next: jax.Array, option_idx: jax.Array, *, paired_directions: bool = False,
) -> jax.Array:
    """Coordinate differences, optionally paired as +phi_1, -phi_1, +phi_2, ... ."""
    delta = phi_next.astype(jnp.float32) - phi_t.astype(jnp.float32)
    if paired_directions:
        axis = 1 + option_idx // 2
        reward = jnp.take_along_axis(delta, axis[..., None], axis=-1)[..., 0]
        return jnp.where(option_idx % 2 == 0, reward, -reward)
    return jnp.take_along_axis(delta, option_idx[..., None], axis=-1)[..., 0]


def diayn_intrinsic_reward(logits: jax.Array, option_idx: jax.Array, log_prior: jax.Array) -> jax.Array:
    """DIAYN reward: log q(z | s') - log p(z)."""
    log_probs = jax.nn.log_softmax(logits.astype(jnp.float32), axis=-1)
    chosen = jnp.take_along_axis(log_probs, option_idx[..., None], axis=-1)[..., 0]
    return chosen - log_prior[option_idx]


def metra_intrinsic_reward(phi_t: jax.Array, phi_next: jax.Array, z_vec: jax.Array) -> jax.Array:
    """METRA reward: (phi(s') - phi(s))^T z."""
    return jnp.sum((phi_next.astype(jnp.float32) - phi_t.astype(jnp.float32)) * z_vec, axis=-1)


def cut_behavior_switches(
    rewards: jax.Array,
    dones: jax.Array,
    values: jax.Array,
    last_value: jax.Array,
    option_owner: jax.Array,
    gamma: float,
) -> tuple[jax.Array, jax.Array]:
    """Cut multi-step TD(lambda) traces at option-switch boundaries.

    Where ``option_owner[t] != option_owner[t+1]`` and ``~dones[t]``, folds
    ``gamma * values[t+1]`` into ``rewards[t]`` and sets ``dones[t] = True``
    so off-policy traces do not bleed across option boundaries.
    """
    switched = jnp.concatenate(
        (option_owner[:-1] != option_owner[1:], jnp.zeros_like(option_owner[-1:], dtype=jnp.bool_))
    )
    next_vals = jnp.concatenate((values[1:], last_value[None]), axis=0)
    cut_boot = switched & ~dones
    eff_rewards = rewards + jnp.float32(gamma) * jnp.where(cut_boot, next_vals, jnp.float32(0.0))
    return eff_rewards, dones | switched


# ---------------------------------------------------------------------------
# Vectorized K-Option PQN Update (vmap over K stacked option policies)
# ---------------------------------------------------------------------------
def update_option_bank(
    bank: OptionBankState,
    apply_fn: Callable,
    tx: optax.GradientTransformation,
    batch: Any,
    intrinsic_rewards: jax.Array,
    option_owner: jax.Array,
    action_mask: jax.Array,
    phase_id: jax.Array,
    gamma: float,
    td_lambda: float,
    *,
    initial_recurrent: Any,
    final_rollout: Any,
) -> OptionBankState:
    """Update independent option policies from their own recurrent trajectories."""
    obs = jnp.concatenate((batch.obs, final_rollout.obs[None]))
    last_done = jnp.concatenate((batch.last_done, final_rollout.last_done[None]))
    last_action = jnp.concatenate((batch.last_action, final_rollout.last_action[None]))
    last_reward = jnp.concatenate((batch.last_reward, final_rollout.last_reward[None]))

    def _update_one_option(option, params, opt_state, recurrent):
        active = option_owner == option
        count = jnp.sum(active)

        def _loss(weights):
            _, q = apply_fn(weights, recurrent, obs, last_done, last_action, last_reward, phase_id)
            max_q = jax.lax.stop_gradient(jnp.max(jnp.where(action_mask, q, -jnp.inf), axis=-1))
            rewards, dones = cut_behavior_switches(
                intrinsic_rewards, batch.done, max_q[:-1], max_q[-1], option_owner, gamma
            )
            targets = td_lambda_targets(rewards, dones, max_q[:-1], max_q[-1], gamma, td_lambda)
            errors = selected_q_values(q[:-1], batch.action) - targets
            return 0.5 * jnp.sum(jnp.where(active, jnp.square(errors), 0.0)) / jnp.maximum(count, 1)

        grads = jax.grad(_loss)(params)
        updates, next_opt = tx.update(grads, opt_state, params)
        next_params = optax.apply_updates(params, updates)
        return jax.tree_util.tree_map(
            lambda new, old: jnp.where(count > 0, new, old),
            (next_params, next_opt), (params, opt_state),
        )

    n_options = jax.tree_util.tree_leaves(bank.params)[0].shape[0]
    params, opt_state = jax.vmap(_update_one_option)(
        jnp.arange(n_options), bank.params, bank.opt_state, initial_recurrent
    )
    return bank.replace(params=params, opt_state=opt_state)


# ---------------------------------------------------------------------------
# DIAYN Discriminator
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class DIAYNConfig:
    num_options: int = 8
    hidden_size: int = 128
    learning_rate: float = 1e-3
    max_grad_norm: float = 1.0
    update_steps: int = 4


class DIAYNDiscriminator(nn.Module):
    num_options: int = 8
    hidden_size: int = 128
    dtype: Any = jnp.bfloat16

    @nn.compact
    def __call__(self, obs: jax.Array) -> jax.Array:
        x = obs.reshape((obs.shape[0], -1)).astype(self.dtype)
        x = nn.relu(nn.Dense(self.hidden_size, dtype=self.dtype, param_dtype=jnp.float32)(x))
        x = nn.relu(nn.Dense(self.hidden_size, dtype=self.dtype, param_dtype=jnp.float32)(x))
        return nn.Dense(self.num_options, dtype=jnp.float32, param_dtype=jnp.float32)(x)


@struct.dataclass
class DIAYNState:
    bank: OptionBankState
    disc_params: Any
    disc_opt_state: Any
    log_prior: jax.Array


def init_diayn_state(rng: jax.Array, bank: OptionBankState, obs_example: jax.Array, config: DIAYNConfig):
    disc = DIAYNDiscriminator(config.num_options, config.hidden_size)
    params = disc.init(rng, obs_example[None])
    tx = optax.chain(
        optax.clip_by_global_norm(jnp.float32(config.max_grad_norm)),
        optax.adam(jnp.float32(config.learning_rate)),
    )
    log_prior = jnp.full((config.num_options,), -jnp.log(jnp.float32(config.num_options)))
    return DIAYNState(bank, params, tx.init(params), log_prior), disc.apply, tx


def update_diayn_discriminator(
    state: DIAYNState,
    disc_apply: Callable,
    disc_tx: optax.GradientTransformation,
    obs_seq: jax.Array,
    option_seq: jax.Array,
    config: DIAYNConfig,
    valid: jax.Array,
) -> tuple[DIAYNState, jax.Array]:
    flat_obs = obs_seq.reshape((-1,) + obs_seq.shape[2:])
    flat_opt = jnp.maximum(option_seq.reshape((-1,)), 0)
    valid = valid.reshape((-1,))

    def _loss(params):
        logits = disc_apply(params, flat_obs)
        losses = optax.softmax_cross_entropy_with_integer_labels(logits, flat_opt)
        return jnp.sum(jnp.where(valid, losses, 0.0)) / jnp.maximum(jnp.sum(valid), 1)

    def _step(carry, _):
        p, opt_s = carry
        loss_val, grads = jax.value_and_grad(_loss)(p)
        updates, opt_s = disc_tx.update(grads, opt_s, p)
        return (optax.apply_updates(p, updates), opt_s), loss_val

    (new_p, new_opt), losses = jax.lax.scan(
        _step, (state.disc_params, state.disc_opt_state), None, length=config.update_steps
    )
    return state.replace(disc_params=new_p, disc_opt_state=new_opt), jnp.mean(losses)


# ---------------------------------------------------------------------------
# DCEO State (Stacked Option Bank + Laplacian Encoder)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class DCEOConfig:
    num_options: int = 8
    termination_prob: float = 0.2
    max_option_steps: int = 8
    laplacian: LaplacianConfig = LaplacianConfig()


@struct.dataclass
class DCEOState:
    bank: OptionBankState
    laplacian: LaplacianState


def init_dceo_state(rng: jax.Array, bank: OptionBankState, obs_example: jax.Array, config: DCEOConfig):
    lap_state, lap_apply, lap_tx = initialize_laplacian(rng, obs_example, config.laplacian)
    return DCEOState(bank=bank, laplacian=lap_state), lap_apply, lap_tx


def update_dceo_representation(
    state: DCEOState,
    lap_apply: Callable,
    lap_tx: optax.GradientTransformation,
    obs_seq: jax.Array,
    done_seq: jax.Array,
    rng: jax.Array,
    config: DCEOConfig,
) -> tuple[DCEOState, jax.Array]:
    new_lap, loss = update_laplacian(
        state.laplacian, lap_apply, lap_tx, obs_seq, done_seq, rng, config.laplacian
    )
    return state.replace(laplacian=new_lap), loss
