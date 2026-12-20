"""Core PQN rollout, on-the-fly truncation bootstrap, TD(lambda), and L40S BF16 update."""

from typing import Any, Callable

import jax
import jax.numpy as jnp
import optax

from source.algorithms.pqn import pqn_loss, selected_q_values, td_lambda_targets
from source.config.schema import TrainConfig
from source.environments.transition import FINAL_OBSERVATION_KEY
from source.extensions.options.algorithms import cut_behavior_switches
from source.models.input_renorm import weights_optimizer
from source.training.types import (
    RolloutState,
    TrainMetrics,
    TrainState,
    Transition,
)


def learning_rate_at(config: TrainConfig, optimizer_step: jax.Array) -> jax.Array:
    """Linear learning-rate decay schedule matching the optimizer step clock."""
    lr = jnp.asarray(config.optimizer.learning_rate, dtype=jnp.float32)
    if not config.optimizer.linear_decay:
        return lr
    total_steps = (
        config.rollout.num_updates_decay
        * config.rollout.num_minibatches
        * config.rollout.num_epochs
    )
    frac = jnp.clip(jnp.asarray(optimizer_step, dtype=jnp.float32) / total_steps, 0.0, 1.0)
    return lr + frac * (jnp.float32(1e-20) - lr)


def build_optimizer(config: TrainConfig) -> optax.GradientTransformation:
    """Global-norm clipping + RAdam wrapped with optional input-renorm handling."""
    lr = (
        (lambda step: learning_rate_at(config, step))
        if config.optimizer.linear_decay
        else jnp.asarray(config.optimizer.learning_rate, dtype=jnp.float32)
    )
    tx = optax.chain(
        optax.clip_by_global_norm(jnp.asarray(config.optimizer.max_grad_norm, dtype=jnp.float32)),
        optax.radam(
            learning_rate=lr,
            b1=jnp.float32(0.9),
            b2=jnp.float32(0.999),
            eps=jnp.float32(1e-8),
            eps_root=jnp.float32(0.0),
            threshold=jnp.float32(5.0),
        ),
    )
    return weights_optimizer(tx, config.model.input_renorm)


def epsilon_at(config: TrainConfig, update_step: jax.Array) -> jax.Array:
    """Linear epsilon-greedy decay schedule in float32."""
    eps_start = jnp.asarray(config.pqn.eps_start, dtype=jnp.float32)
    eps_finish = jnp.asarray(config.pqn.eps_finish, dtype=jnp.float32)
    decay_updates = max(
        1.0, float(config.rollout.num_updates) * float(config.pqn.eps_decay)
    )
    frac = jnp.clip(jnp.asarray(update_step, dtype=jnp.float32) / decay_updates, 0.0, 1.0)
    return eps_start + frac * (eps_finish - eps_start)


def _masked_epsilon_greedy(
    rng: jax.Array, q_values: jax.Array, action_mask: jax.Array, epsilon: jax.Array
) -> jax.Array:
    """Sample epsilon-greedy actions over valid masked actions."""
    greedy = jnp.argmax(jnp.where(action_mask, q_values, -jnp.inf), axis=-1)
    rng_u, rng_a = jax.random.split(rng)
    probs = action_mask.astype(jnp.float32)
    probs = probs / jnp.maximum(jnp.sum(probs, axis=-1, keepdims=True), 1.0)
    random_action = jax.random.categorical(rng_a, jnp.log(jnp.maximum(probs, 1e-20)), axis=-1)
    explore = jax.random.uniform(rng_u, shape=greedy.shape) < epsilon
    return jnp.where(explore, random_action, greedy).astype(jnp.int32)


def _env_step(env: Any, rng: jax.Array, env_state: Any, action: jax.Array, world_index: Any):
    if world_index is None:
        return env.step(rng, env_state, action)
    return env.step(rng, env_state, action, world_index)


def collect_rollout(
    apply_fn: Callable,
    params: Any,
    rollout_state: RolloutState,
    env: Any,
    config: TrainConfig,
    *,
    epsilon: jax.Array,
    action_mask: jax.Array,
    phase_id: jax.Array,
    world_index: Any = None,
    cl_state: Any = None,
    option_policy_fn: Callable | None = None,
    store_replay_fields: bool = False,
    store_q_values: bool = False,
):
    """Collect a T-step rollout with BF16 inference and on-the-fly truncation bootstrap."""
    frozen_params = jax.tree_util.tree_map(jax.lax.stop_gradient, params)
    gamma = jnp.asarray(config.rollout.gamma, dtype=jnp.float32)

    def _step(carry, _):
        rstate, opt_cl = carry
        rng, act_rng, env_rng = jax.random.split(rstate.rng, 3)

        next_recurrent, q_values = apply_fn(
            frozen_params,
            rstate.recurrent,
            rstate.obs,
            rstate.last_done,
            rstate.last_action,
            rstate.last_reward,
            phase_id,
        )
        q_f32 = q_values.astype(jnp.float32)
        q_max = jnp.max(jnp.where(action_mask, q_f32, -jnp.inf), axis=-1)

        if option_policy_fn is not None:
            action, opt_cl, opt_owner = option_policy_fn(
                act_rng, rstate, q_f32, action_mask, epsilon, opt_cl, phase_id
            )
        else:
            action = _masked_epsilon_greedy(act_rng, q_f32, action_mask, epsilon)
            opt_owner = None

        next_obs, next_env_state, reward, done, info = _env_step(
            env, env_rng, rstate.env_state, action, world_index
        )
        reward = jnp.asarray(reward, dtype=jnp.float32)
        done = jnp.asarray(done, dtype=jnp.bool_)
        truncated = jnp.asarray(info.get("truncated", jnp.zeros_like(done)), dtype=jnp.bool_) & done

        if FINAL_OBSERVATION_KEY in info:
            final_obs = info[FINAL_OBSERVATION_KEY]

            def _eval_boot(_):
                _, boot_q = apply_fn(
                    frozen_params,
                    next_recurrent,
                    final_obs,
                    jnp.zeros_like(done),
                    action,
                    reward,
                    phase_id,
                )
                return jnp.max(
                    jnp.where(action_mask, boot_q.astype(jnp.float32), -jnp.inf), axis=-1
                )

            boot_val = jax.lax.cond(
                jnp.any(truncated),
                _eval_boot,
                lambda _: jnp.zeros_like(reward),
                operand=None,
            )
            eff_reward = reward + gamma * jnp.where(truncated, boot_val, jnp.float32(0.0))
        else:
            eff_reward = reward

        next_rstate = RolloutState(
            rng=rng,
            env_state=next_env_state,
            obs=next_obs,
            recurrent=next_recurrent,
            last_action=action,
            last_reward=reward,
            last_done=done,
        )
        transition = Transition(
            obs=rstate.obs,
            action=action,
            reward=eff_reward,
            done=done,
            last_action=rstate.last_action,
            last_reward=rstate.last_reward,
            last_done=rstate.last_done,
            q_max=q_max,
            ep_return=jnp.asarray(info.get("returned_episode_returns", jnp.zeros_like(reward)), dtype=jnp.float32),
            ep_length=jnp.asarray(info.get("returned_episode_lengths", jnp.zeros_like(reward)), dtype=jnp.float32),
            returned_episode=jnp.asarray(info.get("returned_episode", done), dtype=jnp.bool_),
            q_values=q_f32 if store_replay_fields or store_q_values else None,
            recurrent=rstate.recurrent if store_replay_fields else None,
            option_index=opt_owner,
        )
        return (next_rstate, opt_cl), transition

    (final_rstate, final_cl), batch = jax.lax.scan(
        _step, (rollout_state, cl_state), None, length=config.rollout.num_steps
    )
    _, last_q = apply_fn(
        frozen_params,
        final_rstate.recurrent,
        final_rstate.obs,
        final_rstate.last_done,
        final_rstate.last_action,
        final_rstate.last_reward,
        phase_id,
    )
    last_q_max = jnp.max(
        jnp.where(action_mask, last_q.astype(jnp.float32), -jnp.inf), axis=-1
    )
    return final_rstate, final_cl, batch, last_q_max


def compute_pqn_targets(
    batch: Transition, last_q_max: jax.Array, config: TrainConfig
) -> jax.Array:
    """Compute exact TD(lambda) targets in float32, cutting at option switches if active."""
    rewards, dones = batch.reward, batch.done
    if batch.option_index is not None:
        rewards, dones = cut_behavior_switches(
            rewards, dones, batch.q_max, last_q_max, batch.option_index, config.rollout.gamma
        )
    return td_lambda_targets(
        rewards=rewards,
        dones=dones,
        values=batch.q_max,
        last_value=last_q_max,
        gamma=jnp.float32(config.rollout.gamma),
        td_lambda=jnp.float32(config.pqn.td_lambda),
    )



def pqn_rollout_metrics(batch: Transition, targets: jax.Array) -> TrainMetrics:
    """Summarize TD and episode metrics from a frozen-base rollout."""
    q = selected_q_values(batch.q_values, batch.action)
    loss = 0.5 * jnp.mean(jnp.square(q - targets))
    ep_count = jnp.sum(batch.returned_episode, dtype=jnp.int32)
    count = jnp.maximum(ep_count, 1)
    return TrainMetrics(
        loss=loss, q_loss=loss, extra_loss=jnp.float32(0.0),
        q_mean=jnp.mean(q), target_mean=jnp.mean(targets), epsilon=jnp.float32(0.0),
        ep_return=jnp.sum(batch.ep_return * batch.returned_episode) / count,
        ep_length=jnp.sum(batch.ep_length * batch.returned_episode) / count,
        ep_count=ep_count,
    )

def pqn_minibatch_update(
    apply_fn: Callable,
    tx: optax.GradientTransformation,
    train_state: TrainState,
    initial_recurrent: Any,
    batch: Transition,
    targets: jax.Array,
    rng: jax.Array,
    config: TrainConfig,
    *,
    phase_id: jax.Array,
    cl_state: Any = None,
    extra_loss_fn: Callable | None = None,
    grad_transform_fn: Callable | None = None,
    effective_params_fn: Callable | None = None,
):
    """Run zero-copy indexed minibatch PQN updates with BF16 AMP on L40S."""
    num_envs = batch.action.shape[1]
    num_minibatches = config.rollout.num_minibatches
    if num_envs % num_minibatches != 0:
        raise ValueError("num_minibatches must divide num_envs")
    mb_envs = num_envs // num_minibatches

    def _loss_fn(params, mb_idx, mb_rng):
        eff_params = (
            effective_params_fn(params, cl_state)
            if effective_params_fn is not None
            else params
        )
        mb_init_rec = jax.tree_util.tree_map(lambda x: x[mb_idx], initial_recurrent)

        # Pass full (T, mb_envs, ...) sequence directly so RecurrentPQNAgent
        # flattens (T * mb_envs) into ONE big GEMM/Conv on L40S Tensor Cores!
        _, q_seq = apply_fn(
            eff_params,
            mb_init_rec,
            batch.obs[:, mb_idx],
            batch.last_done[:, mb_idx],
            batch.last_action[:, mb_idx],
            batch.last_reward[:, mb_idx],
            phase_id,
        )
        res = pqn_loss(q_seq.astype(jnp.float32), batch.action[:, mb_idx], targets[:, mb_idx])
        q_loss = jnp.asarray(res.q_loss, dtype=jnp.float32)

        if extra_loss_fn is not None:
            mb_batch = jax.tree_util.tree_map(lambda x: x[:, mb_idx], batch)
            extra = jnp.asarray(extra_loss_fn(params, mb_batch, cl_state, mb_rng), dtype=jnp.float32)
        else:
            extra = jnp.float32(0.0)
        total = q_loss + extra
        return total, (q_loss, extra, jnp.mean(res.selected_q), jnp.mean(targets[:, mb_idx]))

    grad_fn = jax.value_and_grad(_loss_fn, has_aux=True)

    def _epoch(carry, _):
        tstate, erng = carry
        erng, perm_rng, mb_rng = jax.random.split(erng, 3)
        mb_indices = jax.random.permutation(perm_rng, num_envs).reshape(
            (num_minibatches, mb_envs)
        )
        mb_rngs = jax.random.split(mb_rng, num_minibatches)

        def _mb_step(ts, mb_inputs):
            mb_idx, r = mb_inputs
            (total, aux), grads = grad_fn(ts.params, mb_idx, r)
            if grad_transform_fn is not None:
                grads = grad_transform_fn(grads, cl_state)
            updates, new_opt = tx.update(grads, ts.opt_state, ts.params)
            new_params = optax.apply_updates(ts.params, updates)
            return ts.replace(params=new_params, opt_state=new_opt), (total, *aux)

        tstate, mb_stats = jax.lax.scan(_mb_step, tstate, (mb_indices, mb_rngs))
        return (tstate, erng), jax.tree_util.tree_map(jnp.mean, mb_stats)

    (train_state, _), epoch_stats = jax.lax.scan(
        _epoch, (train_state, rng), None, length=config.rollout.num_epochs
    )
    total_loss, q_loss, extra_loss, q_mean, target_mean = jax.tree_util.tree_map(
        jnp.mean, epoch_stats
    )
    ep_count = jnp.sum(batch.returned_episode, dtype=jnp.int32)
    done_count = jnp.maximum(ep_count, 1)
    ep_return = jnp.sum(batch.ep_return * batch.returned_episode) / done_count
    ep_length = jnp.sum(batch.ep_length * batch.returned_episode) / done_count
    return train_state.replace(update_step=train_state.update_step + 1), TrainMetrics(
        loss=total_loss,
        q_loss=q_loss,
        extra_loss=extra_loss,
        q_mean=q_mean,
        target_mean=target_mean,
        epsilon=jnp.float32(0.0),
        ep_return=ep_return,
        ep_length=ep_length,
        ep_count=ep_count,
    )
