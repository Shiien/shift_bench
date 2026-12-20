"""Composable continual-learning method hooks strictly aligned with L40S extensions."""

from typing import Any, Callable, Sequence

import jax
import jax.numpy as jnp


class CLMethod:
    """Base no-op continual learning hook (pure baseline PQN)."""

    uses_options: bool = False
    needs_replay_fields: bool = False
    stores_rollout_q: bool = False

    def init_state(self, rng, params, obs_shape, recurrent_example, num_actions) -> Any:
        return None

    def effective_params(self, params, cl_state):
        return params

    def freeze_base(self, cl_state):
        return False

    def reset_pqn_optimizer(self, cl_state):
        """Restart method-owned PQN optimizers in the seed-batched state."""
        return cl_state

    def evaluation_params(self, params, cl_state, phase_id):
        return self.effective_params(params, cl_state)

    def option_policy(self, rng, rollout_state, q_values, action_mask, epsilon, cl_state, phase_id):
        raise NotImplementedError

    def extra_loss(self, params, mb_batch, cl_state, rng) -> jax.Array:
        return jnp.float32(0.0)

    def transform_grads(self, grads, cl_state):
        return grads

    def after_update(self, rng, train_state, cl_state, batch, config, *, apply_fn=None, action_mask=None, phase_id=None, initial_cl=None, initial_rollout=None, final_rollout=None, targets=None):
        return train_state, cl_state

    def on_phase_end(
        self, rng, train_state, cl_state, env, rollout_state, apply_fn, config, phase_id, action_mask
    ):
        return train_state, cl_state


class ComposeMethod(CLMethod):
    """Compose multiple CLMethod hooks (e.g., [OptionMethod(...), EWCMethod(...)])."""

    def __init__(self, methods: Sequence[CLMethod]):
        self.methods = tuple(methods)
        opt_indices = [i for i, m in enumerate(self.methods) if m.uses_options]
        if len(opt_indices) > 1:
            raise ValueError("at most one option method can control actions")
        self._opt_idx = opt_indices[0] if opt_indices else None
        self.uses_options = self._opt_idx is not None
        self.needs_replay_fields = any(m.needs_replay_fields for m in self.methods)
        self.stores_rollout_q = any(m.stores_rollout_q for m in self.methods)

    def init_state(self, rng, params, obs_shape, recurrent_example, num_actions):
        keys = jax.random.split(rng, len(self.methods))
        return tuple(
            m.init_state(k, params, obs_shape, recurrent_example, num_actions)
            for m, k in zip(self.methods, keys)
        )

    def effective_params(self, params, cl_state):
        for m, sub in zip(self.methods, cl_state):
            params = m.effective_params(params, sub)
        return params

    def freeze_base(self, cl_state):
        flags = [m.freeze_base(s) for m, s in zip(self.methods, cl_state)]
        flags = [flag for flag in flags if flag is not False]
        return jnp.any(jnp.stack(flags)) if flags else False

    def reset_pqn_optimizer(self, cl_state):
        return tuple(
            method.reset_pqn_optimizer(state)
            for method, state in zip(self.methods, cl_state)
        )

    def evaluation_params(self, params, cl_state, phase_id):
        for method, sub in zip(self.methods, cl_state):
            params = method.evaluation_params(params, sub, phase_id)
        return params

    def option_policy(self, rng, rollout_state, q_values, action_mask, epsilon, cl_state, phase_id):
        idx = self._opt_idx
        action, sub, owner = self.methods[idx].option_policy(
            rng, rollout_state, q_values, action_mask, epsilon, cl_state[idx], phase_id
        )
        new_cl = list(cl_state)
        new_cl[idx] = sub
        return action, tuple(new_cl), owner

    def extra_loss(self, params, mb_batch, cl_state, rng):
        keys = jax.random.split(rng, len(self.methods))
        return sum(
            m.extra_loss(params, mb_batch, sub, k)
            for m, sub, k in zip(self.methods, cl_state, keys)
        )

    def transform_grads(self, grads, cl_state):
        for m, sub in zip(self.methods, cl_state):
            grads = m.transform_grads(grads, sub)
        return grads

    def after_update(self, rng, train_state, cl_state, batch, config, *, apply_fn=None, action_mask=None, phase_id=None, initial_cl=None, initial_rollout=None, final_rollout=None, targets=None):
        keys = jax.random.split(rng, len(self.methods))
        new_cl = []
        initial_states = cl_state if initial_cl is None else initial_cl
        for m, sub, initial, k in zip(self.methods, cl_state, initial_states, keys):
            train_state, sub = m.after_update(
                k, train_state, sub, batch, config,
                apply_fn=apply_fn, action_mask=action_mask, phase_id=phase_id,
                initial_cl=initial, initial_rollout=initial_rollout,
                final_rollout=final_rollout, targets=targets,
            )
            new_cl.append(sub)
        return train_state, tuple(new_cl)

    def on_phase_end(
        self, rng, train_state, cl_state, env, rollout_state, apply_fn, config, phase_id, action_mask
    ):
        keys = jax.random.split(rng, len(self.methods))
        new_cl = []
        for m, sub, k in zip(self.methods, cl_state, keys):
            train_state, sub = m.on_phase_end(
                k, train_state, sub, env, rollout_state, apply_fn, config, phase_id, action_mask
            )
            new_cl.append(sub)
        return train_state, tuple(new_cl)


# ---------------------------------------------------------------------------
# 1. EWC (with full RNN sequence Fisher)
# ---------------------------------------------------------------------------
class EWCMethod(CLMethod):
    def __init__(self, ewc_config: Any):
        self.ewc_config = ewc_config

    def init_state(self, rng, params, obs_shape, recurrent_example, num_actions):
        from source.extensions.continual.regularizers import EWCState

        return EWCState(
            reference_params=jax.tree_util.tree_map(jnp.copy, params),
            importance=jax.tree_util.tree_map(jnp.zeros_like, params),
            completed_tasks=jnp.int32(0),
        )

    def extra_loss(self, params, mb_batch, cl_state, rng):
        from source.extensions.continual.regularizers import ewc_penalty

        return ewc_penalty(params, cl_state, self.ewc_config)

    def after_update(
        self, rng, train_state, cl_state, batch, config, *, apply_fn=None,
        action_mask=None, phase_id=None, initial_cl=None, initial_rollout=None,
        final_rollout=None, targets=None,
    ):
        from source.extensions.continual.periodic_replacement import _any_active

        interval = self.ewc_config.consolidation_interval
        if interval is None or not self.ewc_config.enabled:
            return train_state, cl_state

        due = train_state.update_step % interval == 0

        def consolidate(state):
            updated = self._consolidate(
                train_state.params, state, apply_fn, batch,
                initial_rollout.recurrent, phase_id, rng,
            )
            return jax.tree_util.tree_map(
                lambda new, old: jnp.where(due, new, old), updated, state,
            )

        return train_state, jax.lax.cond(_any_active(due), consolidate, lambda state: state, cl_state)

    def on_phase_end(
        self, rng, train_state, cl_state, env, rollout_state, apply_fn, config, phase_id, action_mask
    ):
        from source.training.pqn import collect_rollout

        k_roll, k_fish = jax.random.split(rng)
        init_rec = rollout_state.recurrent
        _, _, batch, _ = collect_rollout(
            apply_fn,
            train_state.params,
            rollout_state.replace(rng=k_roll),
            env,
            config,
            epsilon=jnp.float32(0.0),
            action_mask=action_mask,
            phase_id=phase_id,
        )
        return train_state, self._consolidate(
            train_state.params, cl_state, apply_fn, batch, init_rec, phase_id, k_fish,
        )

    def _consolidate(self, params, cl_state, apply_fn, batch, init_rec, phase_id, rng):
        from source.extensions.continual.regularizers import (
            EWCState, consolidate_importance, ewc_importance,
        )

        fisher = ewc_importance(
            params,
            apply_fn,
            batch,
            init_rec,
            self.ewc_config,
            phase_id=phase_id,
            rng=rng,
        )
        new_imp = consolidate_importance(
            cl_state.importance, fisher, getattr(self.ewc_config, "online_decay", 1.0)
        )
        return EWCState(
            reference_params=jax.tree_util.tree_map(jnp.copy, params),
            importance=new_imp,
            completed_tasks=cl_state.completed_tasks + 1,
        )


# ---------------------------------------------------------------------------
# 2. Replay / DER (with full Q-values & recurrent states from Transition)
# ---------------------------------------------------------------------------
class ReplayMethod(CLMethod):
    needs_replay_fields = True

    def __init__(self, der_config: Any, apply_fn: Callable):
        self.der_config = der_config
        self.apply_fn = apply_fn

    def init_state(self, rng, params, obs_shape, recurrent_example, num_actions):
        from source.extensions.replay.buffer import initialize_replay_buffer

        return initialize_replay_buffer(
            self.der_config.buffer,
            observation_shape=obs_shape,
            action_count=num_actions,
            recurrent_example=recurrent_example,
        )

    def extra_loss(self, params, mb_batch, cl_state, rng):
        from source.extensions.replay.der import pqn_der_loss

        return pqn_der_loss(params, self.apply_fn, cl_state, self.der_config, rng)

    def after_update(self, rng, train_state, cl_state, batch, config, *, apply_fn=None, action_mask=None, phase_id=None, initial_cl=None, initial_rollout=None, final_rollout=None, targets=None):
        from source.extensions.replay.der import ingest_rollout_to_replay

        new_buf = ingest_rollout_to_replay(
            cl_state,
            batch,
            batch.q_values,
            batch.recurrent,
            action_mask,
            jnp.int32(config.phase_id),
            phase_id,
            self.der_config,
            rng,
        )
        return train_state, new_buf


# ---------------------------------------------------------------------------
# 3. PackNet (kernel-only pruning + RAdam moment clear) & Supermask (SupSup)
# ---------------------------------------------------------------------------
class PackNetMethod(CLMethod):
    def __init__(self, freezing_config: Any):
        self.freezing_config = freezing_config

    def init_state(self, rng, params, obs_shape, recurrent_example, num_actions):
        from source.extensions.continual.masks import initialize_freezing

        return initialize_freezing(params)

    def evaluation_params(self, params, cl_state, phase_id):
        def mask_kernel(path, param, owner):
            if getattr(path[-1], "key", None) == "kernel":
                return jnp.where((owner >= 0) & (owner <= phase_id), param, 0.0)
            return param

        return jax.tree_util.tree_map_with_path(mask_kernel, params, cl_state.owners)

    def transform_grads(self, grads, cl_state):
        return jax.tree_util.tree_map(
            lambda g, m: jnp.where(m, g, jnp.zeros_like(g)), grads, cl_state.trainable
        )

    def on_phase_end(
        self, rng, train_state, cl_state, env, rollout_state, apply_fn, config, phase_id, action_mask
    ):
        from source.extensions.continual.masks import (
            clear_frozen_moments,
            consolidate_freezing,
        )

        new_params, new_cl = consolidate_freezing(
            train_state.params, cl_state, self.freezing_config
        )
        new_opt = clear_frozen_moments(train_state.opt_state, new_cl.trainable)
        return train_state.replace(params=new_params, opt_state=new_opt), new_cl


class SupermaskMethod(CLMethod):
    """Train base weights in phase 0, then freeze base and optimize STE supermask scores."""

    stores_rollout_q = True

    def __init__(self, mask_config: Any, num_phases: int):
        from source.extensions.continual.masks import build_supermask_optimizer

        self.mask_config = mask_config
        self.num_phases = num_phases
        self._score_tx = build_supermask_optimizer(mask_config)

    def init_state(self, rng, params, obs_shape, recurrent_example, num_actions):
        from source.extensions.continual.masks import SupermaskState, initialize_supermask_scores

        keys = jax.random.split(rng, self.num_phases)
        scores = jax.vmap(initialize_supermask_scores, in_axes=(0, None))(keys, params)
        first = jax.tree_util.tree_map(lambda x: x[0], scores)
        return SupermaskState(scores, self._score_tx.init(first), jnp.int32(0))

    def freeze_base(self, cl_state):
        return cl_state.phase_index > 0

    def effective_params(self, params, cl_state):
        return self.evaluation_params(params, cl_state, cl_state.phase_index)

    def evaluation_params(self, params, cl_state, phase_id):
        from source.extensions.continual.masks import effective_parameters

        scores = jax.tree_util.tree_map(lambda x: x[phase_id], cl_state.scores)
        return jax.lax.cond(
            phase_id > 0,
            lambda: effective_parameters(params, scores, self.mask_config.sparsity),
            lambda: params,
        )

    def after_update(
        self, rng, train_state, cl_state, batch, config, *, apply_fn=None,
        action_mask=None, phase_id=None, initial_cl=None, initial_rollout=None,
        final_rollout=None, targets=None,
    ):
        from source.algorithms.pqn import pqn_loss
        from source.extensions.continual.masks import score_update

        def update_scores(state):
            def loss_on_params(params):
                _, q = apply_fn(
                    params, initial_rollout.recurrent, batch.obs, batch.last_done,
                    batch.last_action, batch.last_reward, phase_id,
                )
                loss = pqn_loss(q, batch.action, targets).q_loss
                return loss, None

            scores = jax.tree_util.tree_map(lambda x: x[phase_id], state.scores)
            active, _, _ = score_update(
                train_state.params, state.replace(scores=scores), self._score_tx,
                loss_on_params, self.mask_config,
            )
            all_scores = jax.tree_util.tree_map(
                lambda bank, value: bank.at[phase_id].set(value), state.scores, active.scores
            )
            return state.replace(scores=all_scores, opt_state=active.opt_state)

        return train_state, jax.lax.cond(cl_state.phase_index > 0, update_scores, lambda s: s, cl_state)

    def on_phase_end(
        self, rng, train_state, cl_state, env, rollout_state, apply_fn, config, phase_id, action_mask
    ):
        next_phase = jnp.minimum(cl_state.phase_index + 1, self.num_phases - 1)
        scores = jax.tree_util.tree_map(lambda x: x[next_phase], cl_state.scores)
        return train_state, cl_state.replace(
            phase_index=next_phase, opt_state=self._score_tx.init(scores)
        )


# ---------------------------------------------------------------------------
# 4. Periodic Replacement (exact original legacy CB protocol)
# ---------------------------------------------------------------------------
class ReplacementMethod(CLMethod):
    def __init__(self, replacement_config: Any):
        self.replacement_config = replacement_config

    def init_state(self, rng, params, obs_shape, recurrent_example, num_actions):
        from source.extensions.continual.periodic_replacement import initialize_replacement

        return initialize_replacement(rng)

    def after_update(self, rng, train_state, cl_state, batch, config, *, apply_fn=None, action_mask=None, phase_id=None, initial_cl=None, initial_rollout=None, final_rollout=None, targets=None):
        from source.extensions.continual.periodic_replacement import replace_after_update
        from source.training.pqn import build_optimizer

        new_ts, new_cl, _ = replace_after_update(
            train_state, cl_state, rng, self.replacement_config,
            optimizer=build_optimizer(config),
        )
        return new_ts, new_cl


# ---------------------------------------------------------------------------
# 5. Option B: Primitive-Tick Option State Machine (with OptionBank update)
# ---------------------------------------------------------------------------
