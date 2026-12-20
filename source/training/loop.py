"""Universal multi-seed vmap PQN training loop for L40S."""

from typing import Any, Callable

import jax
import jax.numpy as jnp

from source.config.schema import TrainConfig
from source.environments.transition import enable_compilation_cache
from source.training.methods import CLMethod
from source.training.pqn import (
    build_optimizer,
    collect_rollout,
    compute_pqn_targets,
    epsilon_at,
    pqn_minibatch_update,
    pqn_rollout_metrics,
)
from source.training.types import LearnerState, RolloutState, TrainState


class PQNSeedBatchTrainer:
    """Single-GPU multi-seed vmap PQN trainer supporting discrete & continuous phases."""

    def __init__(
        self,
        env: Any,
        apply_fn: Callable,
        init_params_fn: Callable,
        init_recurrent_fn: Callable,
        config: TrainConfig,
        *,
        method: CLMethod | None = None,
        cache_dir: str | None = ".jax_cache",
        bf16_compute: bool = True,
    ):
        if cache_dir:
            enable_compilation_cache(cache_dir)
        if bf16_compute:
            jax.config.update("jax_default_matmul_precision", "bfloat16")
        self.env = env
        self.apply_fn = apply_fn
        self.init_params_fn = init_params_fn
        self.init_recurrent_fn = init_recurrent_fn
        self.config = config
        self.tx = build_optimizer(config)
        self.method = CLMethod() if method is None else method

    def init_seeds(
        self,
        seeds: list[int] | tuple[int, ...],
        num_actions: int,
    ) -> LearnerState:
        """Initialize ``len(seeds)`` independent learners and environments in parallel."""
        keys = jnp.stack([jax.random.PRNGKey(s) for s in seeds])

        def _init_one(key):
            k_net, k_env, k_cl, k_run = jax.random.split(key, 4)
            obs, env_state = self.env.reset(k_env)
            params = self.init_params_fn(k_net, obs)
            recurrent = self.init_recurrent_fn(self.env.num_envs)
            opt_state = self.tx.init(params)
            train_state = TrainState(
                params=params, opt_state=opt_state, update_step=jnp.int32(0)
            )
            num_envs = self.env.num_envs
            rollout_state = RolloutState(
                rng=k_run,
                env_state=env_state,
                obs=obs,
                recurrent=recurrent,
                last_action=jnp.zeros(num_envs, dtype=jnp.int32),
                last_reward=jnp.zeros(num_envs, dtype=jnp.float32),
                last_done=jnp.ones(num_envs, dtype=jnp.bool_),
            )
            rec_example = jax.tree_util.tree_map(lambda x: x[0], recurrent)
            cl_state = self.method.init_state(
                k_cl, params, obs.shape[1:], rec_example, num_actions
            )
            return LearnerState(train=train_state, rollout=rollout_state, cl=cl_state)

        return jax.jit(jax.vmap(_init_one))(keys)

    def make_chunk_fn(
        self,
        num_updates: int,
        *,
        world_index: int | None = None,
        reset_eps_schedule: bool = False,
    ):
        """Compile one donated jit(vmap(lax.scan)) chunk function for L40S."""
        env = self.env
        apply_fn = self.apply_fn
        tx = self.tx
        config = self.config
        method = self.method
        option_policy_fn = method.option_policy if method.uses_options else None

        def _update_one(state: LearnerState, local_step: jax.Array, action_mask, phase_id):
            eps_step = local_step if reset_eps_schedule else state.train.update_step
            eps = epsilon_at(config, eps_step)
            init_rec = state.rollout.recurrent

            next_rollout, next_cl, batch, last_q_max = collect_rollout(
                apply_fn,
                method.effective_params(state.train.params, state.cl),
                state.rollout,
                env,
                config,
                epsilon=eps,
                action_mask=action_mask,
                phase_id=phase_id,
                world_index=world_index,
                cl_state=state.cl,
                option_policy_fn=option_policy_fn,
                store_replay_fields=method.needs_replay_fields,
                store_q_values=method.stores_rollout_q,
            )
            targets = compute_pqn_targets(batch, last_q_max, config)
            rng, opt_rng, post_rng = jax.random.split(next_rollout.rng, 3)
            next_rollout = next_rollout.replace(rng=rng)

            def update_base(_):
                return pqn_minibatch_update(
                    apply_fn,
                    tx,
                    state.train,
                    init_rec,
                    batch,
                    targets,
                    opt_rng,
                    config,
                    phase_id=phase_id,
                    cl_state=next_cl,
                    extra_loss_fn=method.extra_loss,
                    grad_transform_fn=method.transform_grads,
                    effective_params_fn=method.effective_params,
                )

            def frozen_base(_):
                metrics = pqn_rollout_metrics(batch, targets)
                return state.train.replace(update_step=state.train.update_step + 1), metrics

            freeze = method.freeze_base(state.cl)
            next_train, metrics = (
                update_base(None) if freeze is False
                else jax.lax.cond(freeze, frozen_base, update_base, operand=None)
            )
            next_train, next_cl = method.after_update(
                post_rng,
                next_train,
                next_cl,
                batch,
                config,
                apply_fn=apply_fn,
                action_mask=action_mask,
                phase_id=phase_id,
                initial_cl=state.cl, initial_rollout=state.rollout,
                final_rollout=next_rollout, targets=targets,
            )
            return LearnerState(next_train, next_rollout, next_cl), metrics.replace(epsilon=eps)

        def _run_seed(state: LearnerState, action_mask: jax.Array, phase_id: jax.Array):
            steps = jnp.arange(num_updates, dtype=jnp.int32)
            return jax.lax.scan(
                lambda s, i: _update_one(s, i, action_mask, phase_id), state, steps
            )

        return jax.jit(
            jax.vmap(_run_seed, in_axes=(0, None, None)),
            donate_argnums=(0,),
        )

    def end_phase(
        self,
        state: LearnerState,
        *,
        action_mask: jax.Array,
        phase_id: jax.Array,
    ) -> LearnerState:
        """Run method-specific task-boundary consolidation (e.g. EWC Fisher, PackNet prune)."""
        def _consolidate_one(s: LearnerState):
            rng, phase_rng = jax.random.split(s.rollout.rng)
            rstate = s.rollout.replace(rng=rng)
            next_train, next_cl = self.method.on_phase_end(
                phase_rng,
                s.train,
                s.cl,
                self.env,
                rstate,
                self.apply_fn,
                self.config,
                phase_id,
                action_mask,
            )
            return LearnerState(next_train, rstate, next_cl)

        return jax.jit(jax.vmap(_consolidate_one), donate_argnums=(0,))(state)
