"""Primitive-tick option exploration and intrinsic updates for the PQN runner."""

from dataclasses import replace

import jax
import jax.numpy as jnp
import optax
from flax import struct

from source.extensions.options.algorithms import (
    DIAYNConfig,
    dceo_intrinsic_reward,
    diayn_intrinsic_reward,
    init_diayn_state,
    metra_intrinsic_reward,
    update_diayn_discriminator,
    update_option_bank,
)
from source.extensions.options.policy_bank import (
    forward_option_bank,
    gather_option_q,
    init_option_bank,
)
from source.extensions.representation.laplacian import (
    LaplacianConfig,
    LaplacianEncoder,
    initialize_laplacian,
    update_laplacian,
)
from source.training.methods import CLMethod
from source.training.pqn import build_optimizer


@struct.dataclass
class MetraState:
    params: object
    opt_state: object
    log_dual: jax.Array


@struct.dataclass
class PrimitiveOptionState:
    owner: jax.Array
    steps: jax.Array
    bank: object
    intrinsic: object


class OptionMethod(CLMethod):
    def __init__(
        self, name, config, apply_fn, init_params, init_recurrent, *,
        num_options=8, termination_prob=0.2, max_option_steps=8, rep_dim=None, direction_mapping="positive",
    ):
        self.name = name
        self.uses_options = name != "dceo_aux_only"
        if direction_mapping not in ("positive", "paired_nontrivial"):
            raise ValueError(f"Unknown DCEO direction mapping: {direction_mapping}")
        self.paired_directions = direction_mapping == "paired_nontrivial"
        self.num_options = num_options
        self.num_envs = config.rollout.num_envs
        self.termination_prob = termination_prob
        self.max_option_steps = max_option_steps
        self.apply_fn = apply_fn
        self.init_params = init_params
        self.init_recurrent = init_recurrent
        # Each option takes at most one optimizer step per rollout.
        option_rollout = replace(config.rollout, num_epochs=1, num_minibatches=1)
        self.option_tx = build_optimizer(replace(config, rollout=option_rollout))
        if name == "diayn":
            self.diayn_config = DIAYNConfig(num_options=num_options)
        else:
            embedding_dim = num_options if rep_dim is None else rep_dim
            if self.paired_directions:
                if name != "dceo" or num_options < 2 or num_options % 2 or embedding_dim <= num_options // 2:
                    raise ValueError("Paired DCEO requires even K >= 2 and rep_dim >= 1 + K/2")
            elif embedding_dim <= 0 or (self.uses_options and embedding_dim < num_options):
                raise ValueError("rep_dim must be positive and cover all active options")
            self.lap_config = LaplacianConfig(embedding_dim=embedding_dim)
            self.encoder = LaplacianEncoder(embedding_dim, self.lap_config.hidden_size)
            self.encoder_tx = optax.chain(
                optax.clip_by_global_norm(self.lap_config.max_grad_norm),
                optax.adam(self.lap_config.learning_rate),
            )

    def init_state(self, rng, params, obs_shape, recurrent_example, num_actions):
        bank_key, intrinsic_key = jax.random.split(rng)
        obs = jnp.zeros(obs_shape, dtype=jnp.bfloat16)
        bank = None
        if self.uses_options:
            bank = init_option_bank(
                bank_key, self.num_options, self.num_envs,
                jnp.broadcast_to(obs, (self.num_envs, *obs_shape)),
                self.init_params, self.init_recurrent, self.option_tx,
            )
        if self.name == "diayn":
            intrinsic, _, _ = init_diayn_state(intrinsic_key, None, obs, self.diayn_config)
        elif self.name == "metra":
            weights = self.encoder.init(intrinsic_key, obs[None])
            intrinsic = MetraState(weights, self.encoder_tx.init(weights), jnp.float32(0.0))
        else:
            intrinsic, _, _ = initialize_laplacian(intrinsic_key, obs, self.lap_config)
        return PrimitiveOptionState(
            owner=jnp.full(self.num_envs, -1, dtype=jnp.int32),
            steps=jnp.zeros(self.num_envs, dtype=jnp.int32),
            bank=bank,
            intrinsic=intrinsic,
        )

    def reset_pqn_optimizer(self, cl_state):
        bank = cl_state.bank
        if bank is None:
            return cl_state
        init_seed_option_states = jax.vmap(jax.vmap(self.option_tx.init))
        return cl_state.replace(
            bank=bank.replace(opt_state=init_seed_option_states(bank.params))
        )

    def option_policy(self, rng, rollout, main_q, action_mask, epsilon, cl_state, phase_id):
        opt_key, explore_key, term_key = jax.random.split(rng, 3)
        continuing = (cl_state.owner >= 0) & ~rollout.last_done
        sampled = jax.random.randint(opt_key, (self.num_envs,), 0, self.num_options)
        explore = jax.random.bernoulli(explore_key, epsilon, (self.num_envs,))
        owner = jnp.where(continuing, cl_state.owner, jnp.where(explore, sampled, -1))
        steps = jnp.where(continuing, cl_state.steps + 1, 1)

        bank = cl_state.bank
        recurrent, q_all = forward_option_bank(
            self.apply_fn, bank.params, bank.recurrent, rollout.obs, rollout.last_done,
            rollout.last_action, rollout.last_reward, phase_id,
        )
        skill_q = gather_option_q(q_all, jnp.maximum(owner, 0))
        q = jnp.where((owner >= 0)[:, None], skill_q, main_q)
        action = jnp.argmax(jnp.where(action_mask, q, -jnp.inf), axis=-1).astype(jnp.int32)
        terminate = (steps >= self.max_option_steps) | jax.random.bernoulli(
            term_key, self.termination_prob, (self.num_envs,)
        )
        return action, cl_state.replace(
            owner=jnp.where(terminate, -1, owner), steps=steps,
            bank=bank.replace(recurrent=recurrent),
        ), owner

    def _metra_update(self, state, obs, next_obs, owner, valid):
        # The discrete skills in METRA are zero-centered one-hot vectors.
        z = jax.nn.one_hot(owner, self.num_options, dtype=jnp.float32) - 1.0 / self.num_options
        count = jnp.maximum(jnp.sum(valid), 1)

        def objective(params):
            phi = self.encoder.apply(params, obs)
            phi_next = self.encoder.apply(params, next_obs)
            reward = metra_intrinsic_reward(phi, phi_next, z)
            slack = jnp.minimum(1.0 - jnp.sum(jnp.square(phi_next - phi), axis=-1), 1e-3)
            mean_slack = jnp.sum(jnp.where(valid, slack, 0.0)) / count
            loss = -jnp.sum(jnp.where(valid, reward, 0.0)) / count
            return loss - jnp.exp(state.log_dual) * mean_slack, (reward, mean_slack)

        (_, (reward, slack)), grads = jax.value_and_grad(objective, has_aux=True)(state.params)
        updates, opt_state = self.encoder_tx.update(grads, state.opt_state, state.params)
        return MetraState(
            optax.apply_updates(state.params, updates),
            opt_state,
            state.log_dual - self.lap_config.learning_rate * slack,
        ), reward

    def after_update(
        self, rng, train_state, cl_state, batch, config, *, apply_fn=None,
        action_mask=None, phase_id=None, initial_cl=None, initial_rollout=None, final_rollout=None, targets=None,
    ):
        intrinsic = cl_state.intrinsic
        obs = jnp.concatenate((batch.obs, final_rollout.obs[None]))
        if self.name.startswith("dceo"):
            intrinsic, _ = update_laplacian(
                intrinsic, self.encoder.apply, self.encoder_tx,
                obs, batch.done, rng, self.lap_config,
            )
            if not self.uses_options:
                return train_state, cl_state.replace(intrinsic=intrinsic)

        owner = batch.option_index
        # An autoreset observation belongs to a different episode.
        valid = (owner >= 0) & ~batch.done
        flat_obs = obs.reshape((-1, *obs.shape[2:]))
        num_envs = batch.obs.shape[1]
        safe_owner = jnp.maximum(owner, 0)

        if self.name == "diayn":
            from source.extensions.options.algorithms import DIAYNDiscriminator

            disc = DIAYNDiscriminator(self.num_options, self.diayn_config.hidden_size)
            disc_tx = optax.chain(
                optax.clip_by_global_norm(self.diayn_config.max_grad_norm),
                optax.adam(self.diayn_config.learning_rate),
            )
            intrinsic, _ = update_diayn_discriminator(
                intrinsic, disc.apply, disc_tx, obs[1:], owner, self.diayn_config, valid,
            )
            logits = disc.apply(intrinsic.disc_params, flat_obs[num_envs:])
            reward = diayn_intrinsic_reward(
                logits.reshape((*owner.shape, self.num_options)), safe_owner, intrinsic.log_prior,
            )
        elif self.name == "metra":
            intrinsic, reward = self._metra_update(
                intrinsic, flat_obs[:-num_envs], flat_obs[num_envs:],
                safe_owner.reshape(-1), valid.reshape(-1),
            )
            reward = reward.reshape(owner.shape)
        else:
            phi = self.encoder.apply(intrinsic.params, flat_obs).reshape(
                (*obs.shape[:2], self.lap_config.embedding_dim)
            )
            reward = dceo_intrinsic_reward(
                phi[:-1], phi[1:], safe_owner, paired_directions=self.paired_directions,
            )

        bank = update_option_bank(
            cl_state.bank, apply_fn, self.option_tx, batch, jnp.where(valid, reward, 0.0),
            owner, action_mask, phase_id, config.rollout.gamma, config.pqn.td_lambda,
            initial_recurrent=initial_cl.bank.recurrent, final_rollout=final_rollout,
        )
        return train_state, cl_state.replace(bank=bank, intrinsic=intrinsic)
