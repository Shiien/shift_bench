"""Minimal L40S-optimized Laplacian / ALLO representation learner.

Replaces slow argsort+associative_scan deterministic_gather with native GPU
indexing (values[indices]) and runs encoder forward/backward in BF16 while
keeping ALLO dual variables and loss strictly in FP32.
"""

from dataclasses import dataclass
from typing import Any

import flax.linen as nn
import jax
import jax.numpy as jnp
import optax
from flax import struct


@dataclass(frozen=True)
class LaplacianConfig:
    enabled: bool = True
    embedding_dim: int = 8
    hidden_size: int = 128
    learning_rate: float = 1e-3
    max_grad_norm: float = 1.0
    barrier_weight: float = 1.0
    dual_lr: float = 1e-2
    num_pairs: int = 256
    update_steps: int = 4


@struct.dataclass
class LaplacianState:
    params: Any
    opt_state: Any
    duals: jax.Array


class LaplacianEncoder(nn.Module):
    embedding_dim: int = 8
    hidden_size: int = 128
    dtype: Any = jnp.bfloat16

    @nn.compact
    def __call__(self, obs: jax.Array) -> jax.Array:
        x = obs.reshape((obs.shape[0], -1)).astype(self.dtype)
        x = nn.relu(nn.Dense(self.hidden_size, dtype=self.dtype, param_dtype=jnp.float32)(x))
        x = nn.relu(nn.Dense(self.hidden_size, dtype=self.dtype, param_dtype=jnp.float32)(x))
        return nn.Dense(self.embedding_dim, dtype=jnp.float32, param_dtype=jnp.float32)(x)


def initialize_laplacian(rng: jax.Array, obs_example: jax.Array, config: LaplacianConfig):
    model = LaplacianEncoder(config.embedding_dim, config.hidden_size)
    params = model.init(rng, obs_example[None])
    tx = optax.chain(
        optax.clip_by_global_norm(jnp.float32(config.max_grad_norm)),
        optax.adam(jnp.float32(config.learning_rate)),
    )
    duals = jnp.zeros((config.embedding_dim, config.embedding_dim), dtype=jnp.float32)
    return LaplacianState(params=params, opt_state=tx.init(params), duals=duals), model.apply, tx


def allo_loss(
    phi_u: jax.Array,
    phi_v: jax.Array,
    phi_rand_a: jax.Array,
    phi_rand_b: jax.Array,
    duals: jax.Array,
    barrier_weight: float,
) -> tuple[jax.Array, jax.Array]:
    """ALLO Laplacian loss in float32: graph smoothness + orthogonality barrier."""
    d = phi_u.shape[-1]
    weights = jnp.arange(d, 0, -1, dtype=jnp.float32)
    smooth = jnp.mean(jnp.sum(weights * jnp.square(phi_u - phi_v), axis=-1))

    cov = (phi_rand_a.T @ phi_rand_a + phi_rand_b.T @ phi_rand_b) / jnp.float32(2 * phi_rand_a.shape[0])
    ortho_err = cov - jnp.eye(d, dtype=jnp.float32)
    dual_term = jnp.sum(jax.lax.stop_gradient(duals) * ortho_err)
    barrier = jnp.float32(0.5 * barrier_weight) * jnp.sum(jnp.square(ortho_err))
    return smooth + dual_term + barrier, ortho_err


def update_laplacian(
    state: LaplacianState,
    apply_fn,
    tx: optax.GradientTransformation,
    obs_seq: jax.Array,
    done_seq: jax.Array,
    rng: jax.Array,
    config: LaplacianConfig,
) -> tuple[LaplacianState, jax.Array]:
    """Run ``update_steps`` of ALLO using native GPU indexing (no argsort backward)."""
    T, N = obs_seq.shape[:2]
    flat_obs = obs_seq.reshape((T * N,) + obs_seq.shape[2:])
    valid_adj = (~done_seq[: T - 1]).reshape(-1)
    adj_count = (T - 1) * N

    def _step(st: LaplacianState, step_rng: jax.Array):
        k_adj, k_a, k_b = jax.random.split(step_rng, 3)
        # Native hardware-accelerated gather/scatter_add on L40S.
        adj_idx = jax.random.randint(k_adj, (config.num_pairs,), 0, adj_count)
        t_i, n_i = adj_idx // N, adj_idx % N
        u_idx = t_i * N + n_i
        v_idx = (t_i + 1) * N + n_i
        mask = valid_adj[adj_idx].astype(jnp.float32)[:, None]
        ra_idx = jax.random.randint(k_a, (config.num_pairs,), 0, T * N)
        rb_idx = jax.random.randint(k_b, (config.num_pairs,), 0, T * N)

        def _loss(params):
            phi_u = apply_fn(params, flat_obs[u_idx]) * mask
            phi_v = apply_fn(params, flat_obs[v_idx]) * mask
            phi_a = apply_fn(params, flat_obs[ra_idx])
            phi_b = apply_fn(params, flat_obs[rb_idx])
            return allo_loss(phi_u, phi_v, phi_a, phi_b, st.duals, config.barrier_weight)

        (loss_val, ortho_err), grads = jax.value_and_grad(_loss, has_aux=True)(st.params)
        updates, new_opt = tx.update(grads, st.opt_state, st.params)
        new_params = optax.apply_updates(st.params, updates)
        new_duals = st.duals + jnp.float32(config.dual_lr) * ortho_err
        return LaplacianState(new_params, new_opt, new_duals), loss_val

    keys = jax.random.split(rng, config.update_steps)
    new_state, losses = jax.lax.scan(_step, state, keys)
    return new_state, jnp.mean(losses)
