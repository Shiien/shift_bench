"""Always-stacked vmap Option Policy Bank for L40S Strided Batched GEMM.

Replaces the legacy ``sequential`` default loop with a single ``jax.vmap``
over the option axis ``K``, turning K small option Q-networks into one fused
Batched GEMM on Ada Lovelace Tensor Cores.
"""

from typing import Any, Callable

import jax
import jax.numpy as jnp
import optax
from flax import struct


@struct.dataclass
class OptionBankState:
    """Stacked parameters, optimizer states, and recurrent states for K options."""

    params: Any       # leading axis K
    opt_state: Any    # leading axis K
    recurrent: Any    # leading axis (K, num_envs, ...)


def init_option_bank(
    rng: jax.Array,
    num_options: int,
    num_envs: int,
    obs_example: jax.Array,
    init_params_fn: Callable,
    init_recurrent_fn: Callable,
    tx: optax.GradientTransformation,
) -> OptionBankState:
    """Initialize K independent option Q-networks stacked along axis 0."""
    keys = jax.random.split(rng, num_options)

    def _init_one(k):
        p = init_params_fn(k, obs_example)
        return p, tx.init(p), init_recurrent_fn(num_envs)

    params, opt_state, recurrent = jax.vmap(_init_one)(keys)
    return OptionBankState(params=params, opt_state=opt_state, recurrent=recurrent)


def forward_option_bank(
    apply_fn: Callable,
    bank_params: Any,
    bank_recurrent: Any,
    obs: jax.Array,
    last_done: jax.Array,
    last_action: jax.Array,
    last_reward: jax.Array,
    phase_id: jax.Array,
) -> tuple[Any, jax.Array]:
    """Run all K option policies in one Batched GEMM via vmap."""
    next_rec, q_all = jax.vmap(
        apply_fn, in_axes=(0, 0, None, None, None, None, None)
    )(bank_params, bank_recurrent, obs, last_done, last_action, last_reward, phase_id)
    # q_all has shape (K, num_envs, num_actions)
    return next_rec, q_all.astype(jnp.float32)


def gather_option_q(q_all: jax.Array, active_option: jax.Array) -> jax.Array:
    """Gather the active option's Q-values per lane: (K, N, A) -> (N, A)."""
    n = active_option.shape[0]
    return q_all[active_option, jnp.arange(n)]
