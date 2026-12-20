"""PackNet (kernel-only pruning + momentum clear) and SupSup binary supermasks."""

from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp
import optax
from flax import struct


def _is_kernel_path(path) -> bool:
    return bool(path) and getattr(path[-1], "key", None) == "kernel"


# ---------------------------------------------------------------------------
# PackNet (Magnitude Freezing — kernels only, biases/norms stay plastic)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class MagnitudeFreezingConfig:
    keep_fraction: float = 0.35
    retraining_updates: int = 0

    def __post_init__(self):
        if not (0.0 < self.keep_fraction <= 1.0):
            raise ValueError("keep_fraction must be in (0, 1]")
        if self.retraining_updates < 0:
            raise ValueError("retraining_updates must be non-negative")


@struct.dataclass
class MagnitudeFreezingState:
    owners: Any
    trainable: Any
    phase_index: jax.Array


def initialize_freezing(params: Any) -> MagnitudeFreezingState:
    return MagnitudeFreezingState(
        owners=jax.tree_util.tree_map(lambda x: jnp.full(x.shape, -1, dtype=jnp.int32), params),
        trainable=jax.tree_util.tree_map(lambda x: jnp.ones(x.shape, dtype=jnp.bool_), params),
        phase_index=jnp.int32(0),
    )


def task_mask(owners: Any, task_index: int | jax.Array) -> Any:
    """Active weights allocated up through ``task_index``."""
    return jax.tree_util.tree_map(lambda o: (o >= 0) & (o <= task_index), owners)


def clear_frozen_moments(opt_state: Any, trainable: Any) -> Any:
    """Zero out RAdam/Adam first & second moments on newly frozen weights."""
    def _zero_leaf(moment_leaf, mask_leaf):
        if hasattr(moment_leaf, "shape") and moment_leaf.shape == mask_leaf.shape:
            return jnp.where(mask_leaf, moment_leaf, jnp.zeros_like(moment_leaf))
        return moment_leaf

    def _clear_node(node):
        if isinstance(node, optax.ScaleByAdamState):
            return node._replace(
                mu=jax.tree_util.tree_map(_zero_leaf, node.mu, trainable),
                nu=jax.tree_util.tree_map(_zero_leaf, node.nu, trainable),
            )
        return node

    is_opt = lambda n: isinstance(n, optax.ScaleByAdamState)
    return jax.tree_util.tree_map(_clear_node, opt_state, is_leaf=is_opt)


def consolidate_freezing(
    params: Any, state: MagnitudeFreezingState, config: MagnitudeFreezingConfig
):
    """Prune and freeze top-k% free *kernel* weights; keep biases/norms trainable."""
    task_id = state.phase_index

    def _claim(path, param, owner):
        if not _is_kernel_path(path):
            return param, owner, jnp.ones(param.shape, dtype=jnp.bool_)
        free = owner < 0
        flat_scores = jnp.where(free, jnp.abs(param), -jnp.inf).reshape(-1)
        k = max(1, int(flat_scores.size * config.keep_fraction))
        _, order = jax.lax.top_k(flat_scores, k)
        free_count = jnp.sum(free)
        keep_count = jnp.maximum(1, (free_count * config.keep_fraction).astype(jnp.int32))
        selected = jnp.zeros(flat_scores.shape, dtype=jnp.bool_).at[order].set(
            jnp.arange(k) < keep_count
        ).reshape(param.shape) & free
        new_owner = jnp.where(selected, task_id, owner)
        new_param = jnp.where(new_owner >= 0, param, jnp.zeros_like(param))
        return new_param, new_owner, new_owner < 0

    triples = jax.tree_util.tree_map_with_path(_claim, params, state.owners)
    is_t = lambda x: isinstance(x, tuple)
    new_params = jax.tree_util.tree_map(lambda t: t[0], triples, is_leaf=is_t)
    new_owners = jax.tree_util.tree_map(lambda t: t[1], triples, is_leaf=is_t)
    new_trainable = jax.tree_util.tree_map(lambda t: t[2], triples, is_leaf=is_t)
    return new_params, MagnitudeFreezingState(new_owners, new_trainable, task_id + 1)


# ---------------------------------------------------------------------------
# Supermask (SupSup with Straight-Through Estimator)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class SupermaskConfig:
    sparsity: float = 0.5
    learning_rate: float = 1e-2
    max_grad_norm: float = 1.0


@struct.dataclass
class SupermaskState:
    scores: Any
    opt_state: Any
    phase_index: jax.Array


def binary_mask_ste(scores: jax.Array, sparsity: float) -> jax.Array:
    """Top-(1-sparsity) binary mask with Straight-Through Estimator gradient."""
    flat = scores.reshape(-1)
    k = max(1, int(flat.size * (1.0 - sparsity)))
    _, order = jax.lax.top_k(flat, k)
    hard = jnp.zeros_like(flat).at[order].set(1.0).reshape(scores.shape)
    return scores + jax.lax.stop_gradient(hard - scores)


def effective_parameters(base_params: Any, scores: Any, sparsity: float) -> Any:
    """Apply STE supermask to kernel weights only (leave biases/norms unmasked)."""
    def _mask_leaf(path, w, s):
        if _is_kernel_path(path):
            return w * binary_mask_ste(s, sparsity)
        return w

    return jax.tree_util.tree_map_with_path(_mask_leaf, base_params, scores)


def initialize_supermask_scores(rng: jax.Array, base_params: Any):
    leaves, treedef = jax.tree_util.tree_flatten(base_params)
    keys = jax.random.split(rng, len(leaves))
    scores = [
        jax.random.uniform(key, leaf.shape, dtype=jnp.float32, minval=-0.1, maxval=0.1)
        for key, leaf in zip(keys, leaves)
    ]
    return jax.tree_util.tree_unflatten(treedef, scores)


def build_supermask_optimizer(config: SupermaskConfig):
    return optax.chain(
        optax.clip_by_global_norm(config.max_grad_norm),
        optax.adam(config.learning_rate),
    )


def initialize_supermask(rng: jax.Array, base_params: Any, config: SupermaskConfig):
    scores = initialize_supermask_scores(rng, base_params)
    tx = build_supermask_optimizer(config)
    return SupermaskState(scores=scores, opt_state=tx.init(scores), phase_index=jnp.int32(0)), tx


def score_update(
    base_params: Any,
    state: SupermaskState,
    tx: optax.GradientTransformation,
    loss_on_params_fn,
    config: SupermaskConfig,
):
    """Update only supermask scores while keeping base_params frozen."""
    frozen_base = jax.tree_util.tree_map(jax.lax.stop_gradient, base_params)

    def _score_loss(scores):
        eff = effective_parameters(frozen_base, scores, config.sparsity)
        return loss_on_params_fn(eff)

    (loss_val, aux), grads = jax.value_and_grad(_score_loss, has_aux=True)(state.scores)
    updates, new_opt = tx.update(grads, state.opt_state, state.scores)
    new_scores = optax.apply_updates(state.scores, updates)
    return state.replace(scores=new_scores, opt_state=new_opt), loss_val, aux
