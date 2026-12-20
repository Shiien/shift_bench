"""Legacy CB periodic random replacement, not feature-utility-based selection.

Uses the original per-leaf PRNG derivation and Flax (spatial..., in, out) fan sizes.
Caller owns the post-update key and scheduling state. Optimizer moments survive.
"""
from dataclasses import dataclass
import math

import jax
import optax
from jax.custom_batching import custom_vmap
import jax.numpy as jnp
from flax import struct


@dataclass(frozen=True)
class PeriodicReplacementConfig:
    maturity_threshold: int
    reset_frequency: int
    reset_fraction: float = .2
    protocol: str = "legacy-per-leaf-v1"

    def __post_init__(self):
        if self.protocol not in ("legacy-per-leaf-v1", "encoder-unit-replacement-v2"):
            raise ValueError("unknown periodic replacement protocol")
        for name in ('maturity_threshold', 'reset_frequency'):
            if type(getattr(self,name)) is not int or getattr(self,name) <= 0:
                raise ValueError(f'{name} must be a positive integer')
        if isinstance(self.reset_fraction,bool) or not math.isfinite(self.reset_fraction) or not 0 <= self.reset_fraction <= 1:
            raise ValueError('reset_fraction must be finite and in [0, 1]')

    @classmethod
    def from_update_budget(cls, total_updates, *, maturity_ratio=.1, reset_ratio=.05,
                           reset_fraction=.2):
        if type(total_updates) is not int or total_updates <= 0:
            raise ValueError('total_updates must be a positive integer')
        for value in (maturity_ratio,reset_ratio):
            if isinstance(value,bool) or not math.isfinite(value) or value < 0:
                raise ValueError('schedule ratios must be finite and non-negative')
        return cls(max(1,int(total_updates*maturity_ratio)),
                   max(1,int(total_updates*reset_ratio)),reset_fraction)


@struct.dataclass
class ReplacementState:
    step: jax.Array
    rng: jax.Array


@struct.dataclass
class ReplacementMetrics:
    reset_performed: jax.Array
    reset_step: jax.Array


def initialize_replacement(key):
    return ReplacementState(jnp.int32(0),key)


def replace_parameter_units(params, key, fraction):
    """Original masks are independent across leaves, including vectors/biases."""
    def replace_leaf(array, rng):
        mask_key,init_key = jax.random.split(rng)
        if array.ndim >= 2:
            selected = jax.random.uniform(mask_key,(array.shape[-1],)) < fraction
            mask = jnp.broadcast_to(selected.reshape((1,)*(array.ndim-1)+(array.shape[-1],)),array.shape)
        else:
            mask = jax.random.uniform(mask_key,array.shape) < fraction
        fan_in = array.shape[0] if array.ndim >= 1 else 1
        fan_out = array.shape[1] if array.ndim >= 2 else 1
        if array.ndim > 2:
            receptive_field = math.prod(array.shape[:-2])
            fan_in = receptive_field * array.shape[-2]
            fan_out = receptive_field * array.shape[-1]
        limit = jnp.sqrt(6.0/(fan_in+fan_out))
        fresh = jax.random.uniform(init_key,array.shape,minval=-limit,maxval=limit,dtype=array.dtype)
        return jnp.where(mask,fresh,array)
    if isinstance(params, dict) and "input_statistics" in params:
        return {**params, "weights": replace_parameter_units(params["weights"], key, fraction)}
    leaves, structure = jax.tree_util.tree_flatten(params)
    keys = jax.random.split(key,len(leaves))
    return jax.tree_util.tree_unflatten(structure,[replace_leaf(a,k) for a,k in zip(leaves,keys)])


@custom_vmap
def _any_active(active):
    return jnp.any(active)


@_any_active.def_vmap
def _any_active_batch(axis_size, in_batched, active):
    return _any_active(active), False


def replacement_step(params, state, key, config):
    """Call once after each learner update, regardless of task or chunk boundaries."""
    step = state.step+jnp.int32(1)
    active = (step >= config.maturity_threshold) & ((step-config.maturity_threshold)%config.reset_frequency == 0)
    next_key,reset_key = jax.random.split(key)
    def replace_active(tree):
        return jax.lax.cond(
            active, lambda p: replace_parameter_units(p, reset_key, config.reset_fraction),
            lambda p: p, tree,
        )

    # Keep the outer predicate scalar under seed vmap to skip random generation
    # for the entire batch between scheduled updates.
    params = jax.lax.cond(_any_active(active), replace_active, lambda p: p, params)
    return params,ReplacementState(step,next_key),ReplacementMetrics(
        active.astype(jnp.float32),jnp.where(active,step,jnp.int32(-1)))


def _replace_encoder_units(train_state, optimizer, key, fraction, active):
    params = train_state.params
    wrapped = isinstance(params, dict) and "input_statistics" in params
    weights = params["weights"] if wrapped else params
    encoder = weights["encoder"]
    if "conv1" in encoder:
        layers = ("conv1", "conv2", "projection")
    else:
        layers = tuple(sorted(
            (name for name in encoder if name.startswith("dense_")),
            key=lambda name: int(name.removeprefix("dense_")),
        ))
    if not layers:
        raise ValueError("unit replacement requires a supported encoder topology")

    incoming = {}
    outgoing = {}
    for index, name in enumerate(layers):
        kernel = encoder[name]["kernel"]
        selection_key, init_key = jax.random.split(jax.random.fold_in(key, index))
        units = jax.random.uniform(selection_key, (kernel.shape[-1],)) < fraction
        head = (("encoder", layers[index + 1]) if index + 1 < len(layers)
                else ("recurrent", "lstm_scan", "lstm"))
        outgoing[head] = units
        fresh = jax.nn.initializers.glorot_uniform()(init_key, kernel.shape, kernel.dtype)
        incoming[("encoder", name)] = (units, fresh)

    def reset_leaf(path, value):
        names = tuple(token.key for token in path)
        if names[-1] != "kernel":
            return value, jnp.zeros(value.shape, jnp.bool_)
        parent = names[:-1]
        new, changed = value, jnp.zeros(value.shape, jnp.bool_)
        if parent in incoming:
            units, fresh = incoming[parent]
            changed = jnp.broadcast_to(active & units, value.shape)
            new = jnp.where(changed, fresh, new)
        previous = outgoing.get(parent)
        if parent[:-1] in outgoing and parent[-1].startswith("i"):
            previous = outgoing[parent[:-1]]
        if previous is not None:
            channels = previous.shape[0]
            if parent == ("encoder", "projection"):
                previous = jnp.tile(previous, value.shape[-2] // channels)
            elif parent[0] == "recurrent":
                previous = jnp.pad(previous, (0, value.shape[-2] - channels))
            shape = (1,) * (value.ndim - 2) + (value.shape[-2], 1)
            rows = jnp.broadcast_to(active & previous.reshape(shape), value.shape)
            new, changed = jnp.where(rows, 0, new), changed | rows
        return new, changed

    leaves, structure = jax.tree_util.tree_flatten_with_path(weights)
    updates = [reset_leaf(path, value) for path, value in leaves]
    weights = jax.tree.unflatten(structure, [value for value, _ in updates])
    mask = jax.tree.unflatten(structure, [changed for _, changed in updates])
    if wrapped:
        params = {**params, "weights": weights}
        mask = {"weights": mask, "input_statistics": optax.MaskedNode()}
    else:
        params = weights
    optimizer_state = optax.tree_utils.tree_map_params(
        optimizer, lambda value, changed: jnp.where(changed, 0, value),
        train_state.opt_state, mask,
    )
    return train_state.replace(params=params, opt_state=optimizer_state)


def replace_after_update(train_state, replacement_state, key, config, *, optimizer):
    """Apply the selected replacement protocol on the lifetime update clock."""
    if config.protocol == "encoder-unit-replacement-v2":
        step = replacement_state.step + jnp.int32(1)
        active = ((step >= config.maturity_threshold)
                  & ((step - config.maturity_threshold) % config.reset_frequency == 0))
        next_key, reset_key = jax.random.split(key)
        updated = jax.lax.cond(
            _any_active(active),
            lambda state: _replace_encoder_units(
                state, optimizer, reset_key, config.reset_fraction, active
            ),
            lambda state: state,
            train_state,
        )
        metrics = ReplacementMetrics(active.astype(jnp.float32), jnp.where(active, step, -1))
        return updated, ReplacementState(step, next_key), metrics
    params,state,metrics = replacement_step(train_state.params,replacement_state,key,config)
    return train_state.replace(params=params),state,metrics
