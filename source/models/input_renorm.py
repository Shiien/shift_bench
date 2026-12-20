"""Minimal Input BatchRenorm for PQN symbolic vectors (FP32 moments)."""

from functools import wraps
from inspect import signature

import jax
import jax.numpy as jnp
import optax

_EPSILON = 0.001
_WARMUP_STEPS = 1000
_RAMP_STEPS = 4000


def initialized_parameters(weights, observation, enabled: bool):
    if not enabled:
        return weights
    shape = (observation.shape[-1],)
    stats = dict(
        mean=jnp.zeros(shape, jnp.float32),
        variance=jnp.ones(shape, jnp.float32),
        steps=jnp.float32(0),
    )
    return dict(weights=weights, input_statistics=stats)


def normalize_observation(observation, stats):
    stats = jax.lax.stop_gradient(stats)
    centered = (observation.astype(jnp.float32) - stats["mean"]) * jax.lax.rsqrt(
        stats["variance"] + _EPSILON
    )
    if "r" in stats:
        centered = centered * stats["r"] + stats["d"]
    return centered.astype(observation.dtype)


def apply_with_input_renorm(module, enabled: bool, parameters, recurrent, observation, *context):
    if enabled:
        observation = normalize_observation(observation, parameters["input_statistics"])
        parameters = parameters["weights"]
    return module.apply({"params": parameters}, recurrent, observation, *context)


def weights_optimizer(optimizer, enabled: bool):
    if not enabled:
        return optimizer
    return optax.masked(optimizer, dict(weights=True, input_statistics=False))


def minibatch_statistics(previous, observation):
    """Return current batch moments/corrections and updated running moments."""
    x = jnp.asarray(observation, jnp.float32)
    axes = tuple(range(x.ndim - 1))
    mean = jnp.mean(x, axis=axes)
    variance = jnp.var(x, axis=axes)
    batch_std = jnp.sqrt(variance + _EPSILON)
    running_std = jnp.sqrt(previous["variance"] + _EPSILON)
    progress = jnp.clip((previous["steps"] - _WARMUP_STEPS) / _RAMP_STEPS, 0.0, 1.0)
    r_max = 1.0 + 2.0 * progress
    d_max = 5.0 * progress
    r = jnp.clip(batch_std / running_std, 1.0 / r_max, r_max)
    d = jnp.clip((mean - previous["mean"]) / running_std, -d_max, d_max)
    effective = dict(mean=mean, variance=variance, steps=previous["steps"], r=r, d=d)
    first = previous["steps"] == 0
    following = dict(
        mean=jnp.where(first, mean, 0.999 * previous["mean"] + 0.001 * mean),
        variance=jnp.where(first, variance, 0.999 * previous["variance"] + 0.001 * variance),
        steps=previous["steps"] + 1,
    )
    return effective, following


def with_minibatch_statistics(update):
    """Use training moments for this loss and persist updated running moments."""
    batch_argument = tuple(signature(update).parameters)[1]

    @wraps(update)
    def wrapped(state, *args, **kwargs):
        if not isinstance(state.params, dict) or "input_statistics" not in state.params:
            return update(state, *args, **kwargs)
        batch = args[0] if args else kwargs[batch_argument]
        transitions = getattr(batch, "transitions", batch)
        effective, following = minibatch_statistics(
            state.params["input_statistics"], transitions.observation
        )
        training = state.replace(params={**state.params, "input_statistics": effective})
        updated, metrics = update(training, *args, **kwargs)
        return updated.replace(params={**updated.params, "input_statistics": following}), metrics

    return wrapped
