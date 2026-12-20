"""Shared runtime assertion mode for training, evaluation and throughput runs."""
import argparse
from contextlib import contextmanager
from contextvars import ContextVar
from functools import partial

import jax
import jax.numpy as jnp
from jax.custom_batching import custom_vmap


_enabled = ContextVar("source_assertions", default=None)


def add_assertion_argument(parser):
    parser.add_argument(
        "--assertions", action=argparse.BooleanOptionalAction, default=argparse.SUPPRESS,
        help="enable runtime diagnostic assertions (default: disabled)",
    )


def assertions_enabled(*, default=False):
    """Standalone verification APIs may opt in unless a caller selected a mode."""
    selected = _enabled.get()
    return default if selected is None else selected


@custom_vmap
def _all_valid(flags):
    return jnp.all(flags)


@_all_valid.def_vmap
def _all_valid_batch(axis_size, in_batched, flags):
    # Keep the predicate unbatched so vmap does not run both cond branches.
    return _all_valid(flags), False


@partial(jax.jit, static_argnames=("message",))
def _assert_valid_in_jit(flags, message):
    def raise_error():
        raise ValueError(message)

    def report():
        jax.debug.callback(raise_error)

    jax.lax.cond(_all_valid(flags), lambda: None, report)


def validate_rows(flags, message):
    """Reject concrete invalid rows and check traced rows in diagnostic mode."""
    if not isinstance(flags, jax.core.Tracer):
        valid = jnp.all(flags)
        if not isinstance(valid, jax.core.Tracer) and not bool(valid):
            raise ValueError(message)
    if assertions_enabled():
        _assert_valid_in_jit(flags, message)


@contextmanager
def runtime_assertions(enabled):
    """Switch modes between runs, including repeated CLI calls in one process."""
    previous = _enabled.get()
    if previous is enabled:
        yield
        return
    # Assertion branches are chosen during Python tracing. Invalidate existing
    # jit traces when entering and leaving a different mode.
    if enabled != assertions_enabled():
        jax.clear_caches()
    token = _enabled.set(enabled)
    try:
        yield
    finally:
        _enabled.reset(token)
        if enabled != assertions_enabled():
            jax.clear_caches()


@jax.jit
def _tree_all_finite(tree):
    checks = [jnp.all(jnp.isfinite(x)) for x in jax.tree.leaves(tree)]
    return jnp.all(jnp.stack(checks)) if checks else jnp.bool_(True)


def assert_finite(tree, message):
    if assertions_enabled() and not bool(_tree_all_finite(tree)):
        raise RuntimeError(message)
