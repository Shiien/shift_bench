"""Minimal Flax struct state containers for PQN continual RL on L40S.

No Python callables (apply_fn, optimizer) are stored inside JAX pytrees,
eliminating runtime-binding strip/rebind boilerplate.
"""

from typing import Any

import jax
from flax import struct


@struct.dataclass
class TrainState:
    """Pure-array PQN learner state (pass apply_fn/tx as static closures)."""

    params: Any
    opt_state: Any
    update_step: jax.Array


@struct.dataclass
class RolloutState:
    """Per-seed environment and recurrent carry across rollout chunks."""

    rng: jax.Array
    env_state: Any
    obs: jax.Array
    recurrent: Any
    last_action: jax.Array
    last_reward: jax.Array
    last_done: jax.Array


@struct.dataclass
class LearnerState:
    """Unified per-seed state carried across multi-seed vmap + lax.scan."""

    train: TrainState
    rollout: RolloutState
    cl: Any = None


@struct.dataclass
class Transition:
    """Compact rollout step record; optional fields are None unless needed by CL method."""

    obs: jax.Array
    action: jax.Array
    reward: jax.Array
    done: jax.Array
    last_action: jax.Array
    last_reward: jax.Array
    last_done: jax.Array
    q_max: jax.Array
    ep_return: jax.Array
    ep_length: jax.Array
    returned_episode: jax.Array
    q_values: Any = None       # populated only when Replay/DER needs full Q logits
    recurrent: Any = None      # populated only when Replay/DER needs step recurrent state
    option_index: Any = None   # populated only when OptionMethod is active


@struct.dataclass
class TrainMetrics:
    """Per-update scalar metrics returned by the training scan."""

    loss: jax.Array
    q_loss: jax.Array
    extra_loss: jax.Array
    q_mean: jax.Array
    target_mean: jax.Array
    epsilon: jax.Array
    ep_return: jax.Array
    ep_length: jax.Array
    ep_count: jax.Array
