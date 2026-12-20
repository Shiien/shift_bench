"""Minimal PQN recurrent agent with automatic (T * B) encoder flattening."""

import flax.linen as nn
import jax
import jax.numpy as jnp

from source.models.blocks import RecurrentCore


class PQNHead(nn.Module):
    action_count: int

    @nn.compact
    def __call__(self, features):
        return nn.Dense(
            self.action_count,
            dtype=jnp.float32,
            param_dtype=jnp.float32,
            kernel_init=nn.initializers.lecun_normal(),
            bias_init=nn.initializers.zeros_init(),
            name="q",
        )(features.astype(jnp.float32))


class TaskRoutedPQNHead(nn.Module):
    """Multi-head PQN output routing one head per task slot in FP32."""

    action_count: int
    task_head_slots: tuple[int, ...]

    @nn.compact
    def __call__(self, features, phase_id):
        if phase_id is None:
            raise ValueError("phase_id is required for multi-head routing")
        phase_id = jnp.broadcast_to(jnp.asarray(phase_id, dtype=jnp.int32), features.shape[:-1])
        head_count = max(self.task_head_slots) + 1
        outputs = nn.Dense(
            head_count * self.action_count,
            dtype=jnp.float32,
            param_dtype=jnp.float32,
            kernel_init=nn.initializers.lecun_normal(),
            name="q",
        )(features.astype(jnp.float32))
        heads = outputs.reshape((*features.shape[:-1], head_count, self.action_count))
        slot = jnp.asarray(self.task_head_slots, dtype=jnp.int32)[phase_id]
        return jnp.take_along_axis(heads, slot[..., None, None], axis=-2).squeeze(-2)


def _dynamic_input(value, shape, dtype, name: str):
    if value is None:
        raise ValueError(f"{name} is required by the model input contract")
    arr = jnp.asarray(value, dtype=dtype)
    return jnp.broadcast_to(arr, shape) if arr.ndim == 0 else arr


def _sequence_inputs(
    encoder, observation, last_done, last_action, last_reward, phase_id,
    *, require_reward: bool, phase_id_count: int,
):
    observation = jnp.asarray(observation)
    last_done = jnp.asarray(last_done, dtype=jnp.bool_)
    last_action = jnp.asarray(last_action, dtype=jnp.int32)
    shape = last_done.shape
    rewards = _dynamic_input(last_reward, shape, jnp.float32, "last_reward") if require_reward else None
    phases = _dynamic_input(phase_id, shape, jnp.int32, "phase_id") if phase_id_count else None

    single_step = last_done.ndim == 1
    if single_step:
        encoded = encoder(observation)
        return (
            encoded[None],
            last_done[None],
            last_action[None],
            None if rewards is None else rewards[None],
            None if phases is None else phases[None],
            True,
        )
    # Sequence input (T, B, ...): flatten (T * B) into ONE large GEMM/Conv on L40S!
    t, b = last_done.shape
    flattened = observation.reshape((t * b,) + observation.shape[2:])
    encoded = encoder(flattened).reshape((t, b, -1))
    return encoded, last_done, last_action, rewards, phases, False


def _append_context(features, actions, action_count, rewards, phases, phase_id_count):
    context = [jax.nn.one_hot(actions, action_count, dtype=features.dtype)]
    if rewards is not None:
        context.append(rewards[..., None].astype(features.dtype))
    if phases is not None:
        context.append(jax.nn.one_hot(phases, phase_id_count, dtype=features.dtype))
    return jnp.concatenate([features, *context], axis=-1)


class RecurrentPQNAgent(nn.Module):
    """PQN recurrent agent supporting both single-step (B,) and sequence (T, B) calls."""

    encoder: nn.Module
    action_count: int
    hidden_size: int
    add_last_reward: bool = False
    phase_id_count: int = 0
    task_head_slots: tuple[int, ...] = ()

    @nn.compact
    def __call__(
        self, recurrent, observation, last_done, last_action,
        last_reward=None, phase_id=None,
    ):
        features, resets, actions, rewards, phases, single_step = _sequence_inputs(
            self.encoder,
            observation,
            last_done,
            last_action,
            last_reward,
            phase_id,
            require_reward=self.add_last_reward,
            phase_id_count=self.phase_id_count,
        )
        routed = bool(self.task_head_slots)
        features = _append_context(
            features,
            actions,
            self.action_count,
            rewards,
            None if routed else phases,
            self.phase_id_count,
        )
        recurrent, features = RecurrentCore(
            self.hidden_size,
            compute_dtype=getattr(self.encoder, "compute_dtype", jnp.bfloat16),
            name="recurrent",
        )(recurrent, features, resets)
        if routed:
            q_values = TaskRoutedPQNHead(
                self.action_count, self.task_head_slots, name="task_heads"
            )(features, phases)
        else:
            q_values = PQNHead(self.action_count, name="pqn_head")(features)
        if single_step:
            q_values = q_values[0]
        return recurrent, q_values
