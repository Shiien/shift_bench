"""Batched primitive routing, validation and per-lane environment RNG."""

from typing import Any, Callable, Tuple

import jax
import jax.numpy as jnp
from flax import struct

from source.actions.types import (
    PRIMITIVE,
    ActionAvailability,
    ActionCommand,
    ActionSpaceSpec,
    PolicyIndexSpec,
    RouterState,
    make_route_result,
    validate_router_shapes,
)
from source.environments.transition import make_lane_masked_step, mask_environment_step
from source.random import stable_fold_in, stable_split

_ENVIRONMENT_STREAM_TAG = 0x45564E52


@struct.dataclass
class RoutedStepRng:
    """Separate lane environment keys from one router decision key."""

    environment_keys: Any
    decision_key: Any


def initialize_environment_keys(master_key, batch_size):
    """Derive one persistent raw key for every environment lane."""
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    environment_root = stable_fold_in(master_key, _ENVIRONMENT_STREAM_TAG)
    return stable_split(environment_root, batch_size)


def require_environment_keys(keys, batch_size):
    """Reject scalar batch keys at the routed collector boundary."""
    keys = jnp.asarray(keys)
    if keys.shape != (batch_size, 2) or keys.dtype != jnp.uint32:
        raise ValueError(
            f"environment_rng must have raw uint32 shape ({batch_size}, 2)"
        )
    return keys


def split_environment_keys(keys):
    """Return candidate next keys and keys for the current environment step."""
    split = jax.vmap(lambda key: stable_split(key, 2))(keys)
    return split[:, 0], split[:, 1]


def select_environment_keys(current, candidate, env_advanced):
    """Commit RNG progress only in lanes whose environment advanced."""
    return jnp.where(env_advanced[:, None], candidate, current)


def route_environment_rng(rng):
    """Read environment keys while preserving direct scalar-router calls."""
    if isinstance(rng, RoutedStepRng):
        return rng.environment_keys
    return rng


def split_route_rng(rng):
    """Read environment and decision streams from a routed RNG value."""
    if isinstance(rng, RoutedStepRng):
        return rng.environment_keys, rng.decision_key
    return tuple(stable_split(rng, 2))


def masked_index_is_valid(index: Any, mask: Any) -> Any:
    """Check batched indices without relying on JAX's clipped gather behavior."""

    capacity = mask.shape[1]
    in_bounds = (index >= 0) & (index < capacity)
    safe_index = jnp.where(in_bounds, index, 0)
    selected = jnp.take_along_axis(mask, safe_index[:, None], axis=1)[:, 0]
    return in_bounds & selected


def map_global_to_local(
    global_action: Any,
    availability: ActionAvailability,
) -> Tuple[Any, Any]:
    """Return canonical no-op zero and false validity for illegal actions."""

    in_bounds = masked_index_is_valid(global_action, availability.primitive_mask)
    safe_index = jnp.where(in_bounds, global_action, 0)
    mapped = jnp.take_along_axis(
        availability.global_to_local, safe_index[:, None], axis=1
    )[:, 0]
    valid = in_bounds & (mapped >= 0)
    return jnp.where(valid, mapped, 0).astype(jnp.int32), valid


def validate_primitive_command(
    command: ActionCommand,
    availability: ActionAvailability,
    expected_policy_index: Any,
) -> Tuple[Any, Any]:
    """Validate primitive tag, inactive sentinels, owner, mask, and mapping."""

    local_action, mapped = map_global_to_local(command.primitive_action, availability)
    valid = (
        (command.command_kind == PRIMITIVE)
        & (command.option_index == 0)
        & (command.duration_index == 0)
        & (command.policy_index == expected_policy_index)
        & mapped
    )
    return jnp.where(valid, local_action, 0), valid


@struct.dataclass
class PrimitiveExecution:
    """One fail-closed environment step plus its local action identity."""

    transition: Any
    executed_env_action: Any
    command_valid: Any


def _batched(value, batch_size, width, dtype, name):
    value = jnp.asarray(value)
    if value.dtype != dtype:
        raise ValueError(f"{name} must have exact {dtype} dtype")
    if value.shape == (width,):
        return jnp.broadcast_to(value, (batch_size, width))
    if value.shape != (batch_size, width):
        raise ValueError(
            f"{name} must have shape ({width},) or ({batch_size}, {width})"
        )
    return value


def valid_mapping_rows(mask, mapping):
    local_capacity = mapping.shape[1]
    values_valid = jnp.where(
        mask,
        (mapping >= 0) & (mapping < local_capacity),
        mapping == -1,
    )
    # Dynamic mappings also occur in retained-world streams. Sorted adjacent
    # entries detect duplicates with O(batch * width) intermediate storage.
    ordered = jnp.sort(jnp.where(mask, mapping, -1), axis=-1)
    duplicate = (ordered[:, 1:] >= 0) & (ordered[:, 1:] == ordered[:, :-1])
    return jnp.all(values_valid, axis=1) & ~jnp.any(duplicate, axis=1)



def primitive_availability(action_mask, global_to_local, batch_size):
    """Normalize one task's primitive mask and mapping to batched arrays."""
    mask = jnp.asarray(action_mask)
    if mask.dtype != jnp.bool_ or mask.ndim not in (1, 2):
        raise ValueError("action_mask must be a boolean vector or matrix")
    width = mask.shape[-1]
    mask = _batched(mask, batch_size, width, jnp.bool_, "action_mask")
    if global_to_local is None:
        indices = jnp.arange(width, dtype=jnp.int32)
        mapping = jnp.where(mask, indices, -1)
    else:
        mapping = _batched(
            global_to_local, batch_size, width, jnp.int32, "global_to_local"
        )
    empty = jnp.zeros((batch_size, 0), dtype=jnp.bool_)
    availability = ActionAvailability(mask, empty, empty, mapping)
    availability.validate_for(ActionSpaceSpec(width, 0, 0))
    return availability


def make_mapped_primitive_step(
    step_fn: Callable, *, reward_channel_count=1, accept_canonical: bool = False
):
    """Map global ids, step valid lanes only, and expose the local id."""
    masked_step = make_lane_masked_step(
        step_fn,
        reward_channel_count=reward_channel_count,
        accept_canonical=accept_canonical,
    )

    def execute(
        rng,
        environment_state,
        observation,
        global_action,
        action_mask,
        global_to_local=None,
    ):
        global_action = jnp.asarray(global_action)
        if global_action.ndim != 1 or global_action.dtype != jnp.int32:
            raise ValueError("global_action must be an int32 vector")
        availability = primitive_availability(
            action_mask, global_to_local, global_action.shape[0]
        )
        local_action, command_valid = map_global_to_local(
            global_action, availability
        )
        command_valid &= valid_mapping_rows(
            availability.primitive_mask,
            availability.global_to_local,
        )
        local_action = jnp.where(command_valid, local_action, 0)
        transition = masked_step(
            rng, environment_state, observation, local_action, command_valid
        )
        return PrimitiveExecution(transition, local_action, command_valid)

    return execute


def make_flat_router(
    step_fn: Callable[..., Any],
    action_spec: ActionSpaceSpec,
    policy_spec: PolicyIndexSpec,
) -> Callable[..., Any]:
    """Assemble a flat router around a lane-masked functional step."""
    policy_spec.validate_for(action_spec)
    def route(
        params: Any,
        router_state: RouterState,
        environment_state: Any,
        observation: Any,
        command: ActionCommand,
        availability: ActionAvailability,
        rng_key: Any,
    ) -> Any:
        del params
        validate_router_shapes(command, router_state, availability, action_spec)
        local_action, valid = validate_primitive_command(
            command,
            availability,
            policy_spec.flat_policy_index,
        )
        raw_step = step_fn(
            route_environment_rng(rng_key),
            environment_state,
            observation,
            local_action,
            valid,
        )
        step = mask_environment_step(raw_step, environment_state, observation, valid)
        return make_route_result(
            step,
            router_state,
            local_action,
            env_advanced=valid,
            command_valid=valid,
        )

    return route
