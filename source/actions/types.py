"""Static action specifications and fixed-shape JAX routing values."""

from dataclasses import dataclass
from numbers import Integral
from typing import Any

import jax.numpy as jnp
import numpy as np
from flax import struct

from source.diagnostics import assertions_enabled
from source.environments.transition import EnvironmentStep


PRIMITIVE = 0
CONTROLLER = 1


def _require_vector(name: str, value: Any, batch_size: int, dtype: Any) -> None:
    if getattr(value, "shape", None) != (batch_size,):
        raise ValueError(f"{name} must have shape ({batch_size},)")
    if getattr(value, "dtype", None) != dtype:
        label = "boolean" if dtype == jnp.bool_ else "int32"
        raise ValueError(f"{name} must have exact {label} dtype")


def _require_host_integer(name: str, value: int, minimum: int) -> None:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise TypeError(f"{name} must be an integer")
    if value < minimum:
        raise ValueError(f"{name} must be at least {minimum}")


@dataclass(frozen=True)
class ActionSpaceSpec:
    """Host-side action capacities fixed before compilation."""

    primitive_capacity: int
    option_capacity: int
    duration_capacity: int

    def __post_init__(self) -> None:
        _require_host_integer("primitive_capacity", self.primitive_capacity, 1)
        _require_host_integer("option_capacity", self.option_capacity, 0)
        _require_host_integer("duration_capacity", self.duration_capacity, 0)


@dataclass(frozen=True)
class PolicyIndexSpec:
    """Host-side encoding from policy roles to stable integer indices."""

    policy_capacity: int
    flat_policy_index: int
    controller_policy_index: int
    option_policy_offset: int

    def __post_init__(self) -> None:
        _require_host_integer("policy_capacity", self.policy_capacity, 1)
        _require_host_integer("flat_policy_index", self.flat_policy_index, 0)
        _require_host_integer(
            "controller_policy_index", self.controller_policy_index, 0
        )
        _require_host_integer("option_policy_offset", self.option_policy_offset, 0)
        indices = (self.flat_policy_index, self.controller_policy_index)
        if not all(value < self.policy_capacity for value in indices):
            raise ValueError("policy indices must lie inside policy_capacity")

    def option_policy_index(self, option_index: Any) -> Any:
        return self.option_policy_offset + option_index

    def validate_for(self, action_spec: ActionSpaceSpec) -> None:
        required = self.option_policy_offset + action_spec.option_capacity
        if required > self.policy_capacity:
            raise ValueError("option policies exceed policy_capacity")



@struct.dataclass
class ActionAvailability:
    """Normalized batched masks and stable global-to-local mapping."""

    primitive_mask: Any
    option_mask: Any
    duration_mask: Any
    global_to_local: Any

    def validate_for(self, spec: ActionSpaceSpec) -> None:
        arrays = (
            self.primitive_mask,
            self.option_mask,
            self.duration_mask,
            self.global_to_local,
        )
        if any(getattr(value, "ndim", None) != 2 for value in arrays):
            raise ValueError("ActionAvailability must use normalized batched arrays")
        batch_sizes = {value.shape[0] for value in arrays}
        widths = tuple(value.shape[1] for value in arrays)
        expected = (
            spec.primitive_capacity,
            spec.option_capacity,
            spec.duration_capacity,
            spec.primitive_capacity,
        )
        if len(batch_sizes) != 1 or widths != expected:
            raise ValueError(f"ActionAvailability shapes must have widths {expected}")
        if any(value.dtype != jnp.bool_ for value in arrays[:3]):
            raise ValueError("availability masks must have boolean dtype")
        if self.global_to_local.dtype != jnp.int32:
            raise ValueError("global_to_local must have exact int32 dtype")

    def validate_host_values(
        self,
        spec: ActionSpaceSpec,
        *,
        required_branches: tuple[str, ...] = (),
    ) -> None:
        """Validate runtime mapping values before handing them to a JIT kernel."""

        self.validate_for(spec)
        mask = np.asarray(self.primitive_mask)
        mapped = np.asarray(self.global_to_local)
        if not np.array_equal(mask, mapped >= 0):
            raise ValueError(
                "primitive mask must be true iff global_to_local is nonnegative"
            )
        if np.any(mapped[~mask] != -1):
            raise ValueError("unavailable primitive mappings must use -1")
        if np.any(mapped[mask] >= spec.primitive_capacity):
            raise ValueError("local primitive mapping exceeds primitive capacity")
        branch_masks = {
            "primitive": mask,
            "option": np.asarray(self.option_mask),
            "duration": np.asarray(self.duration_mask),
        }
        unknown = set(required_branches) - set(branch_masks)
        if unknown:
            raise ValueError(f"unknown availability branches: {sorted(unknown)}")
        for name in required_branches:
            missing = np.flatnonzero(~np.any(branch_masks[name], axis=1))
            if missing.size:
                raise ValueError(
                    f"{name} availability has no legal action at row {missing[0]}"
                )


@struct.dataclass
class ActionCommand:
    """One discriminated command pytree shared by all assembled routers."""

    command_kind: Any
    primitive_action: Any
    option_index: Any
    duration_index: Any
    policy_index: Any

    def validate_for(self, batch_size: int) -> None:
        """Require one exact int32 command value per batch lane."""
        for name in (
            "command_kind",
            "primitive_action",
            "option_index",
            "duration_index",
            "policy_index",
        ):
            _require_vector(name, getattr(self, name), batch_size, jnp.int32)


@struct.dataclass
class RouterState:
    """Per-environment hierarchy state with no overloaded sentinels."""

    active_option: Any
    option_active: Any
    remaining_duration: Any
    phase: Any

    def validate_for(self, batch_size: int) -> None:
        """Require normalized vectors and non-overloaded boolean activity."""
        _require_vector("active_option", self.active_option, batch_size, jnp.int32)
        _require_vector("option_active", self.option_active, batch_size, jnp.bool_)
        _require_vector(
            "remaining_duration", self.remaining_duration, batch_size, jnp.int32
        )
        _require_vector("phase", self.phase, batch_size, jnp.int32)


@struct.dataclass
class RouteResult:
    """Router-authoritative transition result."""

    environment_state: Any
    router_state: RouterState
    next_observation: Any
    bootstrap_observation: Any
    executed_env_action: Any
    reward_channels: Any
    terminated: Any
    truncated: Any
    discount: Any
    reset: Any
    env_advanced: Any
    command_valid: Any
    capability_payload: Any


def validate_router_shapes(
    command: ActionCommand,
    state: RouterState,
    availability: ActionAvailability,
    spec: ActionSpaceSpec,
) -> None:
    """Validate static shapes and exact dtypes, including under JIT tracing."""
    availability.validate_for(spec)
    batch_size = availability.primitive_mask.shape[0]
    command.validate_for(batch_size)
    state.validate_for(batch_size)


def validate_router_inputs(
    command: ActionCommand,
    state: RouterState,
    availability: ActionAvailability,
    spec: ActionSpaceSpec,
    *,
    required_branches: tuple[str, ...],
) -> None:
    """Run complete host validation before compiling or entering a task."""
    validate_router_shapes(command, state, availability, spec)
    availability.validate_host_values(spec, required_branches=required_branches)


def require_valid_commands(command_valid: Any) -> Any:
    """Fail at a host task boundary if any routed command was rejected."""
    if not assertions_enabled(default=True):
        return command_valid
    valid = np.asarray(command_valid)
    if valid.dtype != np.bool_:
        raise ValueError("command_valid must have boolean dtype")
    invalid_count = int(np.count_nonzero(~valid))
    if invalid_count:
        raise RuntimeError(
            f"{invalid_count} invalid command lanes reached task boundary"
        )
    return command_valid


def make_route_result(
    step: EnvironmentStep,
    router_state: RouterState,
    executed_env_action: Any,
    env_advanced: Any,
    command_valid: Any,
    capability_payload: Any = (),
) -> RouteResult:
    """Project a normalized environment step into the common route schema."""

    return RouteResult(
        environment_state=step.environment_state,
        router_state=router_state,
        next_observation=step.next_observation,
        bootstrap_observation=step.bootstrap_observation,
        executed_env_action=executed_env_action,
        reward_channels=step.reward_channels,
        terminated=step.terminated,
        truncated=step.truncated,
        discount=step.discount,
        reset=step.reset,
        env_advanced=env_advanced,
        command_valid=command_valid,
        capability_payload=capability_payload,
    )
