"""Pure action catalog, validation and schedule-wide identity resolution."""

from dataclasses import dataclass, replace
from numbers import Integral
from types import MappingProxyType
from typing import Iterable, Sequence

MINATAR_LOCAL_ACTION_NAMES = MappingProxyType(
    {
        "Breakout-MinAtar": ("noop", "left", "right"),
        "Freeway-MinAtar": ("noop", "up", "down"),
        "SpaceInvaders-MinAtar": ("noop", "left", "right", "fire"),
        "Asterix-MinAtar": ("noop", "left", "up", "right", "down"),
    }
)


NAVIGATION_CRAFTAX_LOCAL_ACTION_NAMES = (
    "noop", "left", "right", "up", "down", "do", "sleep",
    "place_stone", "place_table", "place_furnace", "place_plant",
    "make_wood_pickaxe", "make_stone_pickaxe", "make_iron_pickaxe",
    "make_wood_sword", "make_stone_sword", "make_iron_sword", "rest",
    "descend", "ascend", "make_diamond_pickaxe", "make_diamond_sword",
    "make_iron_armour", "make_diamond_armour", "shoot_arrow",
    "make_arrow", "cast_fireball", "cast_iceball", "place_torch",
    "drink_potion_red", "drink_potion_green", "drink_potion_blue",
    "drink_potion_pink", "drink_potion_cyan", "drink_potion_yellow",
    "read_book", "enchant_sword", "enchant_armour", "make_torch",
    "level_up_dexterity", "level_up_strength",
    "level_up_intelligence", "enchant_bow",
)


def known_local_action_names(environment_name):
    """Return frozen local identities, or ``None`` for unknown adapters."""
    if environment_name == "Navigation-Craftax-Symbolic-v1":
        return NAVIGATION_CRAFTAX_LOCAL_ACTION_NAMES
    return MINATAR_LOCAL_ACTION_NAMES.get(environment_name)


def _validate_names(environment, mask, error_type):
    names = environment.local_action_names
    if names is None:
        return
    if not names or any(not isinstance(name, str) or not name for name in names):
        raise error_type(
            "environment.local_action_names must contain non-empty strings"
        )
    if len(set(names)) != len(names):
        raise error_type("environment.local_action_names must be unique")
    if environment.global_to_local is None and not _is_local_mask(names, mask):
        raise error_type(
            "unresolved local_action_names require a true local prefix"
        )


def _is_local_mask(names, mask):
    if mask is None or len(mask) < len(names):
        return False
    if len(mask) == len(names):
        return any(mask)
    return all(mask[: len(names)]) and not any(mask[len(names) :])


def _require_local_id_space(environment, local_ids, error_type):
    names = environment.local_action_names
    if names is not None:
        if any(local_id >= len(names) for local_id in local_ids):
            raise error_type("global_to_local exceeds declared local actions")
        return
    count = len(local_ids)
    if tuple(sorted(local_ids)) != tuple(range(count)):
        raise error_type("global_to_local must cover contiguous local ids")


def _validate_mapping(environment, mask, error_type):
    mapping = environment.global_to_local
    if mapping is None:
        return
    if not mapping or any(
        isinstance(value, bool) or not isinstance(value, Integral) or value < -1
        for value in mapping
    ):
        raise error_type(
            "environment.global_to_local must contain integers >= -1"
        )
    if mask is None or len(mapping) != len(mask):
        raise error_type(
            "environment.global_to_local must match action_mask length"
        )
    if tuple(value >= 0 for value in mapping) != tuple(mask):
        raise error_type("action_mask must be true iff global_to_local >= 0")
    local_ids = tuple(value for value in mapping if value >= 0)
    if len(set(local_ids)) != len(local_ids):
        raise error_type("global_to_local legal local ids must be unique")
    _require_local_id_space(environment, local_ids, error_type)


def validate_environment_actions(environment, mask, error_type):
    """Validate optional action identity metadata without importing JAX."""
    _validate_names(environment, mask, error_type)
    _validate_mapping(environment, mask, error_type)


def _validated_actions(actions: Sequence[str]) -> tuple[str, ...]:
    actions = tuple(actions)
    if not actions:
        raise ValueError("each task must expose at least one primitive action")
    if any(not isinstance(name, str) or not name for name in actions):
        raise ValueError("action names must be non-empty strings")
    if len(set(actions)) != len(actions):
        raise ValueError("duplicate primitive action in one task")
    return actions


@dataclass(frozen=True)
class PrimitiveActionRegistry:
    names: tuple[str, ...]

    def __post_init__(self):
        _validated_actions(self.names)

    @property
    def capacity(self) -> int:
        return len(self.names)

    def global_to_local(self, local_actions: Sequence[str]):
        import jax.numpy as jnp

        local_actions = _validated_actions(local_actions)
        unknown = set(local_actions).difference(self.names)
        if unknown:
            raise ValueError(
                f"local action is not present in frozen registry: {sorted(unknown)}"
            )
        local_indices = {name: index for index, name in enumerate(local_actions)}
        return jnp.asarray(
            [local_indices.get(name, -1) for name in self.names],
            dtype=jnp.int32,
        )

    def primitive_mask(self, local_actions: Sequence[str]):
        return self.global_to_local(local_actions) >= 0


def build_primitive_registry(
    task_action_names: Iterable[Sequence[str]],
) -> PrimitiveActionRegistry:
    """Append first occurrences in schedule order without renumbering."""
    tasks = tuple(task_action_names)
    if not tasks:
        raise ValueError("at least one task is required to build a registry")
    names: list[str] = []
    seen: set[str] = set()
    for task_actions in tasks:
        for name in _validated_actions(task_actions):
            if name not in seen:
                names.append(name)
                seen.add(name)
    return PrimitiveActionRegistry(tuple(names))


def _local_prefix_mapping(mask):
    return tuple(index if enabled else -1 for index, enabled in enumerate(mask))


def resolved_action_mapping(environment, capacity=None):
    """Return fixed-width host mask/mapping tuples for one task."""
    mask = tuple(environment.action_mask or ())
    if not any(mask):
        raise ValueError("task requires a resolved non-empty action_mask")
    validate_environment_actions(environment, mask, ValueError)
    mapping = environment.global_to_local
    mapping = _local_prefix_mapping(mask) if mapping is None else tuple(mapping)
    if len(mapping) != len(mask):
        raise ValueError("global_to_local must match the global action width")
    if tuple(value >= 0 for value in mapping) != mask:
        raise ValueError("action mask must exactly match mapped global actions")
    if capacity is None:
        capacity = len(mapping)
    if len(mapping) > capacity:
        raise ValueError("task action mapping exceeds frozen capacity")
    padding = (-1,) * (capacity - len(mapping))
    mapping = mapping + padding
    return tuple(value >= 0 for value in mapping), mapping


@dataclass(frozen=True)
class ScheduleActionPlan:
    """Schedule-wide action identities and resolved per-task mappings."""

    registry: PrimitiveActionRegistry
    environments: tuple


def _declared_capacity(environment):
    mapping = environment.global_to_local
    if mapping is not None:
        return len(mapping)
    return len(environment.action_mask)


def _extend_slots(slots, capacity):
    slots.extend([None] * max(0, capacity - len(slots)))


def _bind_named_mapping(slots, environment):
    for global_id, local_id in enumerate(environment.global_to_local):
        if local_id < 0:
            continue
        name = environment.local_action_names[local_id]
        if name in slots and slots.index(name) != global_id:
            raise ValueError("action name conflicts with explicit global mapping")
        if slots[global_id] not in (None, name):
            raise ValueError("explicit global mapping conflicts with action name")
        slots[global_id] = name


def _materialize_names(slots):
    reserved = {name for name in slots if name is not None}
    names = []
    synthetic_id = 0
    for name in slots:
        while name is None:
            candidate = f"__global_primitive_{synthetic_id}__"
            synthetic_id += 1
            if candidate not in reserved:
                name = candidate
        names.append(name)
    return tuple(names)


def _build_registry(environments):
    slots = []
    reserved_width = 0
    for environment in environments:
        declared = environment.local_action_names
        mapping = environment.global_to_local
        if mapping is not None:
            reserved_width = max(reserved_width, len(mapping))
            _extend_slots(slots, len(mapping))
            if declared is not None:
                _bind_named_mapping(slots, environment)
            continue
        if declared is None:
            reserved_width = max(reserved_width, _declared_capacity(environment))
            _extend_slots(slots, reserved_width)
            continue
        _extend_slots(slots, _declared_capacity(environment))
        for name in declared:
            if name in slots:
                continue
            if None in slots[reserved_width:]:
                slots[slots.index(None, reserved_width)] = name
            else:
                slots.append(name)
    return PrimitiveActionRegistry(_materialize_names(slots))


def _attach_known_action_names(environment):
    names = known_local_action_names(environment.name)
    if names is None:
        return environment
    declared = environment.local_action_names
    if declared is not None and tuple(declared) != names:
        raise ValueError("declared actions conflict with environment catalog")
    return replace(environment, local_action_names=names)


def _require_stable_cross_environment_identity(environments):
    if len({environment.name for environment in environments}) <= 1:
        return
    ambiguous = tuple(
        environment.name
        for environment in environments
        if environment.local_action_names is None
        and environment.global_to_local is None
    )
    if ambiguous:
        raise ValueError(
            "schedules with distinct environment names require stable action "
            "identity via local_action_names or explicit global_to_local; "
            f"missing for {ambiguous}"
        )


def _validate_environment(environment):
    if environment.action_mask is None:
        raise ValueError("each task requires a resolved action_mask")
    validate_environment_actions(
        environment, environment.action_mask, ValueError
    )


def _named_mapping(environment, registry):
    local_indices = {
        name: index
        for index, name in enumerate(environment.local_action_names)
    }
    local_mask = environment.action_mask
    return tuple(
        local_indices[name]
        if name in local_indices and local_mask[local_indices[name]]
        else -1
        for name in registry.names
    )


def _explicit_mapping(environment, capacity):
    mapping = tuple(environment.global_to_local)
    return mapping + (-1,) * (capacity - len(mapping))


def _prefix_mapping(environment, capacity):
    local_mask = tuple(environment.action_mask)
    return tuple(
        index if index < len(local_mask) and local_mask[index] else -1
        for index in range(capacity)
    )


def _resolve_environment(environment, registry):
    if environment.global_to_local is not None:
        mapping = _explicit_mapping(environment, registry.capacity)
    elif environment.local_action_names is not None:
        mapping = _named_mapping(environment, registry)
    else:
        mapping = _prefix_mapping(environment, registry.capacity)
    return replace(
        environment,
        action_mask=tuple(value >= 0 for value in mapping),
        global_to_local=mapping,
    )


def build_schedule_action_plan(environments) -> ScheduleActionPlan:
    """Freeze registry order and normalize every task to its global width."""
    environments = tuple(
        _attach_known_action_names(environment)
        for environment in environments
    )
    if not environments:
        raise ValueError("at least one task environment is required")
    _require_stable_cross_environment_identity(environments)
    for environment in environments:
        _validate_environment(environment)
    registry = _build_registry(environments)
    resolved = tuple(
        _resolve_environment(environment, registry)
        for environment in environments
    )
    return ScheduleActionPlan(registry, resolved)
