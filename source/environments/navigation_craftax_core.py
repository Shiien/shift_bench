"""Craftax world construction and NavigationCraftax transition dynamics."""

from importlib.metadata import version

import jax
import jax.numpy as jnp
from craftax.craftax.constants import Achievement, Action, BlockType
from craftax.craftax.craftax_state import Mobs, StaticEnvParams
from craftax.craftax.envs.craftax_symbolic_env import (
    CraftaxSymbolicEnvNoAutoReset,
)
from craftax.craftax.game_logic import craftax_step, is_game_over
from craftax.craftax.renderer import render_craftax_symbolic
from craftax.craftax.world_gen.world_gen import generate_world
from jax import lax

from source.environments.navigation_craftax import (
    NUM_ACHIEVEMENTS,
    NavigationEnvState,
    navigation_action,
    navigation_outcome,
)
from source.environments.transition import TIME_LIMIT_CAPABILITIES


def _empty_mobs(mobs):
    # Upstream spawn uses argmax even at zero configured capacity.
    levels = mobs.position.shape[0]
    return Mobs(
        position=jnp.zeros((levels, 1, 2), dtype=jnp.int32),
        health=jnp.ones((levels, 1), dtype=jnp.float32),
        mask=jnp.zeros((levels, 1), dtype=jnp.bool_),
        attack_cooldown=jnp.zeros((levels, 1), dtype=jnp.int32),
        type_id=jnp.zeros((levels, 1), dtype=jnp.int32),
    )


def _mobs(mobs, maximum):
    return _empty_mobs(mobs) if maximum == 0 else mobs


def stabilize_navigation_world(state, settings):
    """Normalize navigation starts and zero disabled combat buffers."""
    zero_tree = lambda tree: jax.tree_util.tree_map(jnp.zeros_like, tree)
    melee = _mobs(state.melee_mobs, settings.max_melee_mobs)
    ranged = _mobs(state.ranged_mobs, settings.max_ranged_mobs)
    passive = _mobs(state.passive_mobs, settings.max_passive_mobs)
    occupied = jnp.zeros_like(state.mob_map)
    for mobs, capacity in (
        (melee, settings.max_melee_mobs),
        (ranged, settings.max_ranged_mobs),
        (passive, settings.max_passive_mobs),
    ):
        if capacity:
            floor = jnp.arange(mobs.mask.shape[0])[:, None]
            occupied = occupied.at[
                floor, mobs.position[..., 0], mobs.position[..., 1]
            ].max(mobs.mask)
    return state.replace(
        melee_mobs=melee,
        ranged_mobs=ranged,
        passive_mobs=passive,
        mob_projectiles=zero_tree(state.mob_projectiles),
        player_projectiles=zero_tree(state.player_projectiles),
        mob_projectile_directions=jnp.zeros_like(state.mob_projectile_directions),
        player_projectile_directions=jnp.zeros_like(state.player_projectile_directions),
        growing_plants_positions=jnp.zeros_like(state.growing_plants_positions),
        growing_plants_age=jnp.zeros_like(state.growing_plants_age),
        growing_plants_mask=jnp.zeros_like(state.growing_plants_mask),
        mob_map=occupied,
        player_health=jnp.asarray(9.0, jnp.float32),
        player_food=jnp.asarray(9, jnp.int32),
        player_drink=jnp.asarray(9, jnp.int32),
        player_energy=jnp.asarray(9, jnp.int32),
        player_mana=jnp.asarray(9, jnp.int32),
        player_recover=jnp.asarray(0.0, jnp.float32),
        player_hunger=jnp.asarray(0.0, jnp.float32),
        player_thirst=jnp.asarray(0.0, jnp.float32),
        player_fatigue=jnp.asarray(0.0, jnp.float32),
        player_recover_mana=jnp.asarray(0.0, jnp.float32),
        monsters_killed=jnp.ones_like(state.monsters_killed) * 999,
    )


def _build_remove_lut(settings):
    """Build a 1D boolean lookup table for single-pass resource removal."""
    max_block_id = max(block.value for block in BlockType)
    lut = [False] * (max_block_id + 1)
    families = (
        (settings.remove_stone, (BlockType.STONE.value, BlockType.STALAGMITE.value)),
        (
            settings.remove_ores,
            (
                BlockType.COAL.value,
                BlockType.IRON.value,
                BlockType.DIAMOND.value,
                BlockType.SAPPHIRE.value,
                BlockType.RUBY.value,
            ),
        ),
        (settings.remove_water, (BlockType.WATER.value, BlockType.FOUNTAIN.value)),
        (
            settings.remove_trees,
            (
                BlockType.TREE.value,
                BlockType.FIRE_TREE.value,
                BlockType.ICE_SHRUB.value,
            ),
        ),
    )
    any_enabled = False
    for enabled, blocks in families:
        if enabled:
            any_enabled = True
            for block_id in blocks:
                lut[block_id] = True
    return jnp.asarray(lut, dtype=jnp.bool_) if any_enabled else None


class NavigationCraftaxCore(CraftaxSymbolicEnvNoAutoReset):
    """Single unbatched environment; outer adapter owns batching and resets."""

    capabilities = TIME_LIMIT_CAPABILITIES

    def __init__(self, settings, static_env_params, *, obs_dtype=jnp.bfloat16):
        super().__init__(static_env_params=static_env_params)
        self.settings = settings
        self.obs_dtype = obs_dtype
        self._remove_lut = _build_remove_lut(settings)

    def _initial_navigation_state(self, state):
        return NavigationEnvState(
            base_state=state,
            achievement_mask=jnp.zeros(NUM_ACHIEVEMENTS, dtype=jnp.bool_),
            num_target_achievements=jnp.int32(0),
            task_id=jnp.int32(0),
            phase_start_level=jnp.int32(0),
        )

    def reset_state(self, key, parameters):
        _, world_key = jax.random.split(key)
        state = generate_world(world_key, parameters, self.static_env_params)
        state = stabilize_navigation_world(state, self.settings)
        if self._remove_lut is not None:
            block_map = jnp.where(
                self._remove_lut[state.map], BlockType.GRASS.value, state.map
            )
            state = state.replace(map=block_map)
        return self._initial_navigation_state(state)

    def reset(self, key, parameters):
        navigation = self.reset_state(key, parameters)
        return self.observe(navigation), navigation

    def step(self, key, state, action, parameters):
        action = navigation_action(
            action,
            self.settings.forbid_ascend,
            self.settings.lock_player_level,
        )
        previous = state.base_state.achievements
        base_state, base_reward = craftax_step(
            key, state.base_state, action, parameters, self.static_env_params
        )
        game_terminal = is_game_over(
            base_state.replace(timestep=jnp.zeros_like(base_state.timestep)),
            parameters,
            self.static_env_params,
        )
        base_done = game_terminal | (base_state.timestep >= parameters.max_timesteps)
        outcome = navigation_outcome(
            previous,
            base_state.achievements,
            state.achievement_mask,
            base_reward,
            base_done,
            self.settings.use_original_reward,
        )
        navigation = state.replace(base_state=base_state)
        terminal = outcome.reached_goal | game_terminal
        all_new = (~previous) & base_state.achievements
        info = {
            "truncated": outcome.done & ~terminal,
            "discount": (~terminal).astype(jnp.float32),
            "reach_goal": outcome.reached_goal,
            "achievements_completed": outcome.achievements_completed,
            "achievements_total": state.num_target_achievements,
            "newly_unlocked_count": outcome.newly_unlocked_count,
            "newly_unlocked_any": jnp.any(outcome.newly_unlocked),
            "ood_all_newly_unlocked": all_new,
            "ood_all_active": base_state.achievements,
            "player_level": base_state.player_level,
            "task_id": state.task_id,
        }
        return (
            lax.stop_gradient(self.observe(navigation)),
            lax.stop_gradient(navigation),
            outcome.reward,
            outcome.done,
            info,
        )

    def observe(self, state):
        obs = render_craftax_symbolic(state.base_state)
        return obs if self.obs_dtype is None else obs.astype(self.obs_dtype)

    @property
    def name(self):
        return "Navigation-Craftax-Symbolic-v1"


def _static_environment_parameters(settings):
    parameters = StaticEnvParams()
    if settings.map_size is not None:
        parameters = parameters.replace(map_size=settings.map_size)
    return parameters.replace(
        max_melee_mobs=settings.max_melee_mobs,
        max_ranged_mobs=settings.max_ranged_mobs,
        max_passive_mobs=settings.max_passive_mobs,
        max_growing_plants=1,
    )


def _require_upstream_contract():
    expected = ("1.4.5", 43, NUM_ACHIEVEMENTS, 18, 19)
    observed = (
        version("craftax"),
        len(Action),
        len(Achievement),
        Action.DESCEND.value,
        Action.ASCEND.value,
    )
    if observed != expected:
        raise RuntimeError(
            f"NavigationCraftax requires upstream contract {expected!r}; "
            f"observed {observed!r}"
        )


def create_navigation_craftax_core(config, *, obs_dtype=jnp.bfloat16):
    _require_upstream_contract()
    static_parameters = _static_environment_parameters(config.static)
    core = NavigationCraftaxCore(
        config.static, static_parameters, obs_dtype=obs_dtype
    )
    parameters = core.default_params
    if config.static.max_timesteps is not None:
        parameters = parameters.replace(max_timesteps=config.static.max_timesteps)
    return core, parameters