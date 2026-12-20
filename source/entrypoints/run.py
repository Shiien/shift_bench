"""Unified CLI and multi-phase continual runner for multi-seed PQN.

Executes full ContinualSchedule streams (all phases + full R[seed, j, i] matrix
evaluation + baseline_reset boundary resets), writing Schema v2 results:
  - metrics.npz (eval_return/length/completed/frames, train_frames/return/loss/epsilon)
  - summary.json (allow_nan=False, raw EoP/FR mean & sample SD, throughput)
  - final_state.msgpack.zlib (local checkpoint)
"""

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from source.config.loader import load_config, load_schedule, to_dict
from source.config.schema import ContinualSchedule, ObservationLayout, TrainConfig
from source.environments.factory import create_training_environment
from source.environments.navigation_craftax import NavigationCraftaxEnvironment
from source.models.agents import RecurrentPQNAgent
from source.models.blocks import MinAtarEncoder, VectorEncoder, initialize_lstm_state
from source.models.input_renorm import apply_with_input_renorm, initialized_parameters
from source.training.checkpoint import load_checkpoint, save_checkpoint
from source.training.eval import make_eval_fn
from source.training.loop import PQNSeedBatchTrainer
from source.training.methods import (
    CLMethod,
    ComposeMethod,
    EWCMethod,
    PackNetMethod,
    ReplacementMethod,
    ReplayMethod,
    SupermaskMethod,
)
from source.training.option_method import OptionMethod
from source.training.types import TrainState


def build_agent(config: TrainConfig, num_actions: int):
    compute_dtype = jnp.bfloat16 if config.model.bf16_compute else jnp.float32
    if config.environment.observation_layout is ObservationLayout.NHWC:
        encoder = MinAtarEncoder(
            hidden_size=config.model.hidden_size,
            input_channels=config.model.minatar_channels,
            compute_dtype=compute_dtype,
        )
    else:
        encoder = VectorEncoder(
            hidden_size=config.model.hidden_size,
            layer_count=config.model.encoder_layers,
            input_batch_renorm=config.model.input_renorm,
            compute_dtype=compute_dtype,
        )
    agent = RecurrentPQNAgent(
        encoder=encoder,
        action_count=num_actions,
        hidden_size=config.model.hidden_size,
        add_last_reward=config.model.add_last_reward,
        phase_id_count=config.model.phase_id_count,
        task_head_slots=config.model.task_head_slots,
    )

    def init_params_fn(rng, obs):
        batch = obs.shape[0]
        rec = initialize_lstm_state(batch, config.model.hidden_size, jnp.float32)
        weights = agent.init(
            rng,
            rec,
            obs,
            jnp.ones(batch, dtype=jnp.bool_),
            jnp.zeros(batch, dtype=jnp.int32),
            jnp.zeros(batch, dtype=jnp.float32),
            jnp.int32(config.phase_id),
        )["params"]
        return initialized_parameters(weights, obs, config.model.input_renorm)

    def apply_fn(params, recurrent, obs, last_done, last_action, last_reward, phase_id):
        return apply_with_input_renorm(
            agent, config.model.input_renorm, params, recurrent, obs,
            last_done, last_action, last_reward, phase_id,
        )

    def init_recurrent_fn(num_envs: int):
        return initialize_lstm_state(num_envs, config.model.hidden_size, jnp.float32)

    return apply_fn, init_params_fn, init_recurrent_fn


def build_cl_method(config: TrainConfig, apply_fn, init_params_fn, init_recurrent_fn) -> CLMethod:
    parts = [p.strip().lower() for p in config.method.split("+") if p.strip()]
    kw = config.method_kwargs
    built: list[CLMethod] = []
    for name in parts:
        if name in ("baseline", "none", "pqn", "multi_head", "baseline_reset"):
            continue
        elif name == "ewc":
            from source.extensions.continual.regularizers import EWCConfig
            built.append(EWCMethod(EWCConfig(**kw.get("ewc", {}))))
        elif name == "replay":
            from source.extensions.replay.buffer import ReplayBufferConfig
            from source.extensions.replay.der import DERConfig
            der_kw = dict(kw.get("replay", {}))
            buf_cfg = ReplayBufferConfig(**der_kw.pop("buffer"))
            built.append(ReplayMethod(DERConfig(buffer=buf_cfg, **der_kw), apply_fn))
        elif name == "packnet":
            from source.extensions.continual.masks import MagnitudeFreezingConfig
            built.append(PackNetMethod(MagnitudeFreezingConfig(**kw.get("packnet", {}))))
        elif name in ("supermask", "supsup"):
            from source.extensions.continual.masks import SupermaskConfig
            sm_kw = kw.get("supermask") or kw.get("supsup") or {}
            built.append(SupermaskMethod(SupermaskConfig(**sm_kw), config.model.phase_id_count))
        elif name in ("replacement", "cb"):
            from source.extensions.continual.periodic_replacement import PeriodicReplacementConfig
            rep_kw = dict(kw.get("replacement") or kw.get("cb") or {})
            if "maturity_threshold" not in rep_kw or "reset_frequency" not in rep_kw:
                rep_cfg = PeriodicReplacementConfig.from_update_budget(config.rollout.num_updates)
            else:
                rep_cfg = PeriodicReplacementConfig(**rep_kw)
            built.append(ReplacementMethod(rep_cfg))
        elif name in ("dceo", "dceo_aux_only", "diayn", "metra"):
            built.append(
                OptionMethod(name, config, apply_fn, init_params_fn, init_recurrent_fn, **kw.get(name, {}))
            )
        else:
            raise ValueError(f"Unknown continual learning method: {name!r}")
    if not built:
        return CLMethod()
    return built[0] if len(built) == 1 else ComposeMethod(built)


def save_schema_v2_results(
    out_dir: Path,
    *,
    config: TrainConfig,
    seeds: list[int],
    eval_return: np.ndarray,
    eval_length: np.ndarray,
    eval_completed: np.ndarray,
    eval_frames: np.ndarray,
    train_frames: np.ndarray,
    train_return: np.ndarray,
    train_loss: np.ndarray,
    train_epsilon: np.ndarray,
    elapsed_sec: float,
    suite: str,
    regime: str,
    job_id: str = "",
    train_episode_count: np.ndarray | None = None,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    eval_return = np.asarray(eval_return, dtype=np.float32)
    eval_length = np.asarray(eval_length, dtype=np.float32)
    eval_completed = np.asarray(eval_completed, dtype=np.float32)

    episode_metrics = (
        {"train_episode_count": np.asarray(train_episode_count, dtype=np.int32)}
        if train_episode_count is not None else {}
    )
    np.savez_compressed(
        out_dir / "metrics.npz",
        eval_return=eval_return,
        eval_length=eval_length,
        eval_completed=eval_completed,
        eval_frames=np.asarray(eval_frames, dtype=np.int64),
        train_frames=np.asarray(train_frames, dtype=np.int64),
        train_return=np.asarray(train_return, dtype=np.float32),
        train_loss=np.asarray(train_loss, dtype=np.float32),
        train_epsilon=np.asarray(train_epsilon, dtype=np.float32),
        **episode_metrics,
    )

    n_phases, n_tasks = eval_return.shape[1], eval_return.shape[2]
    diag_len = min(n_phases, n_tasks)
    seed_eop = np.mean(eval_return[:, np.arange(diag_len), np.arange(diag_len)], axis=-1)
    seed_fr = np.mean(eval_return[:, -1, :], axis=-1)
    ddof = 1 if len(seeds) > 1 else 0
    total_frames = int(train_frames[-1]) if train_frames.size else 0

    summary = {
        "schema_version": 2,
        "job_id": job_id or config.environment.name,
        "suite": suite,
        "regime": regime,
        "method": config.method,
        "seeds": list(seeds),
        "num_seeds": len(seeds),
        "num_phases": n_phases,
        "num_eval_tasks": n_tasks,
        "eval_policy": "greedy_eps0",
        "uncertainty_type": "sample_sd",
        "raw_eop_mean": float(np.mean(seed_eop)),
        "raw_eop_sd": float(np.std(seed_eop, ddof=ddof)),
        "raw_fr_mean": float(np.mean(seed_fr)),
        "raw_fr_sd": float(np.std(seed_fr, ddof=ddof)),
        "total_frames_per_seed": total_frames,
        "elapsed_sec": round(float(elapsed_sec), 2),
        "total_fps": round(float(total_frames * len(seeds)) / max(elapsed_sec, 1e-6), 1),
    }
    (out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return summary


def run_continual_schedule(
    schedule: ContinualSchedule,
    seeds: list[int],
    *,
    output_dir: str | Path = "runs/default",
    resume_from: str | Path | None = None,
    log_stride: int = 10,
) -> dict[str, Any]:
    """Execute every phase of a ContinualSchedule and build full R[seed, j, i] matrix."""
    t0 = time.time()
    first_cfg = schedule.tasks[0].config
    obs_dtype = jnp.bfloat16 if first_cfg.model.bf16_compute else jnp.float32
    num_actions = len(first_cfg.environment.action_mask)
    apply_fn, init_params_fn, init_recurrent_fn = build_agent(first_cfg, num_actions)
    method = build_cl_method(first_cfg, apply_fn, init_params_fn, init_recurrent_fn)
    ewc_interval = first_cfg.method_kwargs.get("ewc", {}).get("consolidation_interval")
    if ewc_interval is not None:
        print(f"[{schedule.job_id}] ewc_consolidation_interval={ewc_interval}", flush=True)
    is_reset_method = first_cfg.method == "baseline_reset"
    print(
        f"[{schedule.job_id}] lr={first_cfg.optimizer.learning_rate} "
        f"lr_linear_decay={first_cfg.optimizer.linear_decay} "
        f"lr_decay_updates={first_cfg.rollout.num_updates_decay}",
        flush=True,
    )

    # Build phase environments & compiled evaluators once.
    phase_envs = [create_training_environment(t.config, obs_dtype=obs_dtype) for t in schedule.tasks]
    eval_fns = [
        make_eval_fn(env, apply_fn, init_recurrent_fn, max_steps=schedule.eval_max_steps)
        for env in phase_envs
    ]
    eval_masks = [jnp.asarray(t.config.environment.action_mask, dtype=jnp.bool_) for t in schedule.tasks]
    eval_phase_ids = [jnp.int32(t.config.phase_id) for t in schedule.tasks]

    trainer = PQNSeedBatchTrainer(
        phase_envs[0], apply_fn, init_params_fn, init_recurrent_fn, first_cfg,
        method=method,
        cache_dir=os.environ.get("JAX_COMPILATION_CACHE_DIR", first_cfg.cache_dir),
        bf16_compute=first_cfg.model.bf16_compute,
    )
    state = trainer.init_seeds(seeds, num_actions)
    if resume_from is not None:
        state = load_checkpoint(resume_from, state)

    # MinAtar games have different EnvState types. Initialize each game once
    # and keep its state and observation across visits. The learner keeps a
    # single recurrent state and the previous transition across game switches.
    retain_minatar_worlds = schedule.continuous_mode and schedule.suite == "minatar"
    minatar_worlds = {}
    if retain_minatar_worlds:
        first_game = first_cfg.environment.name
        minatar_worlds[first_game] = (state.rollout.obs, state.rollout.env_state)
        seed_keys = jnp.stack([jax.random.PRNGKey(seed) for seed in seeds])
        for task, env in zip(schedule.tasks, phase_envs):
            game = task.config.environment.name
            if game not in minatar_worlds:
                world_index = len(minatar_worlds)
                keys = jax.vmap(lambda key: jax.random.fold_in(key, world_index))(seed_keys)
                minatar_worlds[game] = jax.jit(jax.vmap(env.reset))(keys)

    eval_params = jax.jit(jax.vmap(method.evaluation_params, in_axes=(0, 0, None)))
    init_optimizer_state = jax.jit(jax.vmap(trainer.tx.init))
    reset_method_optimizer = jax.jit(method.reset_pqn_optimizer)
    n_seeds = len(seeds)
    n_phases = len(schedule.tasks)
    R_ret = np.zeros((n_seeds, n_phases, n_phases), dtype=np.float32)
    R_len = np.zeros((n_seeds, n_phases, n_phases), dtype=np.float32)
    R_comp = np.zeros((n_seeds, n_phases, n_phases), dtype=np.float32)
    eval_frames_list: list[int] = []
    tr_frames_list, tr_ret_list, tr_loss_list, tr_eps_list = [], [], [], []
    tr_count_list = []
    stride = max(1, int(log_stride))
    cumulative_frames = 0

    for j, task in enumerate(schedule.tasks):
        cfg = task.config
        env = phase_envs[j]
        print(
            f"[{schedule.job_id}] phase={j + 1}/{n_phases} updates={task.num_updates} "
            f"eps_start={cfg.pqn.eps_start} eps_finish={cfg.pqn.eps_finish} "
            f"eps_decay={cfg.pqn.eps_decay}",
            flush=True,
        )
        # Switch active phase environment; reset params + optimizer on boundary for baseline_reset (TIL only).
        trainer.env = env
        trainer.config = cfg
        if retain_minatar_worlds:
            game = cfg.environment.name
            obs, env_state = minatar_worlds.pop(game)
            state = state.replace(rollout=state.rollout.replace(obs=obs, env_state=env_state))
        elif j > 0 and schedule.continuous_mode and isinstance(env, NavigationCraftaxEnvironment):
            previous_task = schedule.tasks[j - 1].config.environment.navigation.task
            shift_floor = env.initial_task.player_level != previous_task.player_level

            def switch_phase(obs, env_state):
                return env.switch_phase(obs, env_state, shift_floor=shift_floor)

            obs, env_state = jax.jit(jax.vmap(switch_phase))(
                state.rollout.obs, state.rollout.env_state
            )
            state = state.replace(rollout=state.rollout.replace(obs=obs, env_state=env_state))
        if j > 0 and not schedule.continuous_mode:
            reset_keys = jnp.stack([jax.random.PRNGKey(s * 1000 + j) for s in seeds])
            new_obs, new_env_state = jax.jit(jax.vmap(env.reset))(reset_keys)
            new_rec = jax.vmap(lambda _: init_recurrent_fn(env.num_envs))(reset_keys)
            state = state.replace(
                rollout=state.rollout.replace(
                    env_state=new_env_state,
                    obs=new_obs,
                    recurrent=new_rec,
                    last_action=jnp.zeros((n_seeds, env.num_envs), dtype=jnp.int32),
                    last_reward=jnp.zeros((n_seeds, env.num_envs), dtype=jnp.float32),
                    last_done=jnp.ones((n_seeds, env.num_envs), dtype=jnp.bool_),
                )
            )
            if is_reset_method:
                # Reinitialize network parameters and optimizer state while keeping lifetime update_step!
                def _reset_learner(k, ob, step):
                    p = init_params_fn(k, ob)
                    return TrainState(params=p, opt_state=trainer.tx.init(p), update_step=step)

                new_train = jax.jit(jax.vmap(_reset_learner))(reset_keys, new_obs, state.train.update_step)
                state = state.replace(train=new_train)
            else:
                opt_state = init_optimizer_state(state.train.params)
                cl_state = reset_method_optimizer(state.cl)
                state = state.replace(train=state.train.replace(opt_state=opt_state), cl=cl_state)

        chunk_fn = trainer.make_chunk_fn(
            task.num_updates,
            reset_eps_schedule=(not schedule.continuous_mode),
        )
        state, metrics = chunk_fn(state, eval_masks[j], eval_phase_ids[j])
        if retain_minatar_worlds:
            minatar_worlds[game] = (state.rollout.obs, state.rollout.env_state)

        # Record downsampled training curves for this phase.
        idx = np.arange(0, task.num_updates, stride, dtype=np.int64)
        if idx[-1] != task.num_updates - 1:
            idx = np.append(idx, task.num_updates - 1)
        phase_frames = cumulative_frames + (idx + 1) * cfg.rollout.transitions_per_update
        cumulative_frames += task.num_updates * cfg.rollout.transitions_per_update
        tr_frames_list.append(phase_frames)
        tr_ret_list.append(np.asarray(metrics.ep_return)[:, idx])
        if stride == 1:
            tr_count_list.append(np.asarray(metrics.ep_count))
        tr_loss_list.append(np.asarray(metrics.loss)[:, idx])
        tr_eps_list.append(np.asarray(metrics.epsilon)[:, idx])
        eval_frames_list.append(cumulative_frames)

        if not schedule.continuous_mode:
            state = trainer.end_phase(state, action_mask=eval_masks[j], phase_id=eval_phase_ids[j])

        # Evaluate across all tasks i after phase j -> row R[:, j, :].
        for i in range(n_phases):
            ekeys = jnp.stack([jax.random.PRNGKey(s + 10_000 + j * 100 + i) for s in seeds])
            params = eval_params(state.train.params, state.cl, eval_phase_ids[i])
            em = eval_fns[i](params, ekeys, eval_masks[i], eval_phase_ids[i])
            R_ret[:, j, i] = np.asarray(em.mean_return)
            R_len[:, j, i] = np.asarray(em.mean_length)
            R_comp[:, j, i] = np.asarray(em.completed_fraction)

    elapsed = time.time() - t0
    out_dir = Path(output_dir)
    save_checkpoint(out_dir / "final_state.msgpack.zlib", state, metadata={"job_id": schedule.job_id, "suite": schedule.suite})
    return save_schema_v2_results(
        out_dir,
        config=first_cfg,
        seeds=seeds,
        eval_return=R_ret,
        eval_length=R_len,
        eval_completed=R_comp,
        eval_frames=np.asarray(eval_frames_list, dtype=np.int64),
        train_frames=np.concatenate(tr_frames_list, axis=0),
        train_return=np.concatenate(tr_ret_list, axis=1),
        train_loss=np.concatenate(tr_loss_list, axis=1),
        train_epsilon=np.concatenate(tr_eps_list, axis=1),
        elapsed_sec=elapsed,
        suite=schedule.suite,
        regime=schedule.regime,
        job_id=schedule.job_id,
        train_episode_count=np.concatenate(tr_count_list, axis=1) if tr_count_list else None,
    )


def main():
    parser = argparse.ArgumentParser(description="Multi-seed PQN continual RL runner.")
    parser.add_argument("--config", required=True, help="Path to worker job_spec.json or ContinualSchedule/TrainConfig JSON")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--output-dir", default="runs/default")
    parser.add_argument("--resume", default=None)
    parser.add_argument("--log-stride", type=int, default=None)
    args = parser.parse_args()

    raw = json.loads(Path(args.config).read_text(encoding="utf-8"))
    if ("job_id" in raw and "suite" in raw) or "tasks" in raw:
        schedule = load_schedule(args.config)
    else:
        cfg = load_config(args.config)
        from source.config.schema import ContinualTask
        schedule = ContinualSchedule(
            tasks=(ContinualTask(name="phase_0", config=cfg, num_updates=cfg.rollout.num_updates),),
            continuous_mode=False,
            suite=cfg.environment.name,
            regime="TIL",
            job_id=cfg.environment.name,
        )
    summary = run_continual_schedule(
        schedule, args.seeds, output_dir=args.output_dir, resume_from=args.resume, log_stride=args.log_stride if args.log_stride is not None else raw.get("log_stride", 10)
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
