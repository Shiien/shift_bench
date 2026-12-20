# ShiftBench

ShiftBench is a continual reinforcement learning benchmark built on a recurrent Parallelised Q-Network (PQN) backbone. It evaluates adaptation across four task streams and three information regimes with five independent seeds (`[0, 1, 2, 3, 4]`) per configuration.

## Benchmark Overview

- **Task streams**
  - **Craftax CR (`compositional`)**: 12 phases with expanding cumulative rewards (20M frames/phase/seed).
  - **Craftax DR (`task_incremental_12`)**: 12 phases with disjoint active reward objectives (20M frames/phase/seed).
  - **Craftax ES (`domain_incremental_8`)**: 8 phases with environment shifts (floor, layout, mobs, resources) under a fixed reward (20M frames/phase/seed).
  - **MinAtar (`minatar`)**: 9 phases revisiting 4 games (`B -> F -> B -> F -> S -> B -> F -> S -> A`, 15M frames/phase/seed, 1,000-step Freeway episode limit).
- **Information regimes**
  - **`TIL` (task-aware)**: Explicit phase ID and task-boundary events provided; phase-local epsilon restart.
  - **`CIL` (task-unaware)**: Phase ID withheld; task-boundary events provided; phase-local epsilon restart.
  - **`Online` (task-agnostic)**: Phase ID and task-boundary events withheld; constant exploration (`epsilon = 0.01`).
- **Methods (106 total configurations × 5 seeds)**
  - **Main grid (92)**: `baseline` (PQN), `ewc`, `cb` (periodic encoder-unit replacement), `replay` (DER reservoir/uniform), `dceo`, `diayn`, and `metra` across all three regimes; `packnet` and `supsup` in `TIL` only.
  - **Ablations & references (10)**: 4 `TIL` `baseline_reset` normalization references, 4 `TIL` `multi_head` variants, and 2 additional DR DCEO option counts (`num_options=2, 4`).
  - **Hybrids (4)**: `dceo+ewc` and `diayn+replay` in `TIL` on MinAtar and Craftax ES.

All evaluations use greedy policies (`epsilon = 0`).

## Repository Layout

```text
.
├── configs/
│   └── jobs.jsonl          # Canonical manifest of all 106 benchmark configurations
├── scripts/
│   ├── aggregate.py        # Aggregate metrics.npz into summary tables and rliable scores
│   ├── generate_jobs.py    # Regenerate configs/jobs.jsonl
│   ├── launch_node.sh      # Launch parallel single-GPU workers on a node
│   ├── plot_curves.py      # Plot training return curves from metrics.npz
│   ├── status.py           # Monitor multi-GPU worker progress and clean stale locks
│   └── worker.py           # Single-GPU worker with shared-metadata / local-IO split
├── source/
│   ├── actions/            # Action-space alignment and MinAtar slot mapping
│   ├── algorithms/         # PQN losses and TD(lambda) targets
│   ├── config/             # Schedule expansion and job_spec validation
│   ├── entrypoints/        # CLI runner (source.entrypoints.run)
│   ├── environments/       # Craftax and MinAtar wrappers and retained worlds
│   ├── extensions/         # Continual learning, options, replay, and representation modules
│   ├── models/             # Encoders, recurrent LSTM core, and Q-heads
│   └── training/           # Training loop, evaluation, checkpointing, and method hooks
├── LICENSE
└── requirements.txt
```

## Installation

Python 3.10 is recommended:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
# Install CUDA 12 plugin on GPU hosts:
pip install jax-cuda12-plugin==0.5.3
```

## Usage

### 1. Run a single configuration

Extract one line from `configs/jobs.jsonl` into a JSON file (e.g., `job_spec.json`), then run:

```bash
python -m source.entrypoints.run \
  --config job_spec.json \
  --seeds 0 1 2 3 4 \
  --output-dir runs/Q_M_TIL_baseline
```

Each run writes `metrics.npz`, `summary.json`, and `final_state.msgpack.zlib` to `--output-dir`.

### 2. Regenerate the benchmark manifest

```bash
python scripts/generate_jobs.py --output configs/jobs.jsonl
# Or omit scheduling metadata (wave, preferred_node, estimated_cost, config_hash):
python scripts/generate_jobs.py --output configs/jobs.jsonl --public-only
```

### 3. Run the full suite across multiple GPUs

```bash
export NFS_ROOT=/path/to/shared/run_root
export LOCAL_SSD=/path/to/local/storage
export GPUS="0 1 2 3 4 5 6 7"

NODE_ID=0 bash scripts/launch_node.sh
python scripts/status.py --nfs-root "${NFS_ROOT}"
```

### 4. Aggregate results and plot curves

```bash
python scripts/aggregate.py --nfs-root "${NFS_ROOT}" --output summary_table.csv
python scripts/plot_curves.py --nfs-root "${NFS_ROOT}" --out-dir plots/training_curves
```

## Evaluation Results

The standalone raw evaluation archive (`shiftbench_results.zip`, containing all 106 configurations' `job_spec.json`, `metrics.npz`, checksums, and analysis scripts) is distributed separately via GitHub Releases rather than tracked in Git.

## License

This project is released under the [MIT License](LICENSE).
