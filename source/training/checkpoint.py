"""Minimal atomic checkpointing (replaces 5 checkpoint/identity/provenance files)."""

import json
import os
import tempfile
import zlib
from pathlib import Path
from typing import Any

import jax
from flax import serialization


def save_checkpoint(
    path: str | Path,
    state: Any,
    metadata: dict[str, Any] | None = None,
) -> Path:
    """Atomically write compressed Flax msgpack state + optional JSON metadata."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    host_state = jax.device_get(state)
    payload = zlib.compress(serialization.to_bytes(host_state), level=3)

    fd, tmp_name = tempfile.mkstemp(dir=target.parent, prefix=".ckpt_", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(payload)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, target)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise

    if metadata is not None:
        meta_path = target.with_suffix(target.suffix + ".json")
        meta_path.write_text(json.dumps(metadata, indent=2, sort_keys=True, default=str))
    return target


def load_checkpoint(path: str | Path, target_state: Any) -> Any:
    """Restore compressed Flax msgpack state onto ``target_state`` structure."""
    raw = zlib.decompress(Path(path).read_bytes())
    restored = serialization.from_bytes(target_state, raw)
    # Strip weak_type on load so restored arrays never trigger JAX retrace.
    return jax.tree_util.tree_map(
        lambda x: jax.numpy.asarray(x, dtype=jax.numpy.asarray(x).dtype), restored
    )