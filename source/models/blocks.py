"""L40S-optimized observation encoders (8-ch MinAtar, BF16 AMP) and reset-aware LSTM."""

import flax.linen as nn
import jax
import jax.numpy as jnp


class MinAtarEncoder(nn.Module):
    """Two-convolution MinAtar encoder aligned to 8 NHWC channels for Tensor Cores."""

    hidden_size: int = 128
    input_channels: int = 8
    compute_dtype: object = jnp.bfloat16

    @nn.compact
    def __call__(self, observation):
        x = jnp.asarray(observation, dtype=self.compute_dtype)
        if x.ndim != 4 or x.shape[1:] != (10, 10, self.input_channels):
            raise ValueError(
                f"MinAtarEncoder expects NHWC shape (B, 10, 10, {self.input_channels})"
            )
        x = nn.Conv(
            features=16,
            kernel_size=(3, 3),
            strides=(1, 1),
            padding="VALID",
            dtype=self.compute_dtype,
            param_dtype=jnp.float32,
            kernel_init=nn.initializers.he_normal(),
            name="conv1",
        )(x)
        x = nn.LayerNorm(dtype=jnp.float32, name="conv1_norm")(x.astype(jnp.float32)).astype(self.compute_dtype)
        x = nn.relu(x)
        x = nn.Conv(
            features=32,
            kernel_size=(3, 3),
            strides=(1, 1),
            padding="VALID",
            dtype=self.compute_dtype,
            param_dtype=jnp.float32,
            kernel_init=nn.initializers.he_normal(),
            name="conv2",
        )(x)
        x = nn.LayerNorm(dtype=jnp.float32, name="conv2_norm")(x.astype(jnp.float32)).astype(self.compute_dtype)
        x = nn.relu(x)
        x = x.reshape((x.shape[0], -1))
        x = nn.Dense(
            self.hidden_size,
            dtype=self.compute_dtype,
            param_dtype=jnp.float32,
            kernel_init=nn.initializers.he_normal(),
            bias_init=nn.initializers.zeros_init(),
            name="projection",
        )(x)
        x = nn.LayerNorm(dtype=jnp.float32, name="projection_norm")(x.astype(jnp.float32)).astype(self.compute_dtype)
        return nn.relu(x)


class VectorEncoder(nn.Module):
    """Symbolic vector MLP encoder running matmuls in BF16 and LayerNorm in FP32."""

    hidden_size: int = 128
    layer_count: int = 2
    input_batch_renorm: bool = False
    compute_dtype: object = jnp.bfloat16

    @nn.compact
    def __call__(self, observation):
        x = jnp.asarray(observation, dtype=self.compute_dtype)
        if x.ndim < 2:
            raise ValueError("VectorEncoder expects a final feature axis")
        if self.input_batch_renorm:
            scale = self.param("input_scale", nn.initializers.ones_init(), (x.shape[-1],))
            bias = self.param("input_bias", nn.initializers.zeros_init(), (x.shape[-1],))
            x = (x.astype(jnp.float32) * scale + bias).astype(self.compute_dtype)
        for index in range(self.layer_count):
            x = nn.Dense(
                self.hidden_size,
                dtype=self.compute_dtype,
                param_dtype=jnp.float32,
                kernel_init=nn.initializers.lecun_normal(),
                bias_init=nn.initializers.zeros_init(),
                name=f"dense_{index}",
            )(x)
            x = nn.LayerNorm(dtype=jnp.float32, name=f"norm_{index}")(x.astype(jnp.float32)).astype(self.compute_dtype)
            x = nn.relu(x)
        return x


def initialize_lstm_state(batch_size: int, hidden_size: int, dtype=jnp.float32):
    """Return zero `(cell, hidden)` state in FP32 for recurrent stability."""
    shape = (batch_size, hidden_size)
    return (jnp.zeros(shape, dtype), jnp.zeros(shape, dtype))


class ResetLSTMCell(nn.Module):
    hidden_size: int
    compute_dtype: object = jnp.bfloat16

    @nn.compact
    def __call__(self, carry, inputs):
        features, reset = inputs
        mask = jnp.asarray(reset, dtype=jnp.bool_)[..., None]
        carry = jax.tree_util.tree_map(
            lambda prev: jnp.where(mask, jnp.zeros_like(prev), prev), carry
        )
        carry, output = nn.OptimizedLSTMCell(
            self.hidden_size,
            dtype=self.compute_dtype,
            param_dtype=jnp.float32,
            name="lstm",
        )(carry, features.astype(self.compute_dtype))
        return jax.tree_util.tree_map(lambda x: x.astype(jnp.float32), carry), output


ScannedResetLSTMCell = nn.scan(
    ResetLSTMCell,
    variable_broadcast="params",
    split_rngs={"params": False},
    in_axes=0,
    out_axes=0,
)


class RecurrentCore(nn.Module):
    hidden_size: int
    compute_dtype: object = jnp.bfloat16

    @nn.compact
    def __call__(self, initial_state, features, resets):
        features = jnp.asarray(features)
        resets = jnp.asarray(resets, dtype=jnp.bool_)
        return ScannedResetLSTMCell(
            self.hidden_size, compute_dtype=self.compute_dtype, name="lstm_scan"
        )(initial_state, (features, resets))
