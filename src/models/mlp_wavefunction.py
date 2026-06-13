"""Multi-Layer Perceptron wavefunction ansatz."""

import flax.linen as nn
import jax.numpy as jnp


class MLPWavefunction(nn.Module):
    """Deep neural network wavefunction."""

    hidden_dims: tuple = (64, 64)
    activation: str = "gelu"

    @nn.compact
    def __call__(self, x):
        act_fn = getattr(nn, self.activation)
        for dim in self.hidden_dims:
            x = nn.Dense(features=dim, param_dtype=complex)(x)
            x = act_fn(x)
        # Output single complex log-amplitude
        x = nn.Dense(features=1, param_dtype=complex)(x)
        return jnp.squeeze(x, axis=-1)
