"""Multi-Layer Perceptron wavefunction ansatz for Neural Quantum States.

A deep feedforward network mapping spin configurations to log-amplitudes.
Uses complex-valued parameters with tanh activation (holomorphic).
"""

import flax.linen as nn
import jax.numpy as jnp


class MLPWavefunction(nn.Module):
    """Deep neural network wavefunction.

    Args:
        hidden_dims: Tuple of hidden layer sizes.
    """

    hidden_dims: tuple = (32, 32)

    @nn.compact
    def __call__(self, x):
        for dim in self.hidden_dims:
            x = nn.Dense(
                features=dim,
                param_dtype=complex,
                kernel_init=nn.initializers.normal(stddev=0.01),
                bias_init=nn.initializers.normal(stddev=0.01),
            )(x)
            x = jnp.tanh(x)

        # Output single complex log-amplitude
        x = nn.Dense(features=1, param_dtype=complex)(x)
        return jnp.squeeze(x, axis=-1)
