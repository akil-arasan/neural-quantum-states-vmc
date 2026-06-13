"""Complex-valued Restricted Boltzmann Machine for Neural Quantum States.

Implements log psi(sigma) = sum_j log_cosh(W sigma + b) + a . sigma
with numerically stable complex log-cosh via NetKet's nknn.log_cosh.
"""

import flax.linen as nn
import jax.numpy as jnp
import netket.nn as nknn


class ComplexRBM(nn.Module):
    """Complex RBM wavefunction ansatz.

    Args:
        alpha: Hidden unit density (num_hidden = alpha * num_visible).
        use_visible_bias: Whether to include visible bias parameters.
    """

    alpha: int = 4
    use_visible_bias: bool = True

    @nn.compact
    def __call__(self, x):
        num_visible = x.shape[-1]
        num_hidden = self.alpha * num_visible

        # Hidden layer: theta_j = sum_i W_ji sigma_i + b_j
        theta = nn.Dense(
            features=num_hidden,
            use_bias=True,
            param_dtype=complex,
            kernel_init=nn.initializers.normal(stddev=0.01),
            bias_init=nn.initializers.normal(stddev=0.01),
        )(x)

        # log psi = sum_j log_cosh(theta_j)
        log_psi = jnp.sum(nknn.log_cosh(theta), axis=-1)

        # Visible bias: a . sigma
        if self.use_visible_bias:
            visible_bias = self.param(
                "visible_bias", nn.initializers.zeros, (num_visible,), complex
            )
            log_psi += jnp.dot(x, visible_bias)

        return log_psi
