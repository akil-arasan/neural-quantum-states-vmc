"""VMC observable estimation from trained variational states.

Estimates magnetization and correlations using the trained NQS:
- m_z: diagonal, computed directly from sampled configurations
- m_x: off-diagonal, computed via NetKet's expect (wavefunction ratios)
- C_zz(r): diagonal, computed from sample correlations
"""

import numpy as np
import netket as nk


def estimate_magnetization_z(vstate: nk.vqs.MCState, num_sites: int) -> tuple[float, float]:
    """Estimate m_z = (1/N) sum_i <sigma^z_i> from VMC samples.

    Since sigma^z is diagonal in the computational basis, we average
    directly over sampled configurations.

    Returns:
        (mean, error)
    """
    # Sample configurations: shape (n_samples, N), values +/-1
    samples = np.array(vstate.samples).reshape(-1, num_sites)
    # m_z per sample
    mz_samples = samples.mean(axis=1)
    return float(mz_samples.mean()), float(mz_samples.std() / np.sqrt(len(mz_samples)))


def estimate_abs_magnetization_z(vstate: nk.vqs.MCState, num_sites: int) -> tuple[float, float]:
    """Estimate |m_z| = sqrt(<M_z^2>)/N from VMC samples.

    Returns:
        (mean, error)
    """
    samples = np.array(vstate.samples).reshape(-1, num_sites)
    # M_z = sum_i sigma_i for each sample
    Mz_samples = samples.sum(axis=1)
    Mz2_mean = float((Mz_samples**2).mean())
    abs_mz = np.sqrt(max(Mz2_mean, 0.0)) / num_sites
    # Bootstrap error estimate
    Mz2_err = float((Mz_samples**2).std() / np.sqrt(len(Mz_samples)))
    # Propagate error: d(sqrt(x))/dx = 1/(2*sqrt(x))
    if Mz2_mean > 0:
        abs_mz_err = Mz2_err / (2.0 * np.sqrt(Mz2_mean) * num_sites)
    else:
        abs_mz_err = 0.0
    return abs_mz, abs_mz_err


def estimate_magnetization_x(vstate: nk.vqs.MCState, num_sites: int) -> tuple[float, float]:
    """Estimate m_x = (1/N) sum_i <sigma^x_i> using NetKet expect.

    sigma^x is off-diagonal, so we use wavefunction ratio estimation.

    Returns:
        (mean, error)
    """
    hilbert = vstate.hilbert
    # Build m_x operator
    mx_op = sum(nk.operator.spin.sigmax(hilbert, i) for i in range(num_sites))
    mx_op = mx_op / num_sites

    stats = vstate.expect(mx_op)
    return float(stats.mean.real), float(stats.error_of_mean.real)


def estimate_correlation_zz(vstate: nk.vqs.MCState, num_sites: int) -> np.ndarray:
    """Estimate connected correlation C_zz(r) from VMC samples.

    C_zz(r) = (1/N) sum_i [<sigma^z_i sigma^z_{i+r}> - <sigma^z_i><sigma^z_{i+r}>]

    Since sigma^z is diagonal, compute directly from sampled configurations.

    Returns:
        Array of shape (num_sites//2 + 1,) for r = 0, 1, ..., N//2.
    """
    samples = np.array(vstate.samples).reshape(-1, num_sites)
    n_samples = len(samples)

    # Per-site means
    sz_mean = samples.mean(axis=0)  # shape (N,)

    max_r = num_sites // 2 + 1
    corr = np.zeros(max_r)

    for r in range(max_r):
        c_r = 0.0
        for i in range(num_sites):
            j = (i + r) % num_sites
            # <sigma_i sigma_j> - <sigma_i><sigma_j>
            sisj_mean = (samples[:, i] * samples[:, j]).mean()
            c_r += sisj_mean - sz_mean[i] * sz_mean[j]
        corr[r] = c_r / num_sites

    return corr


def estimate_all_observables(vstate: nk.vqs.MCState, num_sites: int) -> dict:
    """Estimate all observables from a trained variational state.

    Returns dict with keys: mz, mz_err, abs_mz, abs_mz_err, mx, mx_err, corr_zz
    """
    mz, mz_err = estimate_magnetization_z(vstate, num_sites)
    abs_mz, abs_mz_err = estimate_abs_magnetization_z(vstate, num_sites)
    mx, mx_err = estimate_magnetization_x(vstate, num_sites)
    corr_zz = estimate_correlation_zz(vstate, num_sites)

    return {
        "mz": mz, "mz_err": mz_err,
        "abs_mz": abs_mz, "abs_mz_err": abs_mz_err,
        "mx": mx, "mx_err": mx_err,
        "corr_zz": corr_zz,
    }
