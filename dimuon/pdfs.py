"""Probability densities normalised on a finite fit window [lo, hi].

Every function has the signature pdf(x, *params, lo, hi) and integrates to one on [lo, hi],
so components can be mixed with yields in an extended likelihood.
"""
from __future__ import annotations

import numpy as np
from scipy.special import erf, voigt_profile
from scipy.stats import crystalball

_FINE = 4001


def gaussian(x, mu, sigma, lo, hi):
    norm = 0.5 * (erf((hi - mu) / (np.sqrt(2) * sigma)) - erf((lo - mu) / (np.sqrt(2) * sigma)))
    return np.exp(-0.5 * ((x - mu) / sigma) ** 2) / (np.sqrt(2 * np.pi) * sigma * norm)


def crystal_ball(x, mu, sigma, alpha, n, lo, hi):
    """Gaussian core with a power-law low-mass tail (final-state radiation / energy loss)."""
    dist = crystalball(beta=alpha, m=n, loc=mu, scale=sigma)
    return dist.pdf(x) / (dist.cdf(hi) - dist.cdf(lo))


def voigtian(x, mass, width, sigma, lo, hi):
    """Relativistic-width-free Breit-Wigner (FWHM = width) convolved with a Gaussian resolution."""
    grid = np.linspace(lo, hi, _FINE)
    norm = np.trapezoid(voigt_profile(grid - mass, sigma, width / 2), grid)
    return voigt_profile(np.asarray(x) - mass, sigma, width / 2) / norm


def relativistic_bw_cb(x, mass, width, sigma, alpha, n, lo, hi, n_grid: int = 8192, pad: float = 30.0):
    """Relativistic Breit-Wigner convolved with a Crystal Ball resolution function.

    The Crystal Ball's low-side power-law tail absorbs final-state radiation, so the Breit-Wigner
    width is not inflated by the radiative tail (the main bias of a plain Voigtian fit to the Z).
    The convolution is done with FFTs on a uniform grid that does not depend on the fit parameters,
    which keeps the likelihood a smooth function of them (important for the minimiser).
    """
    g = np.linspace(lo - pad, hi + pad, n_grid)
    h = g[1] - g[0]
    s = g**2
    bw = s / ((s - mass**2) ** 2 + (s * width / mass) ** 2)
    bw = np.where(g > 0, bw, 0.0)
    k = np.arange(-(n_grid // 2), n_grid // 2) * h
    kern = crystalball(beta=alpha, m=n, loc=0.0, scale=sigma).pdf(k)
    conv = np.fft.irfft(np.fft.rfft(bw) * np.fft.rfft(np.fft.ifftshift(kern)), n=n_grid)
    conv = np.clip(conv, 0, None)
    inside = (g >= lo) & (g <= hi)
    norm = np.trapezoid(conv[inside], g[inside])
    return np.interp(x, g, conv) / norm


def exponential(x, slope, lo, hi):
    """exp(slope * x), normalised. ``slope`` < 0 for a falling spectrum."""
    if abs(slope) < 1e-9:
        return np.full_like(np.asarray(x, float), 1.0 / (hi - lo))
    norm = (np.exp(slope * hi) - np.exp(slope * lo)) / slope
    return np.exp(slope * np.asarray(x)) / norm


def chebyshev(x, coeffs, lo, hi):
    """1 + sum_k c_k T_k(t), t in [-1, 1]; normalised analytically and clipped at zero."""
    t = 2 * (np.asarray(x) - lo) / (hi - lo) - 1
    poly = np.polynomial.chebyshev.chebval(t, np.concatenate([[1.0], coeffs]))
    integral = 2.0 + sum(c * (2.0 / (1 - (k + 1) ** 2)) for k, c in enumerate(coeffs) if (k + 1) % 2 == 0)
    return np.clip(poly, 1e-12, None) / (integral * (hi - lo) / 2)


def exp_poly(x, coeffs, lo, hi):
    """exp(sum_k c_k T_k(t)): a smooth, strictly positive falling-spectrum shape (normalised numerically)."""
    grid = np.linspace(lo, hi, _FINE)

    def f(v):
        t = 2 * (np.asarray(v) - lo) / (hi - lo) - 1
        return np.exp(np.polynomial.chebyshev.chebval(t, np.concatenate([[0.0], coeffs])))
    return f(x) / np.trapezoid(f(grid), grid)
