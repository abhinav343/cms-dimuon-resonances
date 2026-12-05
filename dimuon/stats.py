"""Frequentist statistics used in LHC searches.

* Profile-likelihood test statistics q0 (discovery) and q~mu (upper limits);
  Cowan, Cranmer, Gross & Vitells, Eur. Phys. J. C 71 (2011) 1554.
* CLs (Read 2002; Junk 1999), asymptotic and with toys.
* Look-elsewhere effect: global p-value from toys, and the upcrossing estimate of
  Gross & Vitells, Eur. Phys. J. C 70 (2010) 525.
"""
from __future__ import annotations

import numpy as np
from scipy import stats
from scipy.optimize import brentq


def p_to_z(p):
    """One-sided Gaussian significance for a p-value."""
    return stats.norm.isf(p)


def z_to_p(z):
    return stats.norm.sf(z)


def significance_from_q0(q0: float) -> float:
    """Asymptotically (Wilks), Z = sqrt(q0) with q0 = -2 ln[L(0)/L(mu_hat)] for mu_hat >= 0."""
    return float(np.sqrt(max(q0, 0.0)))


# ------------------------------------------------------------------- counting experiment
def poisson_q0(n: int, b: float) -> float:
    """Discovery test statistic for a single-bin counting experiment with known background."""
    if n <= b:
        return 0.0
    return float(2 * (n * np.log(n / b) - (n - b)))


def cls_counting(s: float, n: int, b: float) -> float:
    """Exact CLs for a counting experiment with known background (test statistic: n)."""
    cl_sb = stats.poisson.cdf(n, s + b)
    cl_b = stats.poisson.cdf(n, b)
    return float(cl_sb / cl_b)


def upper_limit_counting(n: int, b: float, cl: float = 0.95) -> float:
    return float(brentq(lambda s: cls_counting(s, n, b) - (1 - cl), 1e-6, 10 * (n + 10) + 10 * np.sqrt(b)))


# ------------------------------------------------------------------- asymptotic CLs
def asymptotic_cls(mu: float, mu_hat: float, sigma: float) -> float:
    """CLs for signal strength mu, given the ML estimate mu_hat and its Gaussian width sigma.

    Uses the q~_mu statistic in the asymptotic (Wald) approximation with Asimov sigma.
    """
    if mu_hat > mu:
        return 1.0
    q = ((mu - mu_hat) / sigma) ** 2 if mu_hat >= 0 else (mu**2 - 2 * mu * mu_hat) / sigma**2
    qa = (mu / sigma) ** 2
    sq, sqa = np.sqrt(q), np.sqrt(qa)
    if q <= qa:
        cl_sb = stats.norm.sf(sq)
        cl_b = stats.norm.cdf(sqa - sq)
    else:
        cl_sb = stats.norm.sf((q + qa) / (2 * sqa))
        cl_b = stats.norm.sf((q - qa) / (2 * sqa))
    return float(cl_sb / max(cl_b, 1e-300))


def asymptotic_upper_limit(mu_hat: float, sigma: float, cl: float = 0.95) -> float:
    hi = max(mu_hat, 0) + 10 * sigma
    return float(brentq(lambda m: asymptotic_cls(m, mu_hat, sigma) - (1 - cl), 1e-9 * sigma, hi))


def expected_limit_band(sigma: float, cl: float = 0.95) -> dict:
    """Median and +-1/2 sigma expected CLs limits under background only (Cowan et al. eq. 89)."""
    alpha = 1 - cl
    out = {}
    for n in (-2, -1, 0, 1, 2):
        out[n] = float(sigma * (stats.norm.ppf(1 - alpha * stats.norm.cdf(n)) + n))
    return out


# ------------------------------------------------------------------- look-elsewhere effect
def upcrossings(z_local: np.ndarray, level: float) -> int:
    """Number of times a significance scan crosses ``level`` from below."""
    above = z_local > level
    return int(np.sum(~above[:-1] & above[1:]))


def gross_vitells_global_p(z_max: float, mean_upcrossings: float, z_ref: float) -> float:
    """p_global ~ p_local + <N(u0)> exp(-(u - u0)/2), with u = Z^2 (one signal parameter, chi2_1)."""
    u, u0 = z_max**2, z_ref**2
    p_local = 0.5 * stats.chi2.sf(u, 1)
    return float(min(1.0, p_local + mean_upcrossings * np.exp(-(u - u0) / 2)))
