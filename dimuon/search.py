"""Fast binned search for a narrow resonance on a smooth background.

The background is exp(sum_k c_k T_k(t)) (Chebyshev polynomials in the mapped mass t in [-1, 1]);
the signal is a Gaussian whose width follows the measured mass resolution. Everything that does
not depend on the fit parameters (the Chebyshev basis on a fine grid, bin boundaries) is
precomputed, so one likelihood evaluation is cheap and a full mass scan on a
pseudo-experiment (230 masses) takes about 5 seconds. This makes toy-based look-elsewhere studies practical.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
from iminuit import Minuit
from scipy.special import ndtr


@dataclass
class ScanResult:
    masses: np.ndarray
    z_local: np.ndarray
    mu_hat: np.ndarray
    sigma_mu: np.ndarray
    bkg_values: np.ndarray
    bkg_nll: float


class BinnedSearch:
    def __init__(self, edges: np.ndarray, order: int, rel_res: Callable[[float], float], sub: int = 4):
        self.edges = np.asarray(edges, float)
        self.lo, self.hi = self.edges[0], self.edges[-1]
        self.nb, self.order, self.sub, self.rel_res = len(edges) - 1, order, sub, rel_res
        if not np.allclose(np.diff(self.edges), self.edges[1] - self.edges[0]):
            raise ValueError("uniform bins required")
        self.grid = np.linspace(self.lo, self.hi, self.nb * sub + 1)
        t = 2 * (self.grid - self.lo) / (self.hi - self.lo) - 1
        self.basis = np.stack([np.polynomial.chebyshev.Chebyshev.basis(k)(t) for k in range(1, order + 1)], axis=1)
        self.h = self.grid[1] - self.grid[0]
        self.names = ["n_sig", "n_bkg"] + [f"c{k}" for k in range(1, order + 1)]

    # ---- expected counts ----------------------------------------------------------
    def bkg_shape_counts(self, c: np.ndarray) -> np.ndarray:
        """Fraction of the background in each bin (sums to one)."""
        f = np.exp(self.basis @ c)
        cum = np.concatenate([[0.0], np.cumsum(0.5 * (f[1:] + f[:-1]) * self.h)])
        per_bin = np.diff(cum[:: self.sub])
        return per_bin / cum[-1]

    def sig_shape_counts(self, mass: float) -> np.ndarray:
        s = self.rel_res(mass) * mass
        cdf = ndtr((self.edges - mass) / s)
        return np.diff(cdf) / (cdf[-1] - cdf[0])

    def expected(self, p: np.ndarray, sig_shape: np.ndarray) -> np.ndarray:
        return p[0] * sig_shape + p[1] * self.bkg_shape_counts(p[2:])

    def bkg_density(self, x: np.ndarray, n_bkg: float, c: np.ndarray) -> np.ndarray:
        """Background expectation per unit mass, for plotting."""
        t = 2 * (np.asarray(x) - self.lo) / (self.hi - self.lo) - 1
        basis = np.stack([np.polynomial.chebyshev.Chebyshev.basis(k)(t) for k in range(1, self.order + 1)], axis=1)
        f = np.exp(basis @ c)
        fg = np.exp(self.basis @ c)
        return n_bkg * f / np.trapezoid(fg, self.grid)

    # ---- likelihood and fits ---------------------------------------------------------
    def _nll(self, counts, sig_shape):
        def nll(*p):
            mu = self.expected(np.asarray(p), sig_shape)
            if np.any(mu <= 0) or not np.all(np.isfinite(mu)):
                return 1e30
            return float(np.sum(mu - counts * np.log(mu)))
        return nll

    def _fit(self, counts, sig_shape, start, fix_sig: bool):
        m = Minuit(self._nll(counts, sig_shape), *start, name=self.names)
        m.errordef = Minuit.LIKELIHOOD
        m.strategy = 0
        if fix_sig:
            m.values["n_sig"] = 0.0
            m.fixed["n_sig"] = True
        m.migrad()
        if not fix_sig:
            m.hesse()
        return m

    def fit_background(self, counts, start_c=None):
        start = [0.0, float(counts.sum())] + list(start_c if start_c is not None else np.zeros(self.order))
        zero = np.zeros(self.nb)
        m = self._fit(counts, zero, start, fix_sig=True)
        if not m.valid:  # retry from a flat start
            m = self._fit(counts, zero, [0.0, float(counts.sum())] + [0.0] * self.order, fix_sig=True)
        return m

    def scan(self, counts: np.ndarray, masses: np.ndarray, start_c=None) -> ScanResult:
        b = self.fit_background(counts, start_c)
        bvals = np.array(b.values)
        z, mu, sig = np.empty(len(masses)), np.empty(len(masses)), np.empty(len(masses))
        for i, mx in enumerate(masses):
            shape = self.sig_shape_counts(mx)
            m = self._fit(counts, shape, [1.0] + list(bvals[1:]), fix_sig=False)
            q0 = 2 * (b.fval - m.fval) if m.values["n_sig"] > 0 else 0.0
            z[i] = np.sqrt(max(q0, 0.0))
            mu[i], sig[i] = m.values["n_sig"], m.errors["n_sig"]
        return ScanResult(np.asarray(masses), z, mu, sig, bvals, float(b.fval))
