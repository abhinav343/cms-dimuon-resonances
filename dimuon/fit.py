"""Extended maximum-likelihood fits (unbinned and binned) built on iminuit.

A model is a list of components; each has a yield and a normalised shape on the fit window.
The extended negative log-likelihood is

    NLL = sum_k nu_k - sum_i ln( sum_k nu_k f_k(x_i) )          (unbinned)
    NLL = sum_b [ mu_b - n_b ln mu_b ],  mu_b = sum_k nu_k int_b f_k   (binned, Poisson)
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np
from iminuit import Minuit


@dataclass
class Component:
    name: str
    shape: Callable           # shape(x, p: dict, lo, hi) -> normalised density
    params: list[str]


@dataclass
class FitResult:
    values: dict
    errors: dict
    nll: float
    valid: bool
    covariance: np.ndarray | None
    minuit: Minuit = field(repr=False)


class ExtendedModel:
    def __init__(self, components: list[Component], lo: float, hi: float):
        self.components, self.lo, self.hi = components, lo, hi
        self.shape_params = sorted({p for c in components for p in c.params}, key=_order(components))
        self.yield_params = [f"n_{c.name}" for c in components]
        self.param_names = self.yield_params + self.shape_params

    # ---- densities -----------------------------------------------------------------
    def component_densities(self, x, p: dict) -> np.ndarray:
        return np.array([p[f"n_{c.name}"] * c.shape(x, p, self.lo, self.hi) for c in self.components])

    def density(self, x, p: dict) -> np.ndarray:
        """Expected events per unit mass (sum over components)."""
        return self.component_densities(x, p).sum(axis=0)

    # ---- likelihoods -----------------------------------------------------------------
    def nll_unbinned(self, data: np.ndarray):
        def nll(*args):
            p = dict(zip(self.param_names, args))
            lam = self.density(data, p)
            if np.any(~np.isfinite(lam)) or np.any(lam <= 0):
                return 1e30
            return float(sum(p[y] for y in self.yield_params) - np.sum(np.log(lam)))
        return nll

    def expected_counts(self, edges: np.ndarray, p: dict, sub: int = 4) -> np.ndarray:
        """Bin-integrated expectation (Simpson-like sub-sampling inside each bin)."""
        fine = np.linspace(edges[:-1], edges[1:], sub + 1, axis=1)          # (nbins, sub+1)
        dens = self.density(fine.ravel(), p).reshape(fine.shape)
        return np.trapezoid(dens, fine, axis=1)

    def nll_binned(self, edges: np.ndarray, counts: np.ndarray):
        def nll(*args):
            p = dict(zip(self.param_names, args))
            mu = self.expected_counts(edges, p)
            if np.any(~np.isfinite(mu)) or np.any(mu <= 0):
                return 1e30
            return float(np.sum(mu - counts * np.log(mu)))
        return nll

    # ---- fitting ---------------------------------------------------------------------
    def fit(self, start: dict, data=None, binned: tuple | None = None, limits: dict | None = None,
            fixed: dict | None = None, minos: bool = False) -> FitResult:
        fcn = self.nll_unbinned(data) if binned is None else self.nll_binned(*binned)
        m = Minuit(fcn, *[start[n] for n in self.param_names], name=self.param_names)
        m.errordef = Minuit.LIKELIHOOD
        for k, lim in (limits or {}).items():
            m.limits[k] = lim
        for k, v in (fixed or {}).items():
            m.values[k] = v
            m.fixed[k] = True
        m.strategy = 1
        m.migrad(ncall=20000)
        if m.valid:
            m.hesse()
            if minos:
                try:
                    m.minos()
                except RuntimeError:
                    pass
        return FitResult(
            values=dict(zip(self.param_names, map(float, m.values))),
            errors=dict(zip(self.param_names, map(float, m.errors))),
            nll=float(m.fval), valid=bool(m.valid),
            covariance=np.array(m.covariance) if m.covariance is not None else None, minuit=m,
        )


def _order(components):
    order = [p for c in components for p in c.params]
    return lambda p: order.index(p)


def pull(data_counts: np.ndarray, expected: np.ndarray) -> np.ndarray:
    """Poisson pulls (data - model) / sqrt(model)."""
    return (data_counts - expected) / np.sqrt(np.clip(expected, 1e-9, None))
