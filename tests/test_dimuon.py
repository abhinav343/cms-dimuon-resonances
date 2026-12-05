import numpy as np
import pandas as pd
import pytest

from dimuon import pdfs, stats
from dimuon.data import MUON_MASS, invariant_mass
from dimuon.fit import Component, ExtendedModel

LO, HI = 2.8, 3.4


@pytest.mark.parametrize("pdf, args", [
    (pdfs.gaussian, (3.1, 0.03)),
    (pdfs.crystal_ball, (3.1, 0.03, 1.5, 3.0)),
    (pdfs.voigtian, (3.1, 0.05, 0.03)),
    (pdfs.exponential, (-1.2,)),
    (pdfs.chebyshev, (np.array([0.2, -0.1, 0.05]),)),
    (pdfs.exp_poly, (np.array([-0.8, 0.1]),)),
])
def test_pdfs_are_normalised(pdf, args):
    x = np.linspace(LO, HI, 20001)
    assert np.trapezoid(pdf(x, *args, LO, HI), x) == pytest.approx(1.0, abs=2e-3)


def test_invariant_mass_of_back_to_back_muons():
    p = 1.5
    df = pd.DataFrame({"px1": [p], "py1": [0.0], "pz1": [0.0], "px2": [-p], "py2": [0.0], "pz2": [0.0]})
    expected = 2 * np.sqrt(p**2 + MUON_MASS**2)
    assert invariant_mass(df)[0] == pytest.approx(expected)


def _toy_model():
    sig = Component("sig", lambda x, p, lo, hi: pdfs.gaussian(x, p["mu"], p["sigma"], lo, hi), ["mu", "sigma"])
    bkg = Component("bkg", lambda x, p, lo, hi: pdfs.exponential(x, p["slope"], lo, hi), ["slope"])
    return ExtendedModel([sig, bkg], LO, HI)


def test_unbinned_fit_recovers_toy_truth():
    rng = np.random.default_rng(0)
    sig = rng.normal(3.097, 0.03, 4000)
    u = rng.random(20000)
    slope = -1.5
    bkg = np.log(np.exp(slope * LO) + u * (np.exp(slope * HI) - np.exp(slope * LO))) / slope
    data = np.concatenate([sig, bkg])
    data = data[(data > LO) & (data < HI)]
    model = _toy_model()
    res = model.fit({"n_sig": 3000, "n_bkg": 15000, "mu": 3.09, "sigma": 0.04, "slope": -1.0},
                    data=data, limits={"sigma": (0.005, 0.2)})
    assert res.valid
    assert res.values["mu"] == pytest.approx(3.097, abs=3 * res.errors["mu"])
    assert res.values["n_sig"] == pytest.approx(4000, abs=3 * res.errors["n_sig"])
    assert res.values["slope"] == pytest.approx(slope, abs=3 * res.errors["slope"])


def test_binned_and_unbinned_agree():
    rng = np.random.default_rng(1)
    data = np.concatenate([rng.normal(3.097, 0.03, 3000), rng.uniform(LO, HI, 6000)])
    model = _toy_model()
    start = {"n_sig": 2500, "n_bkg": 6000, "mu": 3.1, "sigma": 0.03, "slope": -0.1}
    ub = model.fit(start, data=data)
    edges = np.linspace(LO, HI, 241)
    bn = model.fit(start, binned=(edges, np.histogram(data, edges)[0]))
    assert bn.values["mu"] == pytest.approx(ub.values["mu"], abs=0.3 * ub.errors["mu"])
    assert bn.errors["n_sig"] == pytest.approx(ub.errors["n_sig"], rel=0.1)


def test_cls_counting_zero_events_limit_is_three():
    # With n = 0 observed, the CLs 95% limit is ln(20) ~ 2.996 independently of b.
    for b in (0.5, 3.0, 10.0):
        assert stats.upper_limit_counting(0, b) == pytest.approx(np.log(20), rel=1e-4)


def test_asymptotic_limit_equals_median_expected_for_mu_hat_zero():
    sigma = 1.7
    assert stats.asymptotic_upper_limit(0.0, sigma) == pytest.approx(stats.expected_limit_band(sigma)[0], rel=1e-6)
    band = stats.expected_limit_band(sigma)
    assert band[-2] < band[-1] < band[0] < band[1] < band[2]


def test_wilks_theorem_for_q0_in_large_sample_counting():
    # Under background only, P(q0 > Z^2) -> P(N(0,1) > Z) for large b.
    rng = np.random.default_rng(2)
    b = 2000.0
    q0 = np.array([stats.poisson_q0(n, b) for n in rng.poisson(b, 200_000)])
    for z in (1.0, 2.0, 3.0):
        assert np.mean(q0 > z**2) == pytest.approx(stats.z_to_p(z), rel=0.15)


def test_upcrossings_and_gross_vitells():
    z = np.array([0, 1.2, 0.3, 1.5, 2.0, 0.1, 1.1])
    assert stats.upcrossings(z, 1.0) == 3
    # p_global >= p_local always
    zmax = 3.5
    assert stats.gross_vitells_global_p(zmax, 4.0, 1.0) >= stats.z_to_p(zmax)


def test_bw_cb_lineshape_is_normalised_and_peaks_at_mass():
    lo, hi = 70.0, 112.0
    x = np.linspace(lo, hi, 40001)
    y = pdfs.relativistic_bw_cb(x, 91.19, 2.5, 1.2, 1.2, 3.0, lo, hi)
    assert np.trapezoid(y, x) == pytest.approx(1.0, abs=1e-3)
    assert x[np.argmax(y)] == pytest.approx(91.19, abs=0.15)


def test_binned_search_finds_injected_signal():
    from dimuon.search import BinnedSearch

    rng = np.random.default_rng(7)
    edges = np.linspace(12, 60, 481)
    S = BinnedSearch(edges, 3, lambda m: 0.01)
    bkg = 20000 * S.bkg_shape_counts(np.array([-1.5, 0.3, -0.05]))
    sig = 400 * S.sig_shape_counts(35.0)
    counts = rng.poisson(bkg + sig)
    masses = np.linspace(20, 50, 61)
    res = S.scan(counts, masses)
    i = int(np.argmax(res.z_local))
    assert masses[i] == pytest.approx(35.0, abs=0.6)
    assert res.z_local[i] > 5
    assert res.mu_hat[i] == pytest.approx(400, abs=3 * res.sigma_mu[i])
