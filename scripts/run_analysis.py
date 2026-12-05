"""Dimuon resonances in CMS 2011 open data.

1. Invariant-mass spectrum and muon kinematics
2. Unbinned extended maximum-likelihood fits: J/psi, psi(2S), Upsilon(1S,2S,3S), Z
3. Mass scale and mass resolution versus mass and pseudorapidity
4. A search for a narrow resonance in the 12-60 GeV Drell-Yan continuum: local significance scan,
   look-elsewhere effect with pseudo-experiments, and CLs upper limits

Usage:  python scripts/run_analysis.py [--toys 200]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import chi2 as chi2_dist

os.environ.setdefault("OMP_NUM_THREADS", "1")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dimuon import pdfs, stats  # noqa: E402
from dimuon.data import PDG, PDG_Z_WIDTH, load, mass_window  # noqa: E402
from dimuon.fit import Component, ExtendedModel, pull  # noqa: E402
from dimuon.search import BinnedSearch  # noqa: E402

FIG, RES = ROOT / "figures", ROOT / "results"
FIG.mkdir(exist_ok=True)
RES.mkdir(exist_ok=True)
plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 160, "font.size": 10, "axes.spines.top": False,
                     "axes.spines.right": False, "legend.frameon": False})
C = {"data": "k", "total": "#2b6cb0", "sig": "#c05621", "bkg": "#718096", "band1": "#48bb78", "band2": "#ecc94b"}
SUMMARY: dict = {}


# =========================================================================== helpers
def plot_fit(data, model, res, title, fname, nbins=120, logy=False, comp_labels=None):
    lo, hi = model.lo, model.hi
    edges = np.linspace(lo, hi, nbins + 1)
    counts, _ = np.histogram(data, edges)
    centers = 0.5 * (edges[1:] + edges[:-1])
    width = edges[1] - edges[0]
    x = np.linspace(lo, hi, 1500)
    comps = model.component_densities(x, res.values) * width
    expected = model.expected_counts(edges, res.values)

    fig, (a1, a2) = plt.subplots(2, 1, figsize=(7.2, 5.6), sharex=True, gridspec_kw={"height_ratios": [3, 1]})
    a1.errorbar(centers, counts, np.sqrt(np.maximum(counts, 1)), fmt="o", ms=2.6, color=C["data"], lw=0.8,
                label="CMS 2011 data")
    a1.plot(x, comps.sum(0), color=C["total"], lw=1.8, label="fit")
    labelled = False
    for k, comp in enumerate(model.components):
        if comp.name.startswith("bkg"):
            a1.plot(x, comps[k], color=C["bkg"], ls="--", lw=1.2, label="background")
        else:
            a1.fill_between(x, comps[k], alpha=0.25, color=C["sig"],
                            label=None if labelled else (comp_labels or {}).get(comp.name, comp.name))
            labelled = True
    if logy:
        a1.set_yscale("log")
        a1.set_ylim(bottom=0.5)
    a1.set_ylabel(f"events / {width * 1000:.0f} MeV" if width < 1 else f"events / {width:.2f} GeV")
    a1.set_title(title)
    a1.legend(loc="upper right")
    pl = pull(counts, expected)
    a2.bar(centers, pl, width=width, color=C["total"], alpha=0.6)
    a2.axhline(0, color="k", lw=0.8)
    a2.set_ylim(-4.5, 4.5)
    a2.set_ylabel("pull")
    a2.set_xlabel(r"$m_{\mu\mu}$ [GeV]")
    chi2 = float(np.sum(pl**2))
    ndf = nbins - sum(1 for n in model.param_names if not res.minuit.fixed[n])
    a2.text(0.01, 0.82, rf"$\chi^2$/ndf = {chi2:.0f}/{ndf}", transform=a2.transAxes, fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG / fname)
    plt.close(fig)
    return chi2, ndf


def _limits(model):
    lim = {n: (0, None) for n in model.yield_params}
    for n in model.shape_params:
        if n.startswith("sigma"):
            lim[n] = (1e-4, None)
        if n == "alpha":
            lim[n] = (0.3, 5)
        if n == "n_cb":
            lim[n] = (1.01, 50)
    return lim


def significance(model, res, data, sig_yields, fixed=None):
    """Profile-likelihood discovery significance: refit with the given signal yields fixed to zero."""
    start = dict(res.values)
    fix = dict(fixed or {})
    for n in sig_yields:
        start[n] = 0.0
        fix[n] = 0.0
    r0 = model.fit(start, data=data, fixed=fix, limits=_limits(model))
    q0 = 2 * (r0.nll - res.nll)
    return float(np.sqrt(max(q0, 0)))


def cb(name, mu, sig):
    return Component(name, lambda x, p, lo, hi: pdfs.crystal_ball(x, p[mu], p[sig], p["alpha"], p["n_cb"], lo, hi),
                     [mu, sig, "alpha", "n_cb"])


# =========================================================================== 1. spectrum
def spectrum(df):
    m = df.M_reco.to_numpy()
    edges = np.geomspace(0.25, 300, 1201)
    counts, _ = np.histogram(m, edges)
    dens = counts / np.diff(edges)
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.step(edges[:-1], dens, where="post", color="#1a365d", lw=0.9)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlim(0.25, 300)
    ax.set_ylim(top=dens.max() * 4)
    ax.set_xlabel(r"dimuon invariant mass $m_{\mu\mu}$ [GeV]")
    ax.set_ylabel("events / GeV")
    ax.set_title("CMS open data, 2011 (√s = 7 TeV): 100,000 dimuon events")
    labels = {"eta": r"$\eta$", "rho/omega": r"$\rho,\omega$", "phi": r"$\phi$", "J/psi": r"J/$\psi$",
              "psi(2S)": r"$\psi$(2S)", "Upsilon(1S)": r"$\Upsilon$(1S,2S,3S)", "Z": "Z"}
    for k, lab in labels.items():
        mk = PDG[k]
        i = np.searchsorted(edges, mk) - 1
        y = dens[max(i - 2, 0): i + 3].max()
        ax.annotate(lab, (mk, y), xytext=(0, 12), textcoords="offset points", ha="center", fontsize=11, color="#9b2c2c")
    fig.tight_layout()
    fig.savefig(FIG / "dimuon_spectrum.png")
    plt.close(fig)


def kinematics(df):
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
    pt = np.concatenate([df.pt1, df.pt2]); eta = np.concatenate([df.eta1, df.eta2])
    axes[0].hist(pt, bins=np.geomspace(0.5, 300, 80), histtype="step", color="#2b6cb0", lw=1.4)
    axes[0].set_xscale("log"); axes[0].set_yscale("log"); axes[0].set_xlabel(r"muon $p_T$ [GeV]")
    axes[1].hist(eta, bins=96, range=(-2.4, 2.4), histtype="step", color="#2b6cb0", lw=1.4)
    axes[1].set_xlabel(r"muon pseudorapidity $\eta$")
    for b in (-1.2, -0.9, 0.9, 1.2):
        axes[1].axvline(b, color="0.6", ls=":", lw=1)
    axes[2].hist2d(df.y_pair, np.log10(df.pt_pair + 1e-3), bins=60, cmap="Blues", cmin=1)
    axes[2].set_xlabel("dimuon rapidity $y$"); axes[2].set_ylabel(r"log$_{10}$ dimuon $p_T$ [GeV]")
    for a in axes[:2]:
        a.set_ylabel("muons")
    fig.tight_layout()
    fig.savefig(FIG / "muon_kinematics.png")
    plt.close(fig)


# =========================================================================== 2. fits
def fit_jpsi(df, eta_sel=None, tag="", make_plot=True):
    d = df if eta_sel is None else df[eta_sel]
    data = mass_window(d, 2.85, 3.35)
    bkg = Component("bkg", lambda x, p, lo, hi: pdfs.exponential(x, p["slope"], lo, hi), ["slope"])
    model = ExtendedModel([cb("jpsi", "m_jpsi", "sigma_jpsi"), bkg], 2.85, 3.35)
    start = {"n_jpsi": 0.8 * len(data), "n_bkg": 0.2 * len(data), "m_jpsi": 3.095, "sigma_jpsi": 0.03,
             "alpha": 1.5, "n_cb": 3.0, "slope": -0.5}
    res = model.fit(start, data=data, limits=_limits(model))
    if make_plot:
        plot_fit(data, model, res, r"J/$\psi \to \mu^+\mu^-$: Crystal Ball + exponential", f"fit_jpsi{tag}.png",
                 comp_labels={"jpsi": r"J/$\psi$"})
    return res


def fit_psi2s(df, tail):
    data = mass_window(df, 3.45, 3.95)
    bkg = Component("bkg", lambda x, p, lo, hi: pdfs.chebyshev(x, np.array([p["c1"]]), lo, hi), ["c1"])
    model = ExtendedModel([cb("psi2s", "m_psi2s", "sigma_psi2s"), bkg], 3.45, 3.95)
    start = {"n_psi2s": 300, "n_bkg": len(data) - 300, "m_psi2s": 3.685, "sigma_psi2s": 0.035,
             "alpha": tail["alpha"], "n_cb": tail["n_cb"], "c1": -0.1}
    fixed = {"alpha": tail["alpha"], "n_cb": tail["n_cb"]}
    res = model.fit(start, data=data, limits=_limits(model), fixed=fixed)
    z = significance(model, res, data, ["n_psi2s"], fixed)
    plot_fit(data, model, res, rf"$\psi$(2S): local significance {z:.1f}$\sigma$", "fit_psi2s.png", nbins=50,
             comp_labels={"psi2s": r"$\psi$(2S)"})
    return res, z


def fit_upsilon(df, tail):
    lo, hi = 8.6, 11.4
    data = mass_window(df, lo, hi)

    def shape(k, mref):
        # common Crystal Ball tail; resolution scales with mass (sigma_nS = sigma_1S * m_nS / m_1S)
        return Component(k, lambda x, p, lo_, hi_: pdfs.crystal_ball(
            x, p[mref], p["sigma_1s"] * p[mref] / p["m_1s"], p["alpha"], p["n_cb"], lo_, hi_),
            [mref, "sigma_1s", "m_1s", "alpha", "n_cb"])

    bkg = Component("bkg", lambda x, p, lo_, hi_: pdfs.chebyshev(x, np.array([p["c1"], p["c2"]]), lo_, hi_), ["c1", "c2"])
    model = ExtendedModel([shape("1s", "m_1s"), shape("2s", "m_2s"), shape("3s", "m_3s"), bkg], lo, hi)
    start = {"n_1s": 2500, "n_2s": 800, "n_3s": 500, "n_bkg": len(data) - 3800, "m_1s": 9.45, "m_2s": 10.01,
             "m_3s": 10.34, "sigma_1s": 0.08, "alpha": tail["alpha"], "n_cb": tail["n_cb"], "c1": -0.2, "c2": 0.0}
    fixed = {"alpha": tail["alpha"], "n_cb": tail["n_cb"]}
    res = model.fit(start, data=data, limits=_limits(model), fixed=fixed)
    sig = {k: significance(model, res, data, [f"n_{k}"], fixed) for k in ("2s", "3s")}
    plot_fit(data, model, res, r"$\Upsilon$(1S, 2S, 3S): three Crystal Balls + Chebyshev background", "fit_upsilon.png",
             nbins=112, comp_labels={"1s": r"$\Upsilon$(nS)"})
    return res, sig


def fit_z(df):
    """Relativistic Breit-Wigner (x) Crystal Ball + exponential. The CB power-law exponent is fixed (n = 3)
    because it is degenerate with alpha at this sample size; the width, resolution and alpha float."""
    lo, hi = 70.0, 112.0
    data = mass_window(df, lo, hi)
    sig = Component("z", lambda x, p, lo_, hi_: pdfs.relativistic_bw_cb(x, p["m_z"], p["width"], p["sigma_z"], p["alpha"],
                                                                        p["n_cb"], lo_, hi_),
                    ["m_z", "width", "sigma_z", "alpha", "n_cb"])
    bkg = Component("bkg", lambda x, p, lo_, hi_: pdfs.exponential(x, p["slope"], lo_, hi_), ["slope"])
    model = ExtendedModel([sig, bkg], lo, hi)
    start = {"n_z": 0.9 * len(data), "n_bkg": 0.1 * len(data), "m_z": 91.0, "width": 2.5, "sigma_z": 1.2,
             "alpha": 1.2, "n_cb": 3.0, "slope": -0.05}
    lim = {"n_z": (0, None), "n_bkg": (0, None), "sigma_z": (0.3, 5), "alpha": (0.3, 5), "slope": (-0.5, 0.2),
           "width": (0.5, 6)}
    res = model.fit(start, data=data, limits=lim, fixed={"n_cb": 3.0}, minos=True)
    plot_fit(data, model, res, r"Z $\to \mu^+\mu^-$: relativistic Breit–Wigner ⊗ Crystal Ball + exponential",
             "fit_z.png", nbins=84, logy=True, comp_labels={"z": "Z"})

    widths = np.linspace(1.5, 3.2, 12)
    prof = []
    for g in widths:
        r = model.fit({**res.values, "width": g}, data=data, limits=lim, fixed={"n_cb": 3.0, "width": g})
        prof.append(2 * (r.nll - res.nll))
    fig, ax = plt.subplots(figsize=(5.6, 3.8))
    ax.plot(widths, prof, "o-", color=C["total"], label="profile likelihood")
    ax.axhline(1, color="0.5", ls=":"); ax.axhline(4, color="0.5", ls=":")
    ax.text(3.12, 1.15, "1σ", color="0.4"); ax.text(3.12, 4.15, "2σ", color="0.4")
    ax.axvline(PDG_Z_WIDTH, color="#9b2c2c", lw=1.5, label=f"PDG: {PDG_Z_WIDTH} GeV")
    ax.set_xlabel(r"$\Gamma_Z$ [GeV]"); ax.set_ylabel(r"$-2\Delta\ln L$")
    ax.set_title("Profile likelihood of the Z width")
    ax.set_ylim(0, 9)
    ax.legend()
    fig.tight_layout(); fig.savefig(FIG / "z_width_profile.png"); plt.close(fig)
    return res


# =========================================================================== 4. search
def resolution_model(points):
    """Weighted linear fit of the relative resolution sigma/m versus m through the measured resonances."""
    m = np.array([p[0] for p in points]); r = np.array([p[1] / p[0] for p in points]); e = np.array([p[2] / p[0] for p in points])
    A = np.vstack([np.ones_like(m), m]).T
    w = 1 / e**2
    return np.linalg.solve(A.T @ (A * w[:, None]), A.T @ (w * r))


def _toy_scan(args):
    """One background-only pseudo-experiment (runs in a worker process)."""
    edges, order, coef, masses, mu_b, start_c, seed = args
    S = BinnedSearch(edges, order, lambda m: coef[0] + coef[1] * m)
    sc = S.scan(np.random.default_rng(seed).poisson(mu_b), masses, start_c=start_c)
    return float(sc.z_local.max()), stats.upcrossings(sc.z_local, 1.0), float(sc.z_local[np.searchsorted(masses, 30.0)] ** 2)


def search(df, coef, n_toys, n_z, workers):
    def rel_res(mm):
        return coef[0] + coef[1] * mm

    lo, hi = 12.0, 60.0
    m = mass_window(df, lo, hi)
    edges = np.linspace(lo, hi, 481)               # 100 MeV bins, well below the 150-900 MeV resolution
    counts, _ = np.histogram(m, edges)

    choice = {}
    for order in range(2, 11):
        S = BinnedSearch(edges, order, rel_res)
        b = S.fit_background(counts)
        mu = b.values["n_bkg"] * S.bkg_shape_counts(np.array(b.values[2:]))
        choice[order] = {"nll": float(b.fval), "aic": float(2 * b.fval + 2 * (order + 1)),
                         "chi2": float(np.sum((counts - mu) ** 2 / mu)), "ndf": int(len(counts) - order - 1)}
    best = min(choice, key=lambda o: choice[o]["aic"])
    S = BinnedSearch(edges, best, rel_res)
    print(f"  background: exp(Chebyshev) of order {best}, chosen by AIC", flush=True)

    masses = [14.0]
    while masses[-1] < 56.0:                      # hypotheses spaced by 0.6 x the local resolution
        masses.append(masses[-1] + 0.6 * rel_res(masses[-1]) * masses[-1])
    masses = np.array(masses)
    obs = S.scan(counts, masses)
    i_max = int(np.argmax(obs.z_local))
    print(f"  {len(masses)} mass hypotheses; max local Z = {obs.z_local[i_max]:.2f} at {masses[i_max]:.2f} GeV", flush=True)

    obs_lim = np.array([stats.asymptotic_upper_limit(mh, s) for mh, s in zip(obs.mu_hat, obs.sigma_mu)])
    bands = np.array([[stats.expected_limit_band(s)[k] for k in (-2, -1, 0, 1, 2)] for s in obs.sigma_mu])

    mu_b = obs.bkg_values[1] * S.bkg_shape_counts(obs.bkg_values[2:])
    t0 = time.time()
    jobs = [(edges, best, tuple(coef), masses, mu_b, obs.bkg_values[2:], 12345 + t) for t in range(n_toys)]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        toys = list(ex.map(_toy_scan, jobs, chunksize=4))
    print(f"    {n_toys} toys in {time.time() - t0:.0f}s", flush=True)
    zmax = np.array([t[0] for t in toys]); ups = [t[1] for t in toys]; q0_fixed = np.array([t[2] for t in toys])
    z_obs = obs.z_local[i_max]
    p_glob = float((np.sum(zmax >= z_obs) + 1) / (n_toys + 1))
    p_gv = stats.gross_vitells_global_p(z_obs, float(np.mean(ups)), 1.0)

    SUMMARY["search"] = {
        "mass_range_GeV": [lo, hi], "scan_range_GeV": [float(masses[0]), float(masses[-1])],
        "n_events": int(counts.sum()), "background_order": best, "background_model_selection": choice,
        "n_mass_hypotheses": int(len(masses)), "max_local_z": float(z_obs), "mass_at_max_GeV": float(masses[i_max]),
        "local_p": float(stats.z_to_p(z_obs)), "n_toys": n_toys,
        "global_p_toys": p_glob, "global_z_toys": float(max(0.0, stats.p_to_z(p_glob))),
        "mean_upcrossings_at_Z1": float(np.mean(ups)), "global_p_gross_vitells": p_gv,
        "global_z_gross_vitells": float(max(0.0, stats.p_to_z(min(p_gv, 0.5)))),
        "trials_factor_gross_vitells": float(p_gv / stats.z_to_p(z_obs)),
        "wilks_P(q0>1)_toys": float(np.mean(q0_fixed > 1)), "wilks_P(q0>1)_asymptotic": float(stats.z_to_p(1)),
        "wilks_P(q0>4)_toys": float(np.mean(q0_fixed > 4)), "wilks_P(q0>4)_asymptotic": float(stats.z_to_p(2)),
        "median_expected_limit_events_at_30GeV": float(np.interp(30, masses, bands[:, 2])),
        "observed_limit_events_at_30GeV": float(np.interp(30, masses, obs_lim)),
        "median_expected_limit_rel_to_Z_at_30GeV": float(np.interp(30, masses, bands[:, 2]) / n_z),
    }
    np.savez_compressed(RES / "search_scan.npz", masses=masses, z_local=obs.z_local, mu_hat=obs.mu_hat,
                        sigma=obs.sigma_mu, obs_limit=obs_lim, exp_bands=bands, z_max_toys=zmax)

    # ---- figures
    reb = 4
    cr = counts.reshape(-1, reb).sum(1); er = edges[::reb]; cc = 0.5 * (er[1:] + er[:-1])
    xx = np.linspace(lo, hi, 1000)
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(7.2, 5.6), sharex=True, gridspec_kw={"height_ratios": [3, 1]})
    a1.errorbar(cc, cr, np.sqrt(cr), fmt="o", ms=2.6, color="k", lw=0.8, label="CMS 2011 data")
    a1.plot(xx, S.bkg_density(xx, obs.bkg_values[1], obs.bkg_values[2:]) * (er[1] - er[0]), color=C["total"],
            label=f"background fit: exp(Chebyshev, order {best})")
    a1.set_yscale("log"); a1.set_ylabel("events / 0.4 GeV"); a1.legend()
    a1.set_title("Search region: Drell–Yan continuum, 12–60 GeV")
    mu_r = mu_b.reshape(-1, reb).sum(1)
    a2.bar(cc, (cr - mu_r) / np.sqrt(mu_r), width=er[1] - er[0], color=C["total"], alpha=0.6)
    a2.axhline(0, color="k", lw=0.8); a2.set_ylim(-4, 4); a2.set_ylabel("pull"); a2.set_xlabel(r"$m_{\mu\mu}$ [GeV]")
    fig.tight_layout(); fig.savefig(FIG / "search_background_fit.png"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(masses, stats.z_to_p(obs.z_local), color=C["total"], lw=1.5)
    ax.set_yscale("log"); ax.set_ylim(1e-5, 1.2)
    for zl in (1, 2, 3, 4):
        ax.axhline(stats.z_to_p(zl), color="#9b2c2c", ls=":", lw=0.9)
        ax.text(56.5, stats.z_to_p(zl) * 1.15, f"{zl}σ", color="#9b2c2c", fontsize=9)
    ax.set_xlabel(r"hypothesised mass $m_X$ [GeV]"); ax.set_ylabel("local p-value")
    ax.set_title(f"Largest excess: local {z_obs:.2f}σ at {masses[i_max]:.1f} GeV → global p = {p_glob:.2f} "
                 f"after the look-elsewhere effect")
    fig.tight_layout(); fig.savefig(FIG / "search_local_pvalue.png"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4.4))
    ax.fill_between(masses, bands[:, 0], bands[:, 4], color=C["band2"], label="expected ±2σ")
    ax.fill_between(masses, bands[:, 1], bands[:, 3], color=C["band1"], label="expected ±1σ")
    ax.plot(masses, bands[:, 2], "k--", lw=1.2, label="median expected")
    ax.plot(masses, obs_lim, "k-", lw=1.6, label="observed")
    ax.set_xlabel(r"hypothesised mass $m_X$ [GeV]"); ax.set_ylabel(r"95% CL$_s$ upper limit on signal events")
    ax2 = ax.secondary_yaxis("right", functions=(lambda y: y / n_z * 100, lambda y: y * n_z / 100))
    ax2.set_ylabel("relative to observed Z yield [%]")
    ax.set_title("Upper limits on a narrow dimuon resonance (asymptotic CLs)")
    ax.legend(loc="upper right", ncol=2)
    fig.tight_layout(); fig.savefig(FIG / "search_cls_limits.png"); plt.close(fig)

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 3.8))
    a1.hist(zmax, bins=30, color=C["total"], alpha=0.6, density=True, label=f"{n_toys} background-only toys")
    a1.axvline(z_obs, color="#9b2c2c", lw=2, label=f"observed max = {z_obs:.2f}σ")
    a1.set_xlabel("maximum local significance over the scan"); a1.set_ylabel("density"); a1.legend()
    a1.set_title("Look-elsewhere effect")
    qs = np.sort(q0_fixed); surv = 1 - np.arange(len(qs)) / len(qs)
    a2.step(qs, surv, color=C["total"], where="post", label=r"toys at $m_X$ = 30 GeV")
    qq = np.linspace(0.01, max(qs.max(), 9), 200)
    a2.plot(qq, 0.5 * chi2_dist.sf(qq, 1), "k--", label=r"Wilks: ½$\chi^2_1$")
    a2.set_yscale("log"); a2.set_xlabel(r"$q_0$"); a2.set_ylabel(r"P($q_0$ > x)"); a2.legend()
    a2.set_title("Asymptotic distribution check")
    fig.tight_layout(); fig.savefig(FIG / "search_lee_and_wilks.png"); plt.close(fig)


# =========================================================================== main
def main(n_toys: int, workers: int):
    t0 = time.time()
    df = load()
    SUMMARY["n_events"] = len(df)
    SUMMARY["mass_reconstruction_max_abs_diff_GeV"] = float(np.abs(df.M_reco - df.M).max())
    SUMMARY["mass_reconstruction_median_abs_diff_GeV"] = float(np.median(np.abs(df.M_reco - df.M)))
    spectrum(df)
    kinematics(df)

    jpsi = fit_jpsi(df)
    tail = {"alpha": jpsi.values["alpha"], "n_cb": jpsi.values["n_cb"]}
    barrel = df.max_abs_eta < 0.9
    endcap = (df.eta1.abs() > 1.2) & (df.eta2.abs() > 1.2)
    jb = fit_jpsi(df, barrel, "_barrel", make_plot=False)
    je = fit_jpsi(df, endcap, "_endcap", make_plot=False)
    psi2s, z_psi2s = fit_psi2s(df, tail)
    ups, z_ups = fit_upsilon(df, tail)
    zres = fit_z(df)
    print(f"  fits done ({time.time() - t0:.0f}s)", flush=True)

    def vr(r, k):
        return {"value": r.values[k], "error": r.errors[k]}

    SUMMARY["jpsi"] = {k: vr(jpsi, k) for k in ("m_jpsi", "sigma_jpsi", "n_jpsi", "alpha", "n_cb")}
    SUMMARY["jpsi"]["fit_valid"] = jpsi.valid
    SUMMARY["jpsi"]["sigma_both_barrel"] = vr(jb, "sigma_jpsi")
    SUMMARY["jpsi"]["sigma_both_endcap"] = vr(je, "sigma_jpsi")
    SUMMARY["psi2s"] = {**{k: vr(psi2s, k) for k in ("m_psi2s", "sigma_psi2s", "n_psi2s")}, "local_significance": z_psi2s}
    SUMMARY["upsilon"] = {**{k: vr(ups, k) for k in ("m_1s", "m_2s", "m_3s", "sigma_1s", "n_1s", "n_2s", "n_3s")},
                          "significance_2s": z_ups["2s"], "significance_3s": z_ups["3s"], "fit_valid": ups.valid}
    zm = zres.minuit
    SUMMARY["z"] = {**{k: vr(zres, k) for k in ("m_z", "width", "sigma_z", "alpha", "n_z")}, "fit_valid": zres.valid,
                    "width_minos": [float(zm.merrors["width"].lower), float(zm.merrors["width"].upper)]
                    if "width" in zm.merrors else None}
    raw = {
        "J/psi": (jpsi.values["m_jpsi"], jpsi.errors["m_jpsi"], PDG["J/psi"]),
        "psi(2S)": (psi2s.values["m_psi2s"], psi2s.errors["m_psi2s"], PDG["psi(2S)"]),
        "Upsilon(1S)": (ups.values["m_1s"], ups.errors["m_1s"], PDG["Upsilon(1S)"]),
        "Upsilon(2S)": (ups.values["m_2s"], ups.errors["m_2s"], PDG["Upsilon(2S)"]),
        "Upsilon(3S)": (ups.values["m_3s"], ups.errors["m_3s"], PDG["Upsilon(3S)"]),
        "Z": (zres.values["m_z"], zres.errors["m_z"], PDG["Z"]),
    }
    SUMMARY["pdg_comparison"] = {k: {"measured": v[0], "error": v[1], "pdg": v[2], "ratio": v[0] / v[2]} for k, v in raw.items()}
    SUMMARY["pdg_comparison"]["Z width"] = {"measured": zres.values["width"], "error": zres.errors["width"], "pdg": PDG_Z_WIDTH}

    points = [(jpsi.values["m_jpsi"], jpsi.values["sigma_jpsi"], jpsi.errors["sigma_jpsi"]),
              (psi2s.values["m_psi2s"], psi2s.values["sigma_psi2s"], psi2s.errors["sigma_psi2s"]),
              (ups.values["m_1s"], ups.values["sigma_1s"], ups.errors["sigma_1s"]),
              (zres.values["m_z"], zres.values["sigma_z"], zres.errors["sigma_z"])]
    coef = resolution_model(points)
    SUMMARY["relative_resolution_model"] = {"a": float(coef[0]), "b_per_GeV": float(coef[1])}

    plot_resolution(points, coef, jb, je)
    plot_mass_scale()

    search(df, coef, n_toys, zres.values["n_z"], workers)
    SUMMARY["runtime_s"] = time.time() - t0
    (RES / "summary.json").write_text(json.dumps(SUMMARY, indent=2, default=float), encoding="utf-8")
    print(f"done in {time.time() - t0:.0f}s", flush=True)


def plot_resolution(points, coef, jb, je):
    fig, ax = plt.subplots(figsize=(6.4, 4))
    names = [r"J/$\psi$", r"$\psi$(2S)", r"$\Upsilon$(1S)", "Z"]
    for (m, s, e), n in zip(points, names):
        ax.errorbar(m, 100 * s / m, 100 * e / m, fmt="o", color=C["total"])
        ax.annotate(n, (m, 100 * s / m), xytext=(6, 6), textcoords="offset points")
    mm = np.geomspace(2.5, 120, 100)
    ax.plot(mm, 100 * (coef[0] + coef[1] * mm), color=C["sig"], label="linear model used in the search")
    m0 = PDG["J/psi"]
    ax.errorbar(m0, 100 * jb.values["sigma_jpsi"] / m0, 100 * jb.errors["sigma_jpsi"] / m0, fmt="s", color=C["band1"],
                label=r"J/$\psi$, both muons |η| < 0.9 (barrel)")
    ax.errorbar(m0 * 1.06, 100 * je.values["sigma_jpsi"] / m0, 100 * je.errors["sigma_jpsi"] / m0, fmt="^", color="#9b2c2c",
                label=r"J/$\psi$, both muons |η| > 1.2 (endcap)")
    ax.set_xscale("log"); ax.set_xlabel(r"$m_{\mu\mu}$ [GeV]"); ax.set_ylabel(r"mass resolution $\sigma_m / m$ [%]")
    ax.set_title("Dimuon mass resolution")
    ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(FIG / "mass_resolution.png"); plt.close(fig)


def plot_mass_scale():
    comp = SUMMARY["pdg_comparison"]
    names = ["J/psi", "psi(2S)", "Upsilon(1S)", "Upsilon(2S)", "Upsilon(3S)", "Z"]
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    for i, n in enumerate(names):
        r = comp[n]
        ax.errorbar(i, 1e3 * (r["ratio"] - 1), 1e3 * r["error"] / r["pdg"], fmt="o", color=C["total"])
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xticks(range(len(names)), [n.replace("Upsilon", "Υ").replace("psi", "ψ") for n in names])
    ax.set_ylabel(r"$m_{fit}/m_{PDG} - 1$ [‰]")
    ax.set_title("Momentum-scale check against PDG masses")
    fig.tight_layout(); fig.savefig(FIG / "mass_scale.png"); plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--toys", type=int, default=300)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    main(a.toys, a.workers)
