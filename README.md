# Dimuon resonances in CMS open data

![tests](https://github.com/abhinav343/cms-dimuon-resonances/actions/workflows/tests.yml/badge.svg)

A complete, small-scale version of the statistical workflow used in LHC analyses, applied to
**100,000 dimuon events recorded by CMS in 2011** (√s = 7 TeV, CERN Open Data):

1. reconstruct the invariant-mass spectrum and rediscover a century of particle physics in one plot;
2. measure the J/ψ, ψ(2S), Υ(1S, 2S, 3S) and Z bosons with **unbinned extended maximum-likelihood fits**;
3. quantify significances with the **profile-likelihood ratio**, check the detector's momentum scale
   and mass resolution;
4. run a **search for a new narrow resonance** in the 12–60 GeV continuum, with the
   **look-elsewhere effect** from pseudo-experiments and **CLs upper limits** with expected bands.

![Dimuon spectrum](figures/dimuon_spectrum.png)

## Key results

| Quantity | This analysis | PDG |
|---|---|---|
| J/ψ mass | 3093.86 ± 0.48 MeV | 3096.90 MeV |
| ψ(2S) mass · local significance | 3684.5 ± 3.7 MeV · **14.1σ** | 3686.10 MeV |
| Υ(1S), Υ(2S), Υ(3S) masses | 9445.2 ± 3.0, 10014.7 ± 9.5, 10337.2 ± 11.8 MeV | 9460.4, 10023.3, 10355.2 MeV |
| Υ(2S), Υ(3S) significance | **11.1σ, 9.3σ** | |
| Z mass | 91.022 ± 0.071 GeV | 91.188 GeV |
| Z width (MINOS) | **2.19 ± 0.22 GeV** | 2.4955 GeV |
| J/ψ mass resolution, both muons in the barrel vs. both in the endcaps | 22.6 ± 0.5 vs. 42.7 ± 1.1 MeV | |

**Momentum scale.** All six fitted masses come out 0.04–0.18% *below* the PDG values. The shift is
significant for the J/ψ (6.3σ) and the Υ(1S) (5.0σ), marginal for the Z (2.3σ), and within 1.5σ for the
other three. The common sign is what an uncalibrated muon momentum scale plus unmodelled final-state
radiation would produce, but this analysis does not separate the two. It is shown in
`figures/mass_scale.png`. The relative
mass resolution grows from 1.0% at the J/ψ to 1.3% at the Z.

**Search.** In the 12–60 GeV Drell–Yan continuum (45,873 events), the background is described by an exp(Chebyshev) function of order 7, chosen by AIC from orders 2–10. Scanning 230 narrow-resonance mass hypotheses, the largest excess is **2.2σ local at 14.6 GeV**. In 300 background-only pseudo-experiments a fluctuation at least this large happens 74% of the time (global p = 0.74), a trials factor of about 70, so **there is no evidence for a new resonance**. The 95% CLs upper limits are about 55 signal events at 30 GeV (1.05% of the observed Z yield), in line with expectation. The pseudo-experiments also confirm Wilks' theorem at a fixed mass: P(q₀ > 4) = 0.027 from toys against 0.023 asymptotically.

## Methods

* **Lineshapes.** Crystal Ball for the quarkonia (a Gaussian core with a power-law radiative tail), with
  tail parameters taken from the high-statistics J/ψ and fixed elsewhere. For the Υ states, the three
  peaks share one resolution that scales with mass. For the Z, a relativistic Breit–Wigner is
  convolved (by FFT) with a Crystal Ball. A plain Voigtian fit returns Γ<sub>Z</sub> ≈ 3.0 GeV, because the
  width absorbs the radiative tail. That bias was found and fixed during the analysis.
* **Fits.** Unbinned extended likelihoods, minimised with iminuit (MIGRAD, HESSE, MINOS); goodness of fit
  from Poisson pulls.
* **Significance.** q₀ = −2 ln[L(b-only)/L(s+b)] with all nuisance parameters profiled, Z = √q₀ (Wilks).
  Wilks' theorem is checked against pseudo-experiments.
* **Search engine** (`dimuon/search.py`). Binned Poisson likelihood with 100 MeV bins. The background
  is exp(Σ c<sub>k</sub> T<sub>k</sub>), with the Chebyshev order chosen by AIC. The signal is a Gaussian whose
  width follows the measured resolution, and the mass hypotheses are spaced by 0.6σ. The Chebyshev
  basis and the bin boundaries are precomputed and the Gaussian bin integrals are exact, so one full
  scan of 230 masses takes about 5 seconds on one core and hundreds of pseudo-experiments are affordable.
* **Look-elsewhere effect.** Global p-value from the distribution of the maximum local significance in
  background-only pseudo-experiments, cross-checked with the Gross–Vitells upcrossing formula.
* **Limits.** Asymptotic CLs with the q̃<sub>μ</sub> statistic, with expected ±1σ/±2σ bands from the Asimov
  approximation (Cowan, Cranmer, Gross & Vitells 2011).

## Figures

| | |
|---|---|
| ![](figures/fit_jpsi.png) | ![](figures/fit_upsilon.png) |
| ![](figures/fit_z.png) | ![](figures/z_width_profile.png) |
| ![](figures/mass_resolution.png) | ![](figures/mass_scale.png) |
| ![](figures/search_local_pvalue.png) | ![](figures/search_cls_limits.png) |

![](figures/search_lee_and_wilks.png)

## Reproduce

```bash
pip install -r requirements-dev.txt
python scripts/fetch_data.py                       # 14 MB CSV from opendata.cern.ch (CC0)
pytest -q
python scripts/run_analysis.py --toys 300 --workers 4
```

Tests cover the normalisation of every lineshape, the recovery of injected signals, the agreement of
binned and unbinned fits, exact CLs results for counting experiments (the n = 0 limit is ln 20), and
Wilks' theorem in the large-sample limit.

## Limitations

This is open data without the official calibrations, efficiencies or luminosity, so the limits are
quoted in signal events and relative to the observed Z yield, not as cross sections. The event
selection (one global and one global-or-tracker muon) is fixed by the dataset. In the J/ψ fit the
Crystal Ball exponent runs to its upper limit (n = 50), so the tail is effectively exponential. Background shapes
are data-driven, and the choice of functional form is a systematic uncertainty that is not
propagated here.

## References

T. McCauley (2017), *Datasets derived from the Run2011A SingleElectron, SingleMu, DoubleElectron, and
DoubleMu primary datasets*, CERN Open Data Portal, https://opendata.cern.ch/record/545 (CC0) · S. Navas
et al. (Particle Data Group), Phys. Rev. D 110, 030001 (2024) · Cowan, Cranmer, Gross & Vitells, Eur. Phys. J. C 71, 1554 (2011) · Gross & Vitells,
Eur. Phys. J. C 70, 525 (2010) · Read, J. Phys. G 28, 2693 (2002) · Oreglia, SLAC-R-236 (1980)
(Crystal Ball) · James & Roos, Comput. Phys. Commun. 10, 343 (1975) (MINUIT)

---
Abhinav Gupta · MIT licence
