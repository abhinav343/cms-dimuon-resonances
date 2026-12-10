"""CMS 2011 dimuon open data: loading, invariant-mass reconstruction and kinematics.

Dataset: T. McCauley (2017), "Datasets derived from the Run2011A SingleElectron, SingleMu, DoubleElectron,
and DoubleMu primary datasets", https://opendata.cern.ch/record/545 (CC0). 100k events with two global muons
(or one global + one tracker muon), selected from the DoubleMu primary dataset.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
DEFAULT_FILE = DATA_DIR / "Dimuon_DoubleMu.csv"
MUON_MASS = 0.1056583755  # GeV (PDG)

# PDG 2024 masses [GeV] used for reference lines and comparisons
PDG = {
    "eta": 0.547862, "rho/omega": 0.78266, "phi": 1.019461, "J/psi": 3.096900, "psi(2S)": 3.686097,
    "Upsilon(1S)": 9.46040, "Upsilon(2S)": 10.02326, "Upsilon(3S)": 10.3552, "Z": 91.1880,
}
PDG_Z_WIDTH = 2.4955


def load(path: Path | str = DEFAULT_FILE) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["M_reco"] = invariant_mass(df)
    px, py, pz, e = (df[f"{c}1"] + df[f"{c}2"] for c in ("px", "py", "pz", "E"))
    df["pt_pair"] = np.hypot(px, py)
    df["y_pair"] = 0.5 * np.log((e + pz) / (e - pz))
    df["max_abs_eta"] = np.maximum(df.eta1.abs(), df.eta2.abs())
    return df


def invariant_mass(df: pd.DataFrame) -> np.ndarray:
    """m^2 = (E1 + E2)^2 - |p1 + p2|^2, using the muon momenta and the PDG muon mass."""
    e1 = np.sqrt(df.px1**2 + df.py1**2 + df.pz1**2 + MUON_MASS**2)
    e2 = np.sqrt(df.px2**2 + df.py2**2 + df.pz2**2 + MUON_MASS**2)
    m2 = (e1 + e2) ** 2 - (df.px1 + df.px2) ** 2 - (df.py1 + df.py2) ** 2 - (df.pz1 + df.pz2) ** 2
    return np.sqrt(np.clip(m2, 0, None)).to_numpy()


def mass_window(df: pd.DataFrame, lo: float, hi: float, column: str = "M_reco") -> np.ndarray:
    m = df[column].to_numpy()
    return m[(m > lo) & (m < hi)]
