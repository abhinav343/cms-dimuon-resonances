"""Download the CMS 2011 dimuon open dataset (CERN Open Data Portal, record 545, CC0 licence)."""
from pathlib import Path
from urllib.request import urlretrieve

URL = "https://opendata.cern.ch/record/545/files/Dimuon_DoubleMu.csv"

if __name__ == "__main__":
    out = Path(__file__).resolve().parents[1] / "data" / "Dimuon_DoubleMu.csv"
    out.parent.mkdir(exist_ok=True)
    if not out.exists():
        print("downloading", URL)
        urlretrieve(URL, out)
    print(out, out.stat().st_size // 1024, "kB")
