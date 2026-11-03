"""Check that the data files are the ones used in the paper.

    python -m scripts.check_data

data/creditcard.csv is checked by its SHA-256. For data/portfolio_returns.npz
the check is on the content of the evaluation window (the dates and both
return series, 1991-01-01 to 2025-12-31), so a file rebuilt by
`scripts.fetch_portfolio_data` passes exactly when its numbers in the window
are those of the paper. Per-year checksums show where a download differs.
"""
import hashlib
from pathlib import Path

import numpy as np

DATA_DIR = Path(__file__).resolve().parents[1] / "data"

CREDITCARD_SHA256 = "76274b691b16a6c49d3f159c883398e03ccd6d1ee12d9d8ee38f4b4b98551a89"

#: The snapshot used in the paper (downloaded 2026-09-07; 9660 days from
#: 1988-01-05 to 2026-09-03): SHA-256 of the file, and of the content of its
#: evaluation window (8742 days).
PORTFOLIO_FILE_SHA256 = "313fcc4480fc00ed0dab8f6d9c55cdd0ae7bd590a15f6bd826b16129daec18db"
PORTFOLIO_WINDOW = ("1991-01-01", "2025-12-31")
PORTFOLIO_WINDOW_SHA256 = "1953c801be81395522b68c195047058a1db550d651d83271d182f1ee667b7f45"
#: year: (first 16 hex digits of the content SHA-256, number of days)
PORTFOLIO_YEARS = {
    1991: ("7fa4c68ea687d942", 250), 1992: ("2ec7c21660f04bc6", 251),
    1993: ("5678a77ff4dd9143", 250), 1994: ("50c8145975df4d22", 249),
    1995: ("65e67d8df63f2640", 250), 1996: ("9e5784cf5cca0772", 251),
    1997: ("897b94260cbabe31", 250), 1998: ("dc1d4051d685bd76", 250),
    1999: ("8a282f0893019b7a", 250), 2000: ("52f8b62e28addce8", 251),
    2001: ("81d32de50f8a5692", 246), 2002: ("68021dc0553e9d97", 250),
    2003: ("81d0b4b84802c171", 250), 2004: ("27489cb576ecfc1a", 250),
    2005: ("edac94c695928b71", 250), 2006: ("deb3097dc08ef35d", 250),
    2007: ("4197ff15114f64e3", 249), 2008: ("ddb93c9aac381c77", 251),
    2009: ("17f1da9f60083784", 250), 2010: ("10b6f27273962818", 250),
    2011: ("a45ca397ef5347f5", 250), 2012: ("82a342856fb355aa", 248),
    2013: ("c5e1c49247c6e904", 250), 2014: ("e0d605e2b4ee9db0", 250),
    2015: ("106acdb3ee277887", 250), 2016: ("568661e9e8639575", 250),
    2017: ("b1e93dca2af3ac27", 250), 2018: ("b09bbdf5b964ee47", 249),
    2019: ("7a862537836a9542", 250), 2020: ("a49294e0c46c090e", 251),
    2021: ("f7b2c4ab4029bf2a", 250), 2022: ("6e4163e716e48e2f", 249),
    2023: ("cbeb69117d90ad6c", 249), 2024: ("45e05b4b357e043d", 250),
    2025: ("943b2ac0c688bdb0", 248),
}


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _content_sha256(dates, r_risky, r_riskfree):
    h = hashlib.sha256()
    for a in (dates.astype("datetime64[D]").astype(np.int64), r_risky.astype(np.float64),
              r_riskfree.astype(np.float64)):
        h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()


def check_creditcard(path=DATA_DIR / "creditcard.csv"):
    """(ok, message)."""
    if not Path(path).exists():
        return False, f"{path}: missing (see README.md, Data)"
    digest = file_sha256(path)
    if digest == CREDITCARD_SHA256:
        return True, f"{path}: matches the paper's file"
    return False, f"{path}: SHA-256 {digest} differs from the paper's {CREDITCARD_SHA256}"


def check_portfolio(path=DATA_DIR / "portfolio_returns.npz"):
    """(ok, message lines). ok is True when the evaluation window's content
    equals the paper's."""
    if not Path(path).exists():
        return False, [f"{path}: missing (python -m scripts.fetch_portfolio_data)"]
    with np.load(path) as d:
        dates = d["dates"].astype("datetime64[D]")
        r_risky, r_riskfree = d["r_risky"], d["r_riskfree"]
    lo, hi = (np.datetime64(s, "D") for s in PORTFOLIO_WINDOW)
    mask = (dates >= lo) & (dates <= hi)
    dates, r_risky, r_riskfree = dates[mask], r_risky[mask], r_riskfree[mask]
    if _content_sha256(dates, r_risky, r_riskfree) == PORTFOLIO_WINDOW_SHA256:
        return True, [f"{path}: the evaluation window ({mask.sum()} days) matches the paper's data"]
    lines = [f"{path}: the evaluation window differs from the paper's data "
             f"({mask.sum()} days, the paper's has 8742). Years that differ:"]
    years = dates.astype("datetime64[Y]").astype(int) + 1970
    for year, (ref, n_ref) in PORTFOLIO_YEARS.items():
        k = years == year
        got = _content_sha256(dates[k], r_risky[k], r_riskfree[k])[:16]
        if got != ref:
            lines.append(f"  {year}: {k.sum()} days (paper: {n_ref})")
    return False, lines


def main():
    ok_cc, msg = check_creditcard()
    print(msg)
    ok_pf, lines = check_portfolio()
    print("\n".join(lines))
    if Path(DATA_DIR / "portfolio_returns.npz").exists():
        digest = file_sha256(DATA_DIR / "portfolio_returns.npz")
        if digest == PORTFOLIO_FILE_SHA256:
            print("  (it is the paper's snapshot file itself)")
    raise SystemExit(0 if ok_cc and ok_pf else 1)


if __name__ == "__main__":
    main()
