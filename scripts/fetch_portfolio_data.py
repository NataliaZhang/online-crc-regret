"""Build data/portfolio_returns.npz from the public sources (needs network
access and `pip install yfinance`). The paper used a snapshot downloaded on
2026-09-07; a fresh download can differ slightly where the providers have
revised their series. After writing, the script reports whether the
evaluation window matches the paper's data (`scripts.check_data`).

    python -m scripts.fetch_portfolio_data [--out PATH] [--force]

An existing file is never overwritten without --force.

    r_risky_t    daily log return of the S&P 500 total-return index (^SP500TR, Yahoo Finance)
    r_riskfree_t ~ y_{t-1} / 252 - 7.5 (y_t - y_{t-1}), a 10-year Treasury position
                 built from the 10-year constant-maturity yield y_t (FRED series DGS10)

Each return is computed on its own series' trading calendar; the two series
are then restricted to their common dates.
"""
import argparse
import io
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parents[1] / "data" / "portfolio_returns.npz"
FRED_DGS10 = "https://fred.stlouisfed.org/graph/fredgraph.csv?id=DGS10"
DURATION_YEARS = 7.5
TRADING_DAYS = 252


def equity_returns():
    import yfinance as yf

    df = yf.download("^SP500TR", period="max", auto_adjust=True, progress=False)
    close = df.xs("^SP500TR", axis=1, level=-1)["Close"] if isinstance(df.columns, pd.MultiIndex) \
        else df["Close"]
    close = pd.Series(np.asarray(close, dtype=np.float64), index=df.index)
    close.index = pd.DatetimeIndex(close.index).tz_localize(None).normalize()
    close = close[close > 0].sort_index()
    close = close[~close.index.duplicated(keep="last")]
    return np.log(close).diff().dropna().rename("r_risky")


def treasury_returns():
    with urllib.request.urlopen(FRED_DGS10, timeout=60) as response:
        df = pd.read_csv(io.BytesIO(response.read()))
    date_col = next((c for c in ("observation_date", "DATE") if c in df.columns), df.columns[0])
    dates = pd.DatetimeIndex(pd.to_datetime(df[date_col])).tz_localize(None).normalize()
    y = pd.Series(pd.to_numeric(df["DGS10"], errors="coerce").to_numpy(dtype=np.float64),
                  index=dates).dropna().sort_index() / 100.0
    y = y[~y.index.duplicated(keep="last")]
    return (y.shift(1) / TRADING_DAYS - DURATION_YEARS * y.diff()).dropna().rename("r_riskfree")


def main(argv=None):
    from .check_data import check_portfolio

    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--force", action="store_true", help="overwrite an existing file")
    args = parser.parse_args(argv)
    if args.out.exists() and not args.force:
        raise SystemExit(f"{args.out} exists; pass --force to overwrite it or --out to write elsewhere")
    df = pd.concat([equity_returns(), treasury_returns()], axis=1, join="inner").dropna()
    df = df.sort_index().astype(np.float64)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, dates=df.index.to_numpy(dtype="datetime64[D]"),
                        r_risky=df["r_risky"].to_numpy(), r_riskfree=df["r_riskfree"].to_numpy())
    print(f"wrote {len(df)} days ({df.index[0].date()} to {df.index[-1].date()}) to {args.out}")
    print("\n".join(check_portfolio(args.out)[1]))


if __name__ == "__main__":
    main()
