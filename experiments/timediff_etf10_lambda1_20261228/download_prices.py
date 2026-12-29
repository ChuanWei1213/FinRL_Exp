"""Download the 10 ETFs of branch etf10-ijr in the exact format of datasets/dow10 (Yahoo, auto_adjust=True).

prices_2004_2025.csv: 2004-07-01..2025-12-31; prices_2004.csv: the same download cut at 2022-12-30.
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf

HERE = Path(__file__).resolve().parent
TICKERS = ["SPY", "VTI", "QQQ", "VUG", "VTV", "IJH", "IWF", "IVW", "VGT", "IJR"]
START, END = "2004-07-01", "2026-01-01"  # end is exclusive
FILES = {"prices_2004_2025.csv": "2025-12-31", "prices_2004.csv": "2022-12-30"}


def main():
    for name in FILES:
        if (HERE / name).exists():
            raise FileExistsError(HERE / name)
    yf.set_tz_cache_location(str(HERE / "yfinance_cache"))
    raw = yf.download(TICKERS, start=START, end=END, interval="1d", auto_adjust=True,
                      progress=False, group_by="column")
    frames = []
    for t in TICKERS:
        f = pd.DataFrame({k: raw[k.capitalize()][t] for k in ("close", "high", "low")})
        f.index = pd.to_datetime(f.index).tz_localize(None)
        frames.append(f.assign(tic=t).rename_axis("date").reset_index())
    prices = pd.concat(frames)[["date", "tic", "close", "high", "low"]].sort_values(["date", "tic"])
    v = prices[["close", "high", "low"]].to_numpy(float)
    assert np.isfinite(v).all() and (v > 0).all(), "missing or non-positive prices"
    assert (prices.high >= prices.close * (1 - 1e-9)).all() and (prices.low <= prices.close * (1 + 1e-9)).all()
    assert (prices.groupby("date").tic.nunique() == len(TICKERS)).all()
    meta = {"tickers": TICKERS, "source": "Yahoo Finance via yfinance", "yfinance_version": yf.__version__,
            "auto_adjust": True, "downloaded_utc": pd.Timestamp.now(tz="UTC").isoformat(), "files": {}}
    for name, last in FILES.items():
        part = prices[prices.date <= last]
        part.to_csv(HERE / name, index=False, date_format="%Y-%m-%d")
        meta["files"][name] = {"rows": len(part), "first": str(part.date.min().date()), "last": str(part.date.max().date()),
                               "sha256": hashlib.sha256((HERE / name).read_bytes()).hexdigest()}
    (HERE / "metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
