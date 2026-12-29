"""Independent acceptance check of generation_x25 from the saved arrays."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
R = Path(__file__).resolve().parent; sys.path.insert(0, str(R / "TimeDiff"))
from data_provider.dow10_cond import TICKERS
from scenario_generation import load_features
G = R / "lambda_1p0/generation_x25"; m = json.loads((G / "manifest.json").read_text())
_, F = load_features(R / "prices_etf10.csv"); X = F.to_numpy(); iu = np.triu_indices(10, 1)
corr = lambda a: np.array([np.corrcoef(w.T)[iu].mean() for w in a])
rows = []
for s in m["summaries"]:
    d = G / s["forecast_id"]; assert [p.name for p in d.iterdir()] == ["train"]
    z = np.load(d / "train/paths.npz"); c = pd.read_csv(d / "train/candidates.csv")
    assert z["tickers"].tolist() == TICKERS and len(c) == 20000
    cl, h, l = z["close"], z["high"], z["low"]
    assert np.isfinite(cl).all() and (l > 0).all() and (l <= cl).all() and (cl <= h).all()
    r = np.diff(np.log(np.concatenate([z["anchor_close"][:, None], cl], 1)), axis=1)
    p = np.log1p(np.expm1(r).mean(-1)); real = np.stack([np.expm1(p.sum(1)), p.std(1, ddof=1) * 252**.5], 1)
    err = np.abs(real - z["target"]) / np.abs(z["target"])
    dt = pd.to_datetime(z["anchor_dates"]); n = np.bincount(z["background_id"]).max(); assert n <= 20
    assert dt.min() >= pd.Timestamp("2005-01-01") and dt.max() <= pd.Timestamp("2017-12-31")
    rows.append({"cond": s["forecast_id"], "kept": len(cl), "last_used_candidate": int(z["candidate_id"].max()) + 1, "hit%": 100 * s["condition_hit_rate_before_selection"],
        "total_hits": s["valid_condition_hit_count"], "max_rel_err": err.max(), "backgrounds": len(np.unique(z["background_id"])), "max_per_bg": n,
        "corr_kept": corr(r).mean(), "corr_real_bg": corr(np.stack([X[b:b+21, ::3] for b in z["background_id"]])).mean(),
        "vol_tgt%": 100 * np.median(z["target"][:, 1]), "vol_kept%": 100 * np.median(real[:, 1]), "ret_tgt%": 100 * np.median(z["target"][:, 0]), "ret_kept%": 100 * np.median(real[:, 0]),
        "repair_hi%": 100 * s["high_repair_fraction_retained"], "repair_lo%": 100 * s["low_repair_fraction_retained"]})
t = pd.DataFrame(rows); t.to_csv(G / "acceptance.csv", index=False); print(m["status"]); print(t.round(3).T.to_string())
