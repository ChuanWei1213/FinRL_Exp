"""Small quality check of the ETF10 lambda=1.0 generator (not the formal banks): 1000 candidates per cell."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd, torch
R = Path(__file__).resolve().parent
sys.path.insert(0, str(R / "TimeDiff"))
from sample_joint_dow10 import load_conditioned_model, sha256
from scenario_generation import SPLITS, background_pool, generate_split, load_features, make_forecasts
torch.set_num_threads(4)
data = R / "prices_etf10.csv"
prices, features = load_features(data)
model, meta, fs, cs = load_conditioned_model(R / "lambda_1p0/train/model.pt", device="cuda:0", train_start="2005-01-01",
                                             train_end="2017-12-31", data_sha256=sha256(data))
assert meta["args"]["lambda_condition"] == 1.0 and meta["universe"] == "etf10_ijr"
pools = {k: background_pool(features, lo, hi) for k, (lo, hi, _) in SPLITS.items()}
f = make_forecasts(features, 0); f = f[f.setting == "E0"]
print(f[["forecast_id", "predicted_return", "predicted_volatility"]].to_string(index=False))
out = R / "lambda_1p0/check"; rows = []
for i, r in enumerate(f.to_dict("records") + [None]):
    label = r["forecast_id"] if r else "H_historical"
    for j, split in enumerate(SPLITS):
        seed = int(np.random.SeedSequence([0, 99, i, j]).generate_state(1)[0])
        s = generate_split(model, fs, cs, features, prices, pools[split], pools["train"], r, split, 200, out / label / split, seed)
        a = pd.read_csv(out / label / split / "candidates.csv")
        rows.append({"cond": label, "split": split, "hit%": 100 * s["condition_hit_rate_before_selection"],
                     "tgt_ret%": 100 * a.target_return.median(), "gen_ret%": 100 * a.generated_return.median(),
                     "tgt_vol%": 100 * a.target_volatility.median(), "gen_vol%": 100 * a.generated_volatility.median(),
                     "corr_gen": s["mean_pairwise_correlation_all"], "corr_real": s["mean_pairwise_correlation_paired_real"],
                     "repair_hi%": 100 * s["high_repair_fraction_all"], "repair_lo%": 100 * s["low_repair_fraction_all"],
                     "invalid": s["invalid_price_or_feature_count"]})
t = pd.DataFrame(rows); t.to_csv(R / "lambda_1p0/check_summary.csv", index=False); print(t.round(2).to_string(index=False))
