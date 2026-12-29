"""Formal ETF10 lambda=1.0 generation: 25x candidates, TRAIN split only, E0 (3 events) + H. No validation/test."""
import json, sys, time
from pathlib import Path
import numpy as np, pandas as pd, torch
R = Path(__file__).resolve().parent
sys.path.insert(0, str(R / "TimeDiff"))
from data_provider.dow10_cond import TICKERS
from sample_joint_dow10 import load_conditioned_model, sha256
from scenario_generation import EVENTS, SPLITS, background_pool, generate_split, load_features, make_forecasts, write_json

MULTIPLIER, SPLIT = 25, "train"
torch.set_num_threads(4)
t0 = time.monotonic()
data, ckpt, out = R / "prices_etf10.csv", R / "lambda_1p0/train/model.pt", R / "lambda_1p0/generation_x25"
data_hash, ckpt_hash = sha256(data), sha256(ckpt)
prices, features = load_features(data)
model, meta, fs, cs = load_conditioned_model(ckpt, device="cuda:0", train_start="2005-01-01", train_end="2017-12-31", data_sha256=data_hash)
assert meta["args"]["lambda_condition"] == 1.0 and meta["universe"] == "etf10_ijr"
lo, hi, quota = SPLITS[SPLIT]
pool = background_pool(features, lo, hi)
f = make_forecasts(features, 0); f = f[f.setting == "E0"]
tasks = [(r["forecast_id"], 2 * list(EVENTS).index(r["event"]), r) for r in f.to_dict("records")]
tasks.append(("H_historical", 2 * len(EVENTS), None))  # same task indices (0, 2, 4, 6) as the default E0,E1 plan
out.mkdir(parents=True, exist_ok=False)
f.to_csv(out / "forecasts.csv", index=False, float_format="%.17g")
m = {"status": "generating", "tickers": TICKERS, "data": str(data), "data_sha256": data_hash, "checkpoint": str(ckpt),
     "checkpoint_sha256": ckpt_hash, "code_commit": (R / "TimeDiff/SOURCE_COMMIT").read_text().strip(), "generator_metadata": meta,
     "settings": ["E0"], "splits": {SPLIT: SPLITS[SPLIT]}, "n_backgrounds": {SPLIT: len(pool)}, "candidate_multiplier": MULTIPLIER,
     "relative_error_gate": .2, "retained_per_background_cap": 20, "generation_seed": 0, "batch_size": 128,
     "source_program_sha256": sha256(Path(__file__)), "summaries": []}
write_json(out / "manifest.json", m)
for label, index, forecast in tasks:
    seed = int(np.random.SeedSequence([0, 20, index, 0]).generate_state(1)[0])
    s = generate_split(model, fs, cs, features, prices, pool, pool, forecast, SPLIT, quota, out / label / SPLIT, seed,
                       batch_size=128, multiplier=MULTIPLIER)
    m["summaries"].append({"forecast_id": label, "generation_seed": seed, "multiplier": MULTIPLIER, **s})
    write_json(out / "manifest.json", m)
assert sha256(data) == data_hash and sha256(ckpt) == ckpt_hash
m["status"] = "complete" if all(s["status"] == "complete" for s in m["summaries"]) else "completed_with_generation_failures"
m["elapsed_seconds"] = time.monotonic() - t0
write_json(out / "manifest.json", m)
print("GENERATION", m["status"], round(m["elapsed_seconds"]), "s")
