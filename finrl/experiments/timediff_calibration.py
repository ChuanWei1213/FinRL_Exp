"""Paired group-D replay calibration on development data only."""
import json

import numpy as np
import pandas as pd

from .timediff_common import BATCH, N_ENVS, se, write_json

REPEATS = (1, 2, 4, 8)
PILOT_UPDATES = 8


def read_scores(path, updates=PILOT_UPDATES):
    rows = json.loads((path.parent / "validation_returns.json").read_text())
    return np.mean([r["real"] for r in rows if max(1, updates - 3) <= r["update"] <= updates], axis=0)


def _select(vectors):
    """Choose the smallest candidate within one paired SE of the best."""
    best = max(vectors, key=lambda k: float(vectors[k].mean()))
    eligible = []
    for key, vector in vectors.items():
        difference = vectors[best] - vector
        if np.mean(difference) <= se(difference) + 1e-12:
            eligible.append(key)
    return best, min(eligible)


def calibrate_grid(out, controls, make_job, run_jobs, workers, *, multiseed=False):
    """Train fixed repeats, then check larger pools only on evidence of overfitting.

    controls maps each case to its C job. The order is significant for ties,
    paired averaging, and the historical CSV/JSON exports.
    """
    gains = {}
    errors = []
    overfit = False
    comparisons = []
    score_key = "paired_gain_vs_C" if multiseed else "paired_validation_gain_vs_C"
    vector_key = "target_differences" if multiseed else "episode_differences"

    def run_grid(repeats, pools, stage):
        nonlocal overfit
        grid = {
            (case, repeat, pool): make_job(
                out, f"{case}_D_repeat{repeat}_pool{pool}", case, "D", PILOT_UPDATES, repeat, pool
            )
            for case in controls for repeat in repeats for pool in pools
        }
        run_jobs(out, list(grid.values()), workers, stage)
        for (case, repeat, pool), path in grid.items():
            diff = read_scores(path) - read_scores(controls[case])
            gains[case, repeat, pool] = diff
            comparisons.append({
                "case": case, "repeat": repeat, "pool_size": pool, score_key: float(diff.mean()),
                "paired_se": se(diff), vector_key: diff.tolist(),
            })
            if pool == 16:
                # Larger pools must not alter the original threshold population.
                for row in json.loads((path.parent / "updates.json").read_text()):
                    errors.append(row["validation_gain_se"])
                    if (row["replay_gain"] > row["replay_gain_se"]
                            and row["validation_gain"] < -row["validation_gain_se"]):
                        overfit = True

    def paired_mean(repeat, pool):
        # Average cases before computing the SE: they share validation targets.
        return np.mean([gains[case, repeat, pool] for case in controls], axis=0)

    run_grid(REPEATS, (16,), "pilot_seed0_D_repeats" if multiseed else "step3_fixed_repeat_calibration")
    best_repeat, minimum = _select({r: paired_mean(r, 16) for r in REPEATS})
    if overfit:
        run_grid((best_repeat,), (32, 64), "pilot_seed0_D_larger_pools" if multiseed else "step3_larger_pool_check")
    pools = (16, 32, 64) if overfit else (16,)
    vectors = {pool: paired_mean(best_repeat, pool) for pool in pools}
    best_pool, chosen = _select(vectors)
    settings = {
        "environment_pool_size": chosen,
        "minimum_repeats": minimum, "maximum_repeats": best_repeat,
        "improvement_threshold": max(float(np.median(errors)), 1e-10),
        "regression_threshold": max(float(np.quantile(errors, .9)), 1e-10),
        "plateau_patience": 2, "best_fixed_repeat": best_repeat,
        "best_raw_pool": best_pool, "larger_pool_triggered": overfit,
        ("pooled_gain_vs_C" if multiseed else "pooled_case_score"): float(vectors[chosen].mean()),
    }
    pd.DataFrame([{k: v for k, v in row.items() if k != vector_key} for row in comparisons]).to_csv(
        out / "D_calibration_candidates.csv", index=False
    )
    write_json(out / "D_calibration_evidence.json", comparisons)
    return settings


def calibrate_pilot(out, cases, make_job, run_jobs, workers, *, metadata):
    """Both 2018 pilots already trained C and run adaptive D after selection."""
    controls = {case: out / "jobs" / f"{case}_C" / "job.json" for case in cases}
    settings = calibrate_grid(out, controls, make_job, run_jobs, workers)
    settings.update({
        "active_parallel_environments": N_ENVS,
        "threshold_estimation": "median / 90th percentile of paired real-2018 validation update standard errors",
        "calibration_interactions_per_candidate": PILOT_UPDATES * BATCH,
        "selection_score": "mean paired real-2018 validation gain over updates 5-8 versus C at the same step",
        "formal_parameters_locked": False,
        **metadata,
    })
    write_json(out / "D_selected_parameters.json", settings)
    adaptive = {k: settings[k] for k in (
        "minimum_repeats", "maximum_repeats", "improvement_threshold", "regression_threshold"
    )}
    jobs = [make_job(out, f"{case}_D_adaptive", case, "D", 32,
                     pool=settings["environment_pool_size"], adaptive=adaptive) for case in cases]
    run_jobs(out, jobs, workers, "step3_adaptive_D_validation")
    return settings
