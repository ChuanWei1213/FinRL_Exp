"""PPO training, adaptive replay and exact continuation for TimeDiff experiments."""
import json
from pathlib import Path
import random
import shutil
import time

import numpy as np
import pandas as pd
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.logger import configure

from .timediff_common import (
    BATCH, N_ENVS, N_STEPS, digest, now, parameter_hash, se, shared_sources, write_json,
)


def pool_decision(config, age, plateau, gain):
    """Regression takes precedence over plateau and the hard repeat limit."""
    if config["group"] != "D":
        return "continue", plateau
    thresholds = config.get("adaptive")
    if not thresholds:
        return ("fixed_repeat_limit" if age >= config["repeat"] else "continue"), plateau
    plateau = plateau + 1 if gain <= thresholds["improvement_threshold"] else 0
    if age >= thresholds["minimum_repeats"]:
        if gain < -thresholds["regression_threshold"]:
            return "validation_regression", plateau
        if plateau >= 2:
            return "plateau", plateau
    if age >= thresholds["maximum_repeats"]:
        return "maximum_repeats", plateau
    return "continue", plateau


def _observations(envs):
    return {key: np.stack([env._obs()[key] for env in envs]) for key in ("state", "last_action")}


def _restore(out, state, controller, vec, pilot):
    controller.restore(state["controller"])
    for env, saved in zip(vec.envs, state["envs"], strict=True):
        env.restore(saved)
    model = PPO.load(out / state["checkpoint"], env=vec, device="cpu", force_reset=False)
    model._last_obs = _observations(vec.envs)
    model._last_episode_starts = (
        np.ones(N_ENVS, dtype=bool) if pilot else np.array(state["last_episode_starts"], dtype=bool)
    )
    vec._seeds = [None] * N_ENVS
    # Loading the policy consumes randomness. Restore all streams afterwards.
    torch.set_rng_state(torch.tensor(state["torch_rng"], dtype=torch.uint8))
    ns = state["numpy_rng"]
    np.random.set_state((ns[0], np.array(ns[1], dtype=np.uint32), *ns[2:]))
    ps = state["python_rng"]
    random.setstate((ps[0], tuple(ps[1]), ps[2]))
    return model


def _prelude_metrics(model, envs):
    counts = np.sum([env.k_counts for env in envs], axis=0)
    episodes = model.ep_info_buffer
    real = sum(env.real_days for env in envs)
    synthetic = sum(env.synthetic_days for env in envs)
    assert real + synthetic == model.num_timesteps
    return {
        "actual_real_price_steps": real, "actual_synthetic_price_steps": synthetic,
        "prefix_steps": sum(e.prefix_days for e in envs),
        "suffix_steps": sum(e.suffix_days for e in envs),
        "stale_pool_continuation_steps": sum(e.stale_pool_days for e in envs),
        "completed_k_counts": counts.tolist(),
        "mean_completed_k": float(np.dot(counts, np.arange(22)) / counts.sum()),
        "rollout_reward_mean": float(np.mean([e["r"] for e in episodes])),
        "rollout_suffix_reward_mean": float(np.mean([e["suffix_r"] for e in episodes])),
    }


def run_worker(job_path, stop_after, *, controller_cls, env_cls, vec_cls,
               extractor_cls, evaluate, validation_row=None, use_job_seed=False):
    """The fixed-horizon pilot uses simple validation and ends each rollout at reset.
    Random-k variants supply a suffix evaluator and carry open episodes across updates.
    """
    job_path = Path(job_path)
    config = json.loads(job_path.read_text())
    out = job_path.parent
    if "shared_sources" in config and config["shared_sources"] != shared_sources():
        raise RuntimeError(f"Shared PPO sources changed since job creation: {job_path}")
    torch.set_num_threads(config.get("threads", 2))
    torch.set_num_interop_threads(1)
    config_hash = digest(config)
    status = out / "status.json"
    if status.exists():
        prior = json.loads(status.read_text())
        assert prior["config_sha256"] == config_hash
        if prior["status"] == "complete":
            return

    pilot = validation_row is None
    seed = config["seed"] if use_job_seed else 0
    banks = Path(config["banks"])
    real = np.load(banks / "real_train.npy", mmap_mode="r")
    val = np.load(banks / "real_validation.npy", mmap_mode="r")
    syn = synval = syntrain = None
    if config["group"] != "R":
        fid = "H_historical" if config["group"] == "H" else config["case"]
        syn = np.load(banks / f"{fid}_train.npy", mmap_mode="r")
        synval = np.load(banks / f"{fid}_validation.npy", mmap_mode="r")
    if not pilot:
        train = real[np.linspace(0, len(real)-1, 64, dtype=int)]
        if syn is not None:
            indices = np.random.default_rng(20261116).choice(len(syn), 64, replace=False)
            syntrain = syn[np.sort(indices)]

    def validate(model, update):
        if pilot:
            return {"update": update, "real": evaluate(model, val).tolist(),
                    "synthetic": evaluate(model, synval).tolist() if synval is not None else []}
        return validation_row(model, val, synval, train, syntrain, update)

    kwargs = {} if pilot else {"k_max": config["k_max"], "seed": seed}
    controller = controller_cls(real, syn, config["group"], config["case_id"], config.get("pool_size", 16), **kwargs)
    vec = vec_cls([lambda i=i: env_cls(controller, i) for i in range(N_ENVS)])
    try:
        _train(out, config, config_hash, stop_after, pilot, seed, controller, vec,
               extractor_cls, validate, evaluate)
    finally:
        vec.close()


def _train(out, config, config_hash, stop_after, pilot, seed, controller, vec,
           extractor_cls, validate, evaluate):
    envs = vec.envs
    status = out / "status.json"
    identity = {"config": config, "config_sha256": config_hash}
    write_json(status, {**identity, "status": "running", ("started_utc" if pilot else "updated_utc"): now()})
    resume = out / "resume.json"
    latest = out / "latest_model.zip"
    if resume.exists() and (not pilot or latest.exists()):
        state = json.loads(resume.read_text())
        model = _restore(out, state, controller, vec, pilot)
        start = state["update"] + 1
        records = [r for r in json.loads((out / "updates.json").read_text()) if r["update"] < start]
        evaluations = [r for r in json.loads((out / "validation_returns.json").read_text()) if r["update"] < start]
        initial = json.loads((out / "initialization.json").read_text())
        best, age, plateau = state["best"], state["pool_age"], state["plateau"]
    else:
        model = PPO("MultiInputPolicy", vec, seed=seed, device="cpu", n_steps=N_STEPS,
                    batch_size=504, n_epochs=10, learning_rate=3e-4, gamma=.99,
                    gae_lambda=.95, clip_range=.2, ent_coef=0., verbose=0,
                    policy_kwargs={"features_extractor_class": extractor_cls, "net_arch": dict(pi=[64], vf=[64])})
        initial = {"seed": seed, "policy_sha256": parameter_hash(model),
                   "parameter_count": sum(p.numel() for p in model.policy.parameters())}
        write_json(out / "initialization.json", initial)
        records, evaluations = [], [validate(model, 0)]
        best = float(np.mean(evaluations[0]["real"]))
        age, plateau, start = 0, 0, 1
        model.save(out / "initial_model")
        model.save(out / "best_model")
    before = np.array(evaluations[-1]["real"])
    model.set_logger(configure(str(out / "ppo"), ["csv"]))
    started = time.monotonic()
    final = config["updates"] if stop_after is None else min(config["updates"], stop_after)
    for update in range(start, final + 1):
        replay = None
        if config["group"] == "D":
            replay = (controller.replay(envs),) if pilot else controller.replay_sample()
            replay_before = evaluate(model, *replay)
        tick = time.monotonic()
        model.learn(total_timesteps=BATCH, reset_num_timesteps=False, progress_bar=False, log_interval=1)
        training_seconds = time.monotonic() - tick
        assert model.num_timesteps == update * BATCH
        if pilot:
            assert all(env.day == 0 for env in envs), "Pilot rollouts must end on an episode boundary"
        tick = time.monotonic()
        row = validate(model, update)
        after = np.array(row["real"])
        change = after - before
        delta = evaluate(model, *replay) - replay_before if replay is not None else None
        validation_seconds = time.monotonic() - tick
        age += 1
        reason, plateau = pool_decision(config, age, plateau, change.mean())
        rotate = reason != "continue"
        record = {
            "update": update, "steps": model.num_timesteps,
            "real_validation_score": float(after.mean()),
            "synthetic_validation_score": float(np.mean(row["synthetic"])) if row["synthetic"] else None,
            "validation_gain": float(change.mean()), "validation_gain_se": se(change),
            "replay_gain": float(delta.mean()) if delta is not None else None,
            "replay_gain_se": se(delta) if delta is not None else None,
            "pool_generation": controller.generation, "pool_age": age, "switch_reason": reason,
        }
        if not pilot:
            record["unfinished_episodes_at_requested_switch"] = sum(e.day > 0 for e in envs) if rotate else 0
        record.update({
            "training_seconds": training_seconds, "validation_seconds": validation_seconds,
            "completed_real_episodes": int(sum(e.completed[0] for e in envs)),
            "completed_synthetic_episodes": int(sum(e.completed[1] for e in envs)),
        })
        if not pilot:
            record.update(_prelude_metrics(model, envs))
        record["approx_kl"] = float(model.logger.name_to_value.get("train/approx_kl", 0))
        if config["group"] != "R":
            assert record["completed_real_episodes"] == record["completed_synthetic_episodes"]
            if not pilot:
                assert all(a.day == b.day and a.k == b.k for a, b in zip(envs[:8], envs[8:]))
        records.append(record)
        evaluations.append(row)
        if after.mean() > best:
            best = float(after.mean())
            model.save(out / "best_model")
        if rotate:
            controller.rotate()
            age = plateau = 0
            if pilot:
                model._last_obs = vec.reset()
                model._last_episode_starts = np.ones(N_ENVS, dtype=bool)
            else:
                # Only idle slots take the new pool. Do not reset partial accounts.
                for env in envs:
                    env.rebind_idle()
                model._last_obs = _observations(envs)
        tick = time.monotonic()
        version = out / f"checkpoint_{update:03d}.zip"
        model.save(version)
        shutil.copy2(version, latest)
        record["checkpoint_seconds"] = time.monotonic() - tick
        state = {
            "update": update, "checkpoint": version.name, "controller": controller.state(),
            "envs": [e.state() for e in envs], "torch_rng": torch.get_rng_state().tolist(),
            "numpy_rng": np.random.get_state(), "python_rng": random.getstate(),
            "best": best, "pool_age": age, "plateau": plateau,
        }
        if not pilot:
            state["last_episode_starts"] = model._last_episode_starts
        write_json(out / "updates.json", records)
        pd.DataFrame(records).to_csv(out / "updates.csv", index=False)
        write_json(out / "validation_returns.json", evaluations)
        write_json(resume, state)
        before = after
        write_json(status, {**identity, "status": "running", "update": update, "steps": model.num_timesteps,
                            "best_validation_score": best, "initialization": initial, "updated_utc": now()})
        detail = (f"steps={model.num_timesteps} validation={after.mean():.6f}" if pilot else
                  f"val={after.mean():.5f} k={record['mean_completed_k']:.3f}")
        print(f'{config["name"]} update={update}/{config["updates"]} {detail} switch={reason}', flush=True)

    complete = model.num_timesteps == config["updates"] * BATCH
    if not complete and pilot:
        write_json(status, {**identity, "status": "checkpoint_ready", "steps": model.num_timesteps, "updated_utc": now()})
        return
    write_json(status, {**identity, "status": "complete" if complete else "checkpoint_ready",
                        "steps": model.num_timesteps, "best_validation_score": best,
                        "last_validation_score": float(before.mean()), "initialization": initial,
                        "wall_seconds_this_process": time.monotonic() - started, "completed_utc": now()})
