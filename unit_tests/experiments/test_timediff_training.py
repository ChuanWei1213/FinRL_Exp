"""Regression coverage for the three public TimeDiff training entry points."""
import json

import pytest

from finrl.experiments import timediff_e0_multiseed as multi
from finrl.experiments import timediff_random_k as random_k
from finrl.experiments import timediff_scenario_pilot as pilot
from finrl.experiments.timediff_common import save_plan, sha, shared_sources, write_json
from finrl.experiments.timediff_ppo import pool_decision


@pytest.mark.parametrize("age,plateau,gain,expected", [
    (1, 0, -2, ("continue", 1)),  # minimum repeat count
    (2, 1, .1, ("plateau", 2)),
    (2, 0, -.5, ("continue", 1)),  # regression test is strict
    (4, 1, -.6, ("validation_regression", 2)),
    (4, 1, 0, ("plateau", 2)),
    (4, 1, .2, ("maximum_repeats", 0)),
])
def test_adaptive_switch_precedence(age, plateau, gain, expected):
    thresholds = dict(minimum_repeats=2, maximum_repeats=4,
                      improvement_threshold=.1, regression_threshold=.5)
    assert pool_decision({"group": "D", "adaptive": thresholds}, age, plateau, gain) == expected


def test_fixed_repeat_only_rotates_group_d():
    for group in "RHC":
        assert pool_decision({"group": group}, 2, 0, -1) == ("continue", 0)
    config = {"group": "D", "repeat": 2}
    assert pool_decision(config, 1, 0, -1) == ("continue", 0)
    assert pool_decision(config, 2, 0, 1) == ("fixed_repeat_limit", 0)


@pytest.mark.parametrize("module", [pilot, random_k, multi])
@pytest.mark.parametrize("overfit", [False, True])
def test_calibration_keeps_paired_selection_and_job_contract(tmp_path, monkeypatch, module, overfit):
    case = module.CASES[0]
    monkeypatch.setattr(module, "CASES", [case])
    write_json(tmp_path / "banks/manifest.json", {})
    batches = []

    def scores(folder, values):
        # Distractors outside updates 5..8 must not influence the paired score.
        write_json(folder / "validation_returns.json", [
            {"update": i, "real": values if 5 <= i <= 8 else [99, 99]} for i in range(10)
        ])

    def fake_run(out, jobs, workers, stage):
        batches.append(len(jobs))
        assert workers == 3
        for path in jobs:
            cfg = json.loads(path.read_text())
            assert cfg["shared_sources"] == shared_sources()
            assert cfg["seed"] == 0
            if module is multi:
                assert cfg["threads"] == 4
            if cfg["group"] == "C":
                scores(path.parent, [0, 0])
                continue
            if "adaptive" in cfg:
                assert cfg["updates"] == 32
                assert cfg["adaptive"]["minimum_repeats"] == 2
                assert cfg["pool_size"] == (32 if overfit else 16)
                continue
            assert cfg["updates"] == 8
            # Repeat 4 wins, but 2 is within one paired SE. Same rule for 64 vs 32.
            pool = cfg["pool_size"]
            if pool == 16:
                values = {1: [0, 0], 2: [2, 0], 4: [2, 2], 8: [0, 0]}[cfg["repeat"]]
            else:
                assert cfg["repeat"] == 4
                values = [6, 4] if pool == 32 else [6, 6]
            scores(path.parent, values)
            write_json(path.parent / "updates.json", [{
                "validation_gain_se": .25 if pool == 16 else 100,
                "validation_gain": -.3 if overfit else -.25,
                "replay_gain": 2, "replay_gain_se": 1,
            }])

    monkeypatch.setattr(module, "run_jobs", fake_run)
    grid = [4, 2] if overfit else [4]
    if module is multi:
        settings = module.calibrate(tmp_path, 3, 4)
        assert settings["locked_before_main_seeds"]
        assert module.calibrate(tmp_path, 3, 4) == settings
        assert batches == [1] + grid
    else:
        scores(tmp_path / "jobs" / f"{case}_C", [0, 0])
        settings = module.calibration(tmp_path, 3)
        assert not settings["formal_parameters_locked"]
        assert batches == grid + [1]
    assert settings["larger_pool_triggered"] is overfit
    assert settings["minimum_repeats"] == 2
    assert settings["maximum_repeats"] == settings["best_fixed_repeat"] == 4
    assert settings["environment_pool_size"] == (32 if overfit else 16)
    assert settings["best_raw_pool"] == (64 if overfit else 16)
    assert settings["improvement_threshold"] == settings["regression_threshold"] == .25
    evidence = json.loads((tmp_path / "D_calibration_evidence.json").read_text())
    assert len(evidence) == sum(grid)
    assert evidence[1]["target_differences" if module is multi else "episode_differences"] == [2, 0]


def test_shared_sources_are_snapshotted_and_checked_before_resume(tmp_path):
    plan = {"code_sha256": sha(pilot.__file__), "shared_sources": shared_sources()}
    save_plan(tmp_path, plan, pilot.__file__)
    for name, expected in plan["shared_sources"].items():
        assert sha(tmp_path / "source_snapshot/finrl/experiments" / name) == expected
    stale = {**plan, "shared_sources": {"timediff_ppo.py": "stale"}}
    with pytest.raises(RuntimeError, match="code changed"):
        save_plan(tmp_path, stale, pilot.__file__)
    assert json.loads((tmp_path / "plan.json").read_text()) == plan
    job = tmp_path / "job.json"
    write_json(job, stale)
    with pytest.raises(RuntimeError, match="sources changed"):
        pilot.worker(job)
