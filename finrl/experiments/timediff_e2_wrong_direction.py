"""Wrong-direction analysts (E2): the five E1 analysts with the return sign reversed.

Each E2 forecast is the matching E1 draw (same volatility)
with predicted_return -> -predicted_return, e.g. "crash" becomes "+17-20% rally".
TimeDiff (lambda=.5) generates paths for it with the same generator seeds and
backgrounds as the matching E1 condition (common random numbers), so E2 - E1
isolates the direction error.

Only C and D depend on the forecast. R and H models, checkpoint choices and the
E0/E1 results are reused from the finished E1 run (same seeds, same worker, same
banks construction), so every E2 model is paired by seed with R/H/C(E0)/C(E1).
Everything else (worker, locked D parameters, selection rules, event tests) is
the E1 module unchanged.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from finrl.experiments.timediff_paths import EXPERIMENT_ROOT
from finrl.experiments import timediff_e1_analysts as e1

GEN_ROOT = EXPERIMENT_ROOT / 'e2_wrong_direction/generation'
DEFAULT_OUT = EXPERIMENT_ROOT / 'e2_wrong_direction/ppo'
E1_OUT = EXPERIMENT_ROOT / 'e1_analysts/ppo'
E2_CASES = [f'{event}_E2_f{a}' for a in e1.ANALYSTS for event in e1.EVENTS]


def configure(e1_out):
    """Point the E1 module at the E2 cases. H banks come from the E1 run's f0 H_historical."""
    e1.CASES = E2_CASES
    e1_gen = Path(json.loads((Path(e1_out) / 'banks/manifest.json').read_text())['generation_root'])
    original = e1.source_dir

    def source_dir(gen_root, fid):
        return e1_gen / 'f0' / fid if fid == 'H_historical' else original(gen_root, fid)
    e1.source_dir = source_dir


def check_e2_generation(gen_root, e1_out):
    e1_banks = json.loads((Path(e1_out) / 'banks/manifest.json').read_text())
    e1_manifest, e1_gen = e1_banks['generation']['f0'], Path(e1_banks['generation_root'])
    for a in e1.ANALYSTS:
        manifest = json.loads((Path(gen_root) / f'f{a}' / 'manifest.json').read_text())
        assert manifest['settings'] == ['E2'], manifest.get('settings')
        assert manifest['checkpoint_sha256'] == e1_manifest['checkpoint_sha256']
        assert manifest['data_sha256'] == e1_manifest['data_sha256']
        f2 = pd.read_csv(Path(gen_root) / f'f{a}' / 'forecasts.csv').set_index('event')
        f1 = pd.read_csv(e1_gen / f'f{a}' / 'forecasts.csv')
        f1 = f1[f1.setting == 'E1'].set_index('event')
        for event in e1.EVENTS:
            assert np.isclose(f2.loc[event, 'predicted_return'], -f1.loc[event, 'predicted_return'], rtol=0, atol=1e-15)
            assert f2.loc[event, 'predicted_volatility'] == f1.loc[event, 'predicted_volatility']
            assert bool(f2.loc[event, 'return_direction_wrong'])


def plan_jobs(out, threads):
    locked = json.loads((e1.E0_STUDY / 'D_parameters_locked.json').read_text())
    adaptive = {key: locked[key] for key in ['minimum_repeats', 'maximum_repeats', 'improvement_threshold', 'regression_threshold']}
    jobs = []
    for seed in e1.SEEDS:
        for case in E2_CASES:
            jobs.append(e1.make_job(out, f'{case}_C', case, 'C', seed, threads=threads))
            jobs.append(e1.make_job(out, f'{case}_D', case, 'D', seed, adaptive=adaptive, threads=threads))
    assert len(jobs) == len(e1.SEEDS) * 2 * len(E2_CASES)
    return jobs


def train(out, gen_root, e1_out, workers, threads):
    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    check_e2_generation(gen_root, e1_out)
    manifest = e1.build_banks(out, gen_root)
    # Shared banks must be byte-identical to the E1 run's (R/H/E0/E1 reuse assumes it).
    e1_banks = json.loads((Path(e1_out) / 'banks/manifest.json').read_text())['banks']
    for name in ('real_train', 'real_validation', 'H_historical_train', 'H_historical_validation'):
        assert manifest['banks'][name]['sha256'] == e1_banks[name]['sha256'], name
    jobs = plan_jobs(out, threads)
    e1.write_json(out / 'plan.json', {
        'created_utc': e1.now(), 'cases': E2_CASES, 'seeds': e1.SEEDS, 'updates': e1.UPDATES,
        'jobs_total': len(jobs), 'groups_trained': ['C', 'D'],
        'reused_from_e1': {'out': str(e1_out), 'groups': ['R', 'H'], 'shared_banks_identical': True},
        'shared_sources': e1.e0.shared_sources(),
        'worker_sha256': e1.sha(e1.e0.__file__), 'module_sha256': e1.sha(__file__), 'e1_module_sha256': e1.sha(e1.__file__),
        'D_parameters_sha256': e1.sha(e1.E0_STUDY / 'D_parameters_locked.json'),
        'workers': workers, 'threads_per_worker': threads, 'python': sys.executable})
    e1.write_json(out / 'jobs.json', [str(p) for p in jobs])
    e1.run_jobs(out, jobs, workers)
    e1.write_json(out / 'training_complete.json', {'status': 'complete', 'completed_utc': e1.now(), 'jobs': len(jobs)})


def lock_selection(out, e1_out):
    """Same rules as E1 for the new C/D jobs; R/H rows copied from the E1 lock (already fixed before any test)."""
    out = Path(out)
    if (out / 'test_selection_locked.json').exists():
        return
    e1.lock_selection(out)  # writes rows for this run's C/D jobs
    own = pd.read_csv(out / 'selected_checkpoints.csv')
    reused = pd.read_csv(Path(e1_out) / 'selected_checkpoints.csv')
    reused = reused[reused.group.isin(['R', 'H'])]
    assert len(reused) == len(e1.SEEDS) * len(e1.EVENTS) * 2 * len(e1.SELECTIONS)
    pd.concat([own, reused], ignore_index=True).to_csv(out / 'selected_checkpoints.csv', index=False)
    lock = json.loads((out / 'test_selection_locked.json').read_text())
    lock.update({'selected_checkpoints_sha256': e1.sha(out / 'selected_checkpoints.csv'),
                 'R_H_rows_from': str(Path(e1_out) / 'selected_checkpoints.csv'),
                 'R_H_source_sha256': e1.sha(Path(e1_out) / 'selected_checkpoints.csv')})
    e1.write_json(out / 'test_selection_locked.json', lock)


def evaluate(out, gen_root, e1_out, workers):
    out = Path(out).resolve()
    lock_selection(out, e1_out)
    e1.evaluate(out, gen_root, workers)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('command', choices=['train', 'evaluate'])
    p.add_argument('--out', type=Path, default=DEFAULT_OUT)
    p.add_argument('--generation-root', type=Path, default=GEN_ROOT)
    p.add_argument('--e1-out', type=Path, default=E1_OUT)
    p.add_argument('--workers', type=int, default=7)
    p.add_argument('--threads', type=int, default=2)
    a = p.parse_args(argv)
    configure(a.e1_out)
    if a.command == 'train':
        train(a.out, a.generation_root, a.e1_out, a.workers, a.threads)
    else:
        evaluate(a.out, a.generation_root, a.e1_out, a.workers)


if __name__ == '__main__':
    main()
