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

from finrl.experiments import timediff_banks as bank
from finrl.experiments.timediff_studies import E2_DIRECTION
from finrl.experiments.timediff_paths import EXPERIMENT_ROOT
from finrl.experiments import timediff_e1_analysts as e1

GEN_ROOT = EXPERIMENT_ROOT / 'e2_wrong_direction/generation'
DEFAULT_OUT = EXPERIMENT_ROOT / 'e2_wrong_direction/ppo'
E1_OUT = EXPERIMENT_ROOT / 'e1_analysts/ppo'
E2_CASES = E2_DIRECTION.cases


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
    jobs, _ = e1.plan_jobs(out, threads, study=E2_DIRECTION)
    return jobs


def train(out, gen_root, e1_out, workers, threads):
    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    check_e2_generation(gen_root, e1_out)
    history_root = Path(json.loads((Path(e1_out) / 'banks/manifest.json').read_text())['generation_root'])
    manifest = e1.build_banks(out, gen_root, study=E2_DIRECTION,
                              historical_source=e1.source_dir(history_root, 'H_historical'))
    # Shared banks must be byte-identical to the E1 run's (R/H/E0/E1 reuse assumes it).
    e1_banks = json.loads((Path(e1_out) / 'banks/manifest.json').read_text())['banks']
    for name in ('real_train', 'real_validation', 'H_historical_train', 'H_historical_validation'):
        assert manifest['banks'][name]['sha256'] == e1_banks[name]['sha256'], name
    jobs = plan_jobs(out, threads)
    e1.write_json(out / 'plan.json', {
        'created_utc': e1.now(), 'cases': E2_CASES, 'seeds': E2_DIRECTION.seeds, 'updates': E2_DIRECTION.updates,
        'bank_builder_sha256': e1.sha(bank.__file__),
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
    return e1.lock_selection(Path(out), study=E2_DIRECTION, reuse_from=e1_out)


def evaluate(out, gen_root, e1_out, workers):
    return e1.evaluate(out, gen_root, workers, study=E2_DIRECTION, reuse_from=e1_out)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('command', choices=['train', 'evaluate'])
    p.add_argument('--out', type=Path, default=DEFAULT_OUT)
    p.add_argument('--generation-root', type=Path, default=GEN_ROOT)
    p.add_argument('--e1-out', type=Path, default=E1_OUT)
    p.add_argument('--workers', type=int, default=7)
    p.add_argument('--threads', type=int, default=2)
    a = p.parse_args(argv)
    if a.command == 'train':
        train(a.out, a.generation_root, a.e1_out, a.workers, a.threads)
    else:
        evaluate(a.out, a.generation_root, a.e1_out, a.workers)


if __name__ == '__main__':
    main()
