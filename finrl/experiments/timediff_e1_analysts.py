"""Imperfect analysts (E1): five forecast draws x three events x PPO seeds 1..10.

Each analyst (forecast seed f0..f4) publishes, 21 trading days before the event,
a forecast of the next 21-day equal-weight return / volatility; each is drawn
uniformly within +/-20% of the realized value (TimeDiff
`scenario_generation.make_forecasts`). Event timing is not forecast. TimeDiff lambda=.5 generates
paths conditioned on that forecast; C/D train on them. E0 (exact forecast) is
retrained alongside as the in-machine reference. R/H do not depend on any
forecast and are trained once per event and seed.

Training reuses the unchanged E0 multiseed worker and its locked D parameters,
so E0 and E1 differ only in the generated condition. Checkpoints are selected
before any event test: earliest argmax of 2018-2019 real validation (may be the
initialization) and the fixed final update 32.

Event test on actual prices, from all cash, fee 0.25%:
  aligned21  one policy through the nominal first 21 trading days.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd

from finrl.experiments.timediff_paths import EXPERIMENT_ROOT
from finrl.experiments import timediff_e0_multiseed as e0
from finrl.experiments import timediff_random_k as k

ROOT = k.ROOT
GEN_ROOT = EXPERIMENT_ROOT / 'e1_analysts/generation'
DEFAULT_OUT = EXPERIMENT_ROOT / 'e1_analysts/ppo'
E0_STUDY = ROOT / 'experiments/timediff_scenario_20261117/e0_10seeds_val2018_2019_20261116'
RANDOM_K_STUDY = ROOT / 'experiments/timediff_scenario_20261117/development/random_k_20261116'
EVENTS, TICKERS, BATCH, FEE = k.EVENTS, k.TICKERS, k.BATCH, k.FEE
ANALYSTS = [0, 1, 2, 3, 4]
SEEDS = list(range(1, 11))
UPDATES = 32
E0_CASES = [f'{event}_E0_f0' for event in EVENTS]
E1_CASES = [f'{event}_E1_f{a}' for a in ANALYSTS for event in EVENTS]
CASES = E0_CASES + E1_CASES
SELECTIONS = ('best_validation', 'final32')
OK_STATUS = ('complete', 'generation_failed_insufficient_paths')
GROUPS = ['R', 'H', 'C', 'D', 'cash', 'equal_weight']
now, sha, write_json = k.now, k.sha, k.write_json


def event_of(case):
    return case.rsplit('_', 2)[0]


def analyst_of(case):
    return int(case.rsplit('_f', 1)[1])


def source_dir(gen_root, fid):
    return Path(gen_root) / ('f0' if fid == 'H_historical' else f'f{analyst_of(fid)}') / fid


def load_prices(path, last_date):
    frame = pd.read_csv(path, parse_dates=['date'])
    frame = frame[frame.date <= last_date]
    wide = {key: frame.pivot(index='date', columns='tic', values=key)[TICKERS] for key in ('close', 'high', 'low')}
    dates = wide['close'].index
    return dates, np.stack([wide[key].to_numpy() for key in ('close', 'high', 'low')], axis=-1)


def check_generation(gen_root):
    result = {}
    for a in ANALYSTS:
        manifest = json.loads((Path(gen_root) / f'f{a}' / 'manifest.json').read_text())
        # Original policy: a condition that misses its quota keeps what was retained;
        # no extra candidates, no relaxed gate, no redrawn forecast.
        assert manifest['status'] in ('complete', 'completed_with_generation_failures'), (a, manifest['status'])
        assert manifest['forecast_seed'] == a and manifest['generation_seed'] == 0
        assert manifest['generator_metadata']['args']['lambda_condition'] == .5
        assert sha(manifest['data']) == manifest['data_sha256']
        assert sha(manifest['checkpoint']) == manifest['checkpoint_sha256']
        result[f'f{a}'] = {key: manifest[key] for key in ('data', 'data_sha256', 'checkpoint', 'checkpoint_sha256', 'versions', 'status')}
        result[f'f{a}']['short_conditions'] = [{k: s[k] for k in ('forecast_id', 'split', 'retained', 'requested')}
                                              for s in manifest['summaries'] if s['status'] != 'complete']
    assert len({v['checkpoint_sha256'] for v in result.values()}) == 1
    assert len({v['data_sha256'] for v in result.values()}) == 1
    return result


def build_banks(out, gen_root=GEN_ROOT):
    """Train banks follow random_k (2005-2017, every k fits); validation banks follow E0 multiseed."""
    out = Path(out)
    banks = out / 'banks'
    banks.mkdir(parents=True, exist_ok=True)
    path = banks / 'manifest.json'
    if path.exists():
        return json.loads(path.read_text())
    generation = check_generation(gen_root)
    data = generation['f0']['data']
    dates, prices = load_prices(data, '2019-12-31')
    result = {'created_utc': now(), 'generation_root': str(gen_root), 'generation': generation,
              'cases': CASES, 'k_max': k.K_MAX, 'history_rows': k.HISTORY, 'future_rows': 21,
              'train': 'targets 2005-2017; every k in 0..21 fits inside the split (random_k rule)',
              'validation': '24 real 21-day targets 2018-2019 + 400 synthetic (2018 validation + 2019 test backgrounds)',
              'banks': {}}
    # Real train, identical construction to random_k.build_banks.
    eligible = np.flatnonzero((dates >= pd.Timestamp('2005-01-01')) & (dates <= pd.Timestamp('2017-12-31')))
    lo, hi = int(eligible[0]), int(eligible[-1])
    starts = np.arange(lo + k.HISTORY, hi - k.HORIZON + 2, 1)
    values = np.stack([prices[s - k.HISTORY:s + k.HORIZON] for s in starts])
    rounding = k.original.price_roundoff(values)
    np.save(banks / 'real_train.npy', values)
    result['banks']['real_train'] = {'n': len(values), 'sha256': sha(banks / 'real_train.npy'), **rounding}
    for fid in CASES + ['H_historical']:
        src = source_dir(gen_root, fid) / 'train' / 'paths.npz'
        summary = json.loads((src.parent / 'summary.json').read_text())
        assert summary['status'] in OK_STATUS and summary['retained'] > 0 and sha(src) == summary['artifacts_sha256']['paths.npz']
        with np.load(src, allow_pickle=False) as z:
            assert z['tickers'].tolist() == TICKERS
            anchors = dates.get_indexer(pd.to_datetime(z['anchor_dates']))
            keep = (anchors - 70 >= lo) & (anchors + 21 <= hi) & (anchors >= 0)
            history = np.stack([prices[a - 70:a + 1] for a in anchors[keep]])
            stored = np.stack([z[f'history_{key}'][z['history_index'][keep]] for key in ('close', 'high', 'low')], axis=-1)
            np.testing.assert_allclose(history[:, -63:], stored, rtol=1e-12, atol=1e-12)
            np.testing.assert_array_equal(history[:, -1, :, 0], z['anchor_close'][keep])
            future = np.stack([z[key][keep] for key in ('close', 'high', 'low')], axis=-1)
            values = np.concatenate([history, future], axis=1)
            rounding = k.original.price_roundoff(values)
            name = f'{fid}_train'
            np.save(banks / f'{name}.npy', values)
            result['banks'][name] = {'n': len(values), 'requested': summary['requested'], 'original_retained': len(keep),
                                     'excluded_insufficient_split_history': int((~keep).sum()),
                                     'source_paths': str(src), 'source_paths_sha256': sha(src),
                                     'sha256': sha(banks / f'{name}.npy'), **rounding}
    # Real validation, identical construction to e0.build_banks.
    eligible = np.flatnonzero((dates >= pd.Timestamp('2018-01-01')) & (dates <= pd.Timestamp('2019-12-31')))
    lo, hi = int(eligible[0]), int(eligible[-1])
    starts = np.arange(lo, hi - 20 + 1, 21)
    if starts[-1] + 20 < hi:
        starts = np.r_[starts, hi - 20]
    values = np.stack([prices[s - 71:s + 21] for s in starts])
    k.original.price_roundoff(values)
    np.save(banks / 'real_validation.npy', values)
    result['banks']['real_validation'] = {'n': len(values), 'sha256': sha(banks / 'real_validation.npy'),
                                          'targets': [[str(dates[s].date()), str(dates[s + 20].date())] for s in starts]}
    for fid in CASES + ['H_historical']:
        chunks = []
        for split in ('validation', 'test'):
            src = source_dir(gen_root, fid) / split / 'paths.npz'
            summary = json.loads((src.parent / 'summary.json').read_text())
            assert summary['status'] in OK_STATUS and summary['retained'] > 0 and sha(src) == summary['artifacts_sha256']['paths.npz']
            with np.load(src, allow_pickle=False) as z:
                assert z['tickers'].tolist() == TICKERS
                anchors = dates.get_indexer(pd.to_datetime(z['anchor_dates']))
                assert (anchors >= 70).all() and ((anchors + 1) >= lo).all() and ((anchors + 21) <= hi).all()
                history = np.stack([prices[a - 70:a + 1] for a in anchors])
                recorded = np.stack([z[f'history_{key}'][z['history_index']] for key in ('close', 'high', 'low')], axis=-1)
                np.testing.assert_allclose(history[:, -63:], recorded, rtol=1e-12, atol=1e-12)
                future = np.stack([z[key] for key in ('close', 'high', 'low')], axis=-1)
                chunk = np.concatenate([history, future], axis=1)
                k.original.price_roundoff(chunk)
                chunks.append(chunk)
        values = np.concatenate(chunks)
        name = f'{fid}_validation'
        np.save(banks / f'{name}.npy', values)
        result['banks'][name] = {'n': len(values), 'requested': 400, 'sha256': sha(banks / f'{name}.npy')}
    # Reproduction check against the banks of the original machine (tracked manifests).
    reference = {}
    for study in (RANDOM_K_STUDY, E0_STUDY):
        reference.update(json.loads((study / 'banks/manifest.json').read_text())['banks'])
    result['reproduction_vs_original_banks'] = {
        name: {'original': reference[name]['sha256'], 'here': info['sha256'],
               'identical': reference[name]['sha256'] == info['sha256']}
        for name, info in result['banks'].items() if name in reference}
    write_json(path, result)
    return result


def make_job(out, name, case, group, seed, adaptive=None, threads=2):
    folder = Path(out) / 'jobs' / f'{name}_seed{seed:02d}'
    folder.mkdir(parents=True, exist_ok=True)
    event = case if case in EVENTS else event_of(case)
    config = {'name': folder.name, 'case': case, 'case_id': EVENTS.index(event), 'group': group,
              'updates': UPDATES, 'repeat': 1, 'pool_size': 16, 'banks': str(Path(out) / 'banks'),
              'threads': threads, 'seed': seed, 'phase': 'main', 'k_max': 21, 'commission': FEE,
              'backend': 'BatchVecEnv', 'source_code_sha256': sha(e0.__file__),
              'shared_sources': e0.shared_sources(),
              'bank_manifest_sha256': sha(Path(out) / 'banks/manifest.json')}
    if adaptive is not None:
        config['adaptive'] = adaptive
    path = folder / 'job.json'
    if path.exists():
        assert json.loads(path.read_text()) == config, path
    else:
        write_json(path, config)
    return path


def job_name(case, group):
    return f'{event_of(case)}_{group}' if group in ('R', 'H') else f'{case}_{group}'


def plan_jobs(out, threads):
    locked = json.loads((E0_STUDY / 'D_parameters_locked.json').read_text())
    adaptive = {key: locked[key] for key in ['minimum_repeats', 'maximum_repeats', 'improvement_threshold', 'regression_threshold']}
    jobs = []
    for seed in SEEDS:
        for event in EVENTS:
            for group in ('R', 'H'):
                jobs.append(make_job(out, f'{event}_{group}', event, group, seed, threads=threads))
        for case in CASES:
            jobs.append(make_job(out, f'{case}_C', case, 'C', seed, threads=threads))
            jobs.append(make_job(out, f'{case}_D', case, 'D', seed, adaptive=adaptive, threads=threads))
    assert len(jobs) == len(SEEDS) * (2 * len(EVENTS) + 2 * len(CASES))
    return jobs, locked


def run_jobs(out, jobs, workers):
    def one(path):
        status = path.parent / 'status.json'
        if status.exists() and json.loads(status.read_text())['status'] == 'complete':
            return path.parent.name, 'cached'
        threads = str(json.loads(path.read_text())['threads'])
        env = {**os.environ, 'OMP_NUM_THREADS': threads, 'MKL_NUM_THREADS': threads,
               'OPENBLAS_NUM_THREADS': '1', 'NUMEXPR_NUM_THREADS': '1', 'PYTHONPATH': str(ROOT)}
        cmd = ['nice', '-n', '5', sys.executable, '-u', '-m', 'finrl.experiments.timediff_e0_multiseed',
               'worker', '--job', str(path)]
        with (path.parent / 'training.log').open('a') as handle:
            subprocess.run(cmd, cwd=ROOT, env=env, stdout=handle, stderr=subprocess.STDOUT, check=True)
        return path.parent.name, 'complete'
    done = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(one, path) for path in jobs]
        for future in as_completed(futures):
            done += 1
            print(f'[{now()}] {done}/{len(jobs)}', *future.result(), flush=True)


def train(out, gen_root, workers, threads, only_seeds=None):
    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    manifest = build_banks(out, gen_root)
    jobs, locked = plan_jobs(out, threads)
    if only_seeds:
        jobs = [p for p in jobs if json.loads(p.read_text())['seed'] in only_seeds]
    plan = {'created_utc': now(), 'cases': CASES, 'analysts': ANALYSTS, 'seeds': SEEDS, 'updates': UPDATES,
            'jobs_total': len(SEEDS) * (2 * len(EVENTS) + 2 * len(CASES)),
            'worker': 'finrl.experiments.timediff_e0_multiseed.worker (unchanged)',
            'worker_sha256': sha(e0.__file__), 'shared_sources': e0.shared_sources(), 'module_sha256': sha(__file__),
            'D_parameters': 'locked E0 multiseed seed-0 calibration, reused without recalibration',
            'D_parameters_sha256': sha(E0_STUDY / 'D_parameters_locked.json'),
            'workers': workers, 'threads_per_worker': threads, 'python': sys.executable,
            'bank_reproduction': {n: v['identical'] for n, v in manifest['reproduction_vs_original_banks'].items()}}
    write_json(out / 'plan.json', plan)
    write_json(out / 'jobs.json', [str(p) for p in jobs])
    run_jobs(out, jobs, workers)
    if not only_seeds:
        write_json(out / 'training_complete.json', {'status': 'complete', 'completed_utc': now(), 'jobs': len(jobs)})


# ------------------------------------------------------------------ evaluation
def _backtest_module():
    spec = importlib.util.spec_from_file_location('timediff_real_event_backtest', ROOT / 'scripts/backtest_timediff_real_events.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def lock_selection(out):
    """Fix both checkpoint rules for every model before any event price is evaluated."""
    target = out / 'test_selection_locked.json'
    if target.exists():
        return json.loads(target.read_text())
    from stable_baselines3 import PPO
    rows = []
    for path in json.loads((out / 'jobs.json').read_text()):
        folder = Path(path).parent
        config = json.loads((folder / 'job.json').read_text())
        assert json.loads((folder / 'status.json').read_text())['status'] == 'complete', folder
        scores = [float(np.mean(r['real'])) for r in json.loads((folder / 'validation_returns.json').read_text())]
        assert len(scores) == UPDATES + 1
        best = int(np.argmax(scores))
        chosen = folder / ('initial_model.zip' if best == 0 else f'checkpoint_{best:03d}.zip')
        assert PPO.load(chosen, device='cpu').num_timesteps == best * BATCH
        for selection, update, file in (('best_validation', best, chosen), ('final32', UPDATES, folder / f'checkpoint_{UPDATES:03d}.zip')):
            rows.append({'job': folder.name, 'seed': config['seed'], 'case': config['case'], 'group': config['group'],
                         'selection': selection, 'update': update, 'path': str(file), 'sha256': sha(file),
                         'validation_score': scores[update], 'initialization_selected': update == 0})
    pd.DataFrame(rows).to_csv(out / 'selected_checkpoints.csv', index=False)
    result = {'created_utc': now(), 'rule': 'earliest argmax of 2018-2019 real validation mean (initialization allowed); final32',
              'rows': len(rows), 'selected_checkpoints_sha256': sha(out / 'selected_checkpoints.csv')}
    write_json(target, result)
    return result


def _evaluate_one(args):
    out, gen_root, seed, case = args
    import torch
    from stable_baselines3 import PPO
    torch.set_num_threads(1)
    folder = Path(out) / 'test' / f'{case}_seed{seed:02d}'
    if (folder / 'complete.json').exists():
        return case, seed, 'cached'
    folder.mkdir(parents=True, exist_ok=True)
    bt = _backtest_module()
    forecast = pd.read_csv(Path(gen_root) / f'f{analyst_of(case)}' / 'forecasts.csv').set_index('forecast_id').loc[case].to_dict()
    selected = pd.read_csv(Path(out) / 'selected_checkpoints.csv')
    market = bt.Market(json.loads((Path(out) / 'banks/manifest.json').read_text())['generation']['f0']['data'])
    # No timing forecast: the (frozen E0) engine's schedule flag spans the nominal 21-day window.
    last = int(market.dates.get_loc(pd.Timestamp(forecast['condition_end'])))
    forecast['activation_start'] = forecast['condition_start']
    forecast['activation_end_exclusive'] = market.dates[last + 1].strftime('%Y-%m-%d')
    realized = market.market_return.loc[forecast['condition_start']:forecast['condition_end']]
    assert len(realized) == 21 and abs((1 + realized).prod() - 1 - float(forecast['actual_return'])) < 1e-12
    records, days = [], []
    for selection in SELECTIONS:
        models = {}
        for group in ('R', 'H', 'C', 'D'):
            row = selected[(selected.job == f'{job_name(case, group)}_seed{seed:02d}') & (selected.selection == selection)]
            assert len(row) == 1
            row = row.iloc[0]
            assert sha(row.path) == row.sha256
            models[group] = PPO.load(row.path, device='cpu')
        for mode in ('aligned21',):
            for group in GROUPS:
                daily = bt.run_account(market, models, forecast, group, mode)
                daily['case'], daily['seed'], daily['selection'] = case, seed, selection
                days.append(daily[['case', 'seed', 'selection', 'mode', 'group', 'date', 'active_policy',
                                   'case_schedule_active', 'wealth_before', 'wealth', 'end_stock_exposure', 'fee_fraction']])
                periods = {'first21': (forecast['condition_start'], forecast['condition_end'])}
                for period, (start, end) in periods.items():
                    data = daily[(daily.date >= start) & (daily.date <= end)]
                    path = np.r_[float(data.wealth_before.iloc[0]), data.wealth.to_numpy()]
                    log_returns = np.diff(np.log(path))
                    records.append({'case': case, 'event': forecast['event'], 'setting': forecast['setting'],
                                    'analyst': analyst_of(case), 'seed': seed, 'selection': selection, 'mode': mode,
                                    'period': period, 'group': group, **bt.metrics(daily, start, end),
                                    'sharpe': float(log_returns.mean() / log_returns.std(ddof=1) * np.sqrt(252))
                                    if log_returns.std(ddof=1) > 0 else np.nan})
    pd.DataFrame(records).to_csv(folder / 'metrics.csv', index=False)
    pd.concat(days, ignore_index=True).to_csv(folder / 'daily.csv.gz', index=False)
    write_json(folder / 'complete.json', {'status': 'complete', 'completed_utc': now(),
                                           'selection_lock_sha256': sha(Path(out) / 'test_selection_locked.json')})
    return case, seed, 'complete'


def evaluate(out, gen_root, workers):
    out = Path(out).resolve()
    assert json.loads((out / 'training_complete.json').read_text())['status'] == 'complete'
    lock_selection(out)
    tasks = [(str(out), str(gen_root), seed, case) for seed in SEEDS for case in CASES]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i, result in enumerate(pool.map(_evaluate_one, tasks), 1):
            print(f'[{now()}] test {i}/{len(tasks)}', *result, flush=True)
    metrics = pd.concat([pd.read_csv(out / 'test' / f'{c}_seed{s:02d}' / 'metrics.csv') for s in SEEDS for c in CASES],
                        ignore_index=True)
    metrics.to_csv(out / 'test_per_seed.csv', index=False)
    print(f'wrote {out / "test_per_seed.csv"} ({len(metrics)} rows)')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest='command', required=True)
    for name in ('prepare', 'train', 'evaluate'):
        a = sub.add_parser(name)
        a.add_argument('--out', type=Path, default=DEFAULT_OUT)
        a.add_argument('--generation-root', type=Path, default=GEN_ROOT)
        a.add_argument('--workers', type=int, default=6)
        a.add_argument('--threads', type=int, default=2)
        a.add_argument('--seeds', type=int, nargs='*')
    args = parser.parse_args()
    if args.command == 'prepare':
        manifest = build_banks(args.out, args.generation_root)
        print(json.dumps(manifest['reproduction_vs_original_banks'], indent=1))
    elif args.command == 'train':
        train(args.out, args.generation_root, args.workers, args.threads, args.seeds)
    else:
        evaluate(args.out, args.generation_root, args.workers)
