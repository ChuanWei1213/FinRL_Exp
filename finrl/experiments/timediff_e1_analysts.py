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
import io
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd

from finrl.experiments import timediff_banks as bank
from finrl.experiments.timediff_banks import OK_STATUS, load_prices
from finrl.experiments.timediff_studies import E0_CASES, E1_CASES, E1_ANALYSTS, ANALYSTS
from finrl.experiments.timediff_paths import EXPERIMENT_ROOT
from finrl.experiments import timediff_e0_multiseed as e0
from finrl.experiments import timediff_random_k as k

ROOT = k.ROOT
GEN_ROOT = EXPERIMENT_ROOT / 'e1_analysts/generation'
DEFAULT_OUT = EXPERIMENT_ROOT / 'e1_analysts/ppo'
E0_STUDY = ROOT / 'experiments/timediff_scenario_20261117/e0_10seeds_val2018_2019_20261116'
RANDOM_K_STUDY = ROOT / 'experiments/timediff_scenario_20261117/development/random_k_20261116'
EVENTS, TICKERS, BATCH, FEE = k.EVENTS, k.TICKERS, k.BATCH, k.FEE
CASES = E1_ANALYSTS.cases
SEEDS = E1_ANALYSTS.seeds
UPDATES = E1_ANALYSTS.updates
SELECTIONS = tuple(name for name, _ in E1_ANALYSTS.selections)
GROUPS = ['R', 'H', 'C', 'D', 'cash', 'equal_weight']
now, sha, write_json = k.now, k.sha, k.write_json


def event_of(case):
    return case.rsplit('_', 2)[0]


def analyst_of(case):
    return int(case.rsplit('_f', 1)[1])


def source_dir(gen_root, fid):
    return Path(gen_root) / ('f0' if fid == 'H_historical' else f'f{analyst_of(fid)}') / fid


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


def build_banks(out, gen_root=GEN_ROOT, *, study=E1_ANALYSTS, historical_source=None):
    """Train banks follow random_k (2005-2017, every k fits); validation banks follow E0 multiseed."""
    out = Path(out)
    banks = out / 'banks'
    banks.mkdir(parents=True, exist_ok=True)
    path = banks / 'manifest.json'
    if path.exists():
        cached = json.loads(path.read_text())
        if tuple(cached['cases']) != study.cases:
            raise ValueError(f'Bank cases differ from the study configuration in {path}')
        return cached
    generation = check_generation(gen_root)
    data = generation['f0']['data']
    dates, prices = load_prices(data, '2019-12-31')
    result = {'created_utc': now(), 'generation_root': str(gen_root), 'generation': generation,
              'cases': study.cases, 'k_max': k.K_MAX, 'history_rows': k.HISTORY, 'future_rows': 21,
              'train': 'targets 2005-2017; every k in 0..21 fits inside the split (random_k rule)',
              'validation': '24 real 21-day targets 2018-2019 + 400 synthetic (2018 validation + 2019 test backgrounds)',
              'banks': {}}
    values, _, rounding = bank.real_bank(prices, bank.split_bounds(dates, *bank.TRAIN_DATES), 1)
    result['banks']['real_train'] = {'n': len(values), 'sha256': bank.save_bank(banks, 'real_train', values),
                                     **rounding}
    values, starts, _ = bank.real_bank(
        prices, bank.split_bounds(dates, *bank.VALIDATION_DATES), bank.HORIZON, allow_prior_history=True)
    result['banks']['real_validation'] = {
        'n': len(values), 'sha256': bank.save_bank(banks, 'real_validation', values),
        'targets': bank.target_dates(dates, starts),
    }
    for fid in study.cases:
        result['banks'].update(bank.build_case_bank(banks, source_dir(gen_root, fid), fid, dates, prices))
    history = source_dir(gen_root, 'H_historical') if historical_source is None else historical_source
    result['banks'].update(bank.build_case_bank(banks, history, 'H_historical', dates, prices))
    # Reproduction check against the banks of the original machine (tracked manifests).
    reference = {}
    for reference_study in (RANDOM_K_STUDY, E0_STUDY):
        reference.update(json.loads((reference_study / 'banks/manifest.json').read_text())['banks'])
    result['reproduction_vs_original_banks'] = {
        name: {'original': reference[name]['sha256'], 'here': info['sha256'],
               'identical': reference[name]['sha256'] == info['sha256']}
        for name, info in result['banks'].items() if name in reference}
    write_json(path, result)
    return result


def make_job(out, name, case, group, seed, adaptive=None, threads=2, *, updates=UPDATES):
    return e0.make_job(out, name, case, group, updates, adaptive=adaptive,
                       seed=seed, phase='main', threads=threads)


def job_name(case, group):
    return f'{event_of(case)}_{group}' if group in ('R', 'H') else f'{case}_{group}'


def plan_jobs(out, threads, *, study=E1_ANALYSTS):
    locked = json.loads((E0_STUDY / 'D_parameters_locked.json').read_text())
    adaptive = {key: locked[key] for key in ('minimum_repeats', 'maximum_repeats',
                                             'improvement_threshold', 'regression_threshold')}
    jobs = [make_job(out, name, case, group, seed, adaptive if group == 'D' else None,
                     threads, updates=study.updates)
            for name, case, group, seed in study.jobs()]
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


def train(out, gen_root, workers, threads, only_seeds=None, *, study=E1_ANALYSTS):
    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    manifest = build_banks(out, gen_root, study=study)
    jobs, _ = plan_jobs(out, threads, study=study)
    jobs_total = len(jobs)
    if only_seeds:
        jobs = [p for p in jobs if json.loads(p.read_text())['seed'] in only_seeds]
    plan = {'created_utc': now(), 'cases': study.cases, 'analysts': ANALYSTS, 'seeds': study.seeds, 'updates': study.updates,
            'jobs_total': jobs_total, 'bank_builder_sha256': sha(bank.__file__),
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


def lock_selection(out, *, study=E1_ANALYSTS, reuse_from=None):
    """Lock selected checkpoints and any reused R/H rows before event evaluation."""
    target = out / 'test_selection_locked.json'
    if target.exists():
        return json.loads(target.read_text())
    from stable_baselines3 import PPO

    rows = []
    choose_best = any(update is None for _, update in study.selections)
    for path in json.loads((out / 'jobs.json').read_text()):
        folder = Path(path).parent
        config = json.loads((folder / 'job.json').read_text())
        assert json.loads((folder / 'status.json').read_text())['status'] == 'complete', folder
        validation = json.loads((folder / 'validation_returns.json').read_text())
        if choose_best:
            scores = [float(np.mean(row['real'])) for row in validation]
            best = int(np.argmax(scores))
        else:
            scores = [float(sum(row['real']) / len(row['real'])) for row in validation]
        assert len(scores) == study.updates + 1
        for selection, fixed_update in study.selections:
            update = best if fixed_update is None else fixed_update
            file = folder / (f'checkpoint_{update:03d}.zip' if update else 'initial_model.zip')
            if fixed_update is None or not choose_best:
                assert PPO.load(file, device='cpu').num_timesteps == update * BATCH
            row = {'job': folder.name, 'seed': config['seed'], 'case': config['case'], 'group': config['group'],
                   'selection': selection, 'update': update}
            if not choose_best:
                row['steps'] = update * BATCH
            row.update({'path': str(file), 'sha256': sha(file), 'validation_score': scores[update],
                        'initialization_selected': update == 0})
            rows.append(row)
    selected = pd.DataFrame(rows)
    result = {'created_utc': now(), 'rule': study.selection_rule, 'rows': len(rows)}
    if reuse_from is not None:
        reused_path = Path(reuse_from) / 'selected_checkpoints.csv'
        reused = pd.read_csv(reused_path)
        reused = reused[reused.group.isin(('R', 'H'))]
        assert len(reused) == len(study.seeds) * len(EVENTS) * 2 * len(study.selections)
        # Keep E2's original CSV round-trip before appending E1 rows.
        selected = pd.concat([pd.read_csv(io.StringIO(selected.to_csv(index=False))), reused], ignore_index=True)
        result.update({'R_H_rows_from': str(reused_path), 'R_H_source_sha256': sha(reused_path)})
    csv = out / 'selected_checkpoints.csv'
    selected.to_csv(csv, index=False)
    result['selected_checkpoints_sha256'] = sha(csv)
    write_json(target, result)
    return result


def _evaluate_one(args):
    out, gen_root, seed, case, selections = args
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
    for selection in selections:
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


def evaluate(out, gen_root, workers, *, study=E1_ANALYSTS, reuse_from=None):
    out = Path(out).resolve()
    assert json.loads((out / 'training_complete.json').read_text())['status'] == 'complete'
    lock_selection(out, study=study, reuse_from=reuse_from)
    selections = tuple(name for name, _ in study.selections)
    tasks = [(str(out), str(gen_root), seed, case, selections) for seed in study.seeds for case in study.cases]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i, result in enumerate(pool.map(_evaluate_one, tasks), 1):
            print(f'[{now()}] test {i}/{len(tasks)}', *result, flush=True)
    metrics = pd.concat([pd.read_csv(out / 'test' / f'{c}_seed{s:02d}' / 'metrics.csv') for s in study.seeds for c in study.cases],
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
