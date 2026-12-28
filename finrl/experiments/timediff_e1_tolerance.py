"""Analyst-error tolerance sweep (one forecast variable at a time): PPO C models and event test.

Conditions come from TimeDiff `scenario_tolerance.py` (predicted = actual*(1+e) for return OR
volatility, e in +/-20/40/60%, generator seed = the event's E0 seed). For each condition only
group C is trained, with the unchanged E0 multiseed worker, seeds 1..10, 74 updates
(596,736 steps, ~600k); the last checkpoint is used (no validation selection).
R and E0 C at 600k are the update-74 checkpoints of the E0 1M run (same worker, seeds, banks;
constant learning rate, so identical to a 74-update run). e=0 is that E0 C.

Event test: aligned21 (first 21 event days, all-cash start, fee 0.25%), unchanged backtest engine.
Primary rule (fixed before any test): per event x variable, linearly interpolate the 10-seed mean
of C-R over e (with e=0); the limit on each side is the first crossing of 0 moving away from e=0.
Reference threshold -1 pp. Uncertainty: seed bootstrap (2,000 resamples, whole seeds).

Commands: prepare | train | evaluate
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import numpy as np
import pandas as pd

from finrl.experiments.timediff_paths import EXPERIMENT_ROOT
from finrl.experiments import timediff_e0_multiseed as e0
from finrl.experiments import timediff_e1_analysts as e1

ROOT = e1.ROOT
GEN_ROOT = EXPERIMENT_ROOT / 'e1_tolerance/generation'
DEFAULT_OUT = EXPERIMENT_ROOT / 'e1_tolerance/ppo'
E1_BANKS = EXPERIMENT_ROOT / 'e1_analysts/ppo/banks'
E0_LONG = EXPERIMENT_ROOT / 'e0_1m/ppo'
EVENTS, BATCH, FEE = e1.EVENTS, e1.BATCH, e1.FEE
SEEDS = list(range(1, 11))
UPDATES = 74
now, sha, write_json = e1.now, e1.sha, e1.write_json


def conditions(gen_root=GEN_ROOT, trainable_only=True):
    """Non-control conditions; a condition with 0 retained paths in any split is a generation failure (not trained)."""
    f = pd.read_csv(Path(gen_root) / 'forecasts.csv')
    f = f[f.variable != 'ctl'].reset_index(drop=True)
    if trainable_only:
        ok = [all(v['retained'] > 0 for v in json.loads((Path(gen_root) / 'conditions' / fid / 'done.json').read_text())['splits'].values())
              for fid in f.forecast_id]
        f = f[ok].reset_index(drop=True)
    return f


def _market_arrays(gen_root):
    manifest = json.loads((Path(gen_root) / 'manifest.json').read_text())
    assert sha(manifest['data']) == manifest['data_sha256']
    dates, prices = e1.load_prices(manifest['data'], '2019-12-31')
    return manifest, dates, prices


def build_case_bank(banks, src_dir, fid, dates, prices):
    """Same construction as timediff_e1_analysts.build_banks (train + validation banks of one condition)."""
    info = {}
    eligible = np.flatnonzero((dates >= pd.Timestamp('2005-01-01')) & (dates <= pd.Timestamp('2017-12-31')))
    lo, hi = int(eligible[0]), int(eligible[-1])
    src = Path(src_dir) / 'train' / 'paths.npz'
    summary = json.loads((src.parent / 'summary.json').read_text())
    assert summary['status'] in e1.OK_STATUS and summary['retained'] > 0 and sha(src) == summary['artifacts_sha256']['paths.npz']
    with np.load(src, allow_pickle=False) as z:
        assert z['tickers'].tolist() == e1.TICKERS
        anchors = dates.get_indexer(pd.to_datetime(z['anchor_dates']))
        keep = (anchors - 70 >= lo) & (anchors + 21 <= hi) & (anchors >= 0)
        history = np.stack([prices[a - 70:a + 1] for a in anchors[keep]])
        stored = np.stack([z[f'history_{key}'][z['history_index'][keep]] for key in ('close', 'high', 'low')], axis=-1)
        np.testing.assert_allclose(history[:, -63:], stored, rtol=1e-12, atol=1e-12)
        np.testing.assert_array_equal(history[:, -1, :, 0], z['anchor_close'][keep])
        future = np.stack([z[key][keep] for key in ('close', 'high', 'low')], axis=-1)
        values = np.concatenate([history, future], axis=1)
        rounding = e1.k.original.price_roundoff(values)
    np.save(banks / f'{fid}_train.npy', values)
    info[f'{fid}_train'] = {'n': len(values), 'requested': summary['requested'], 'original_retained': int(len(keep)),
                            'excluded_insufficient_split_history': int((~keep).sum()), 'source_paths': str(src),
                            'source_paths_sha256': sha(src), 'sha256': sha(banks / f'{fid}_train.npy'), **rounding}
    eligible = np.flatnonzero((dates >= pd.Timestamp('2018-01-01')) & (dates <= pd.Timestamp('2019-12-31')))
    lo, hi = int(eligible[0]), int(eligible[-1])
    chunks = []
    for split in ('validation', 'test'):
        src = Path(src_dir) / split / 'paths.npz'
        summary = json.loads((src.parent / 'summary.json').read_text())
        assert summary['status'] in e1.OK_STATUS and summary['retained'] > 0 and sha(src) == summary['artifacts_sha256']['paths.npz']
        with np.load(src, allow_pickle=False) as z:
            anchors = dates.get_indexer(pd.to_datetime(z['anchor_dates']))
            assert (anchors >= 70).all() and ((anchors + 1) >= lo).all() and ((anchors + 21) <= hi).all()
            history = np.stack([prices[a - 70:a + 1] for a in anchors])
            recorded = np.stack([z[f'history_{key}'][z['history_index']] for key in ('close', 'high', 'low')], axis=-1)
            np.testing.assert_allclose(history[:, -63:], recorded, rtol=1e-12, atol=1e-12)
            chunk = np.concatenate([history, np.stack([z[key] for key in ('close', 'high', 'low')], axis=-1)], axis=1)
            e1.k.original.price_roundoff(chunk)
            chunks.append(chunk)
    np.save(banks / f'{fid}_validation.npy', np.concatenate(chunks))
    info[f'{fid}_validation'] = {'n': int(sum(len(c) for c in chunks)), 'requested': 400,
                                 'sha256': sha(banks / f'{fid}_validation.npy')}
    return info


def prepare(out, gen_root=GEN_ROOT):
    """Copy the (identical) real banks, self-check the bank builder on E0, build one bank pair per condition."""
    out = Path(out)
    banks = out / 'banks'
    banks.mkdir(parents=True, exist_ok=True)
    path = banks / 'manifest.json'
    if path.exists():
        return json.loads(path.read_text())
    gen_manifest, dates, prices = _market_arrays(gen_root)
    e1_manifest = json.loads((E1_BANKS / 'manifest.json').read_text())
    result = {'created_utc': now(), 'generation_root': str(gen_root), 'generation_manifest': gen_manifest, 'banks': {}}
    for name in ('real_train', 'real_validation'):
        shutil.copyfile(E1_BANKS / f'{name}.npy', banks / f'{name}.npy')
        assert sha(banks / f'{name}.npy') == e1_manifest['banks'][name]['sha256']
        result['banks'][name] = {**e1_manifest['banks'][name], 'copied_from': str(E1_BANKS)}
    # Builder self-check: rebuilding E0 banks from the E1-run generation must give the E1-run banks.
    check_dir = out / 'banks_selfcheck'
    check_dir.mkdir(exist_ok=True)
    selfcheck = {}
    for event in EVENTS:
        fid = f'{event}_E0_f0'
        info = build_case_bank(check_dir, e1.GEN_ROOT / 'f0' / fid, fid, dates, prices)
        for name, value in info.items():
            selfcheck[name] = value['sha256'] == e1_manifest['banks'][name]['sha256']
    assert all(selfcheck.values()), selfcheck
    shutil.rmtree(check_dir)
    result['builder_selfcheck_vs_e1_banks'] = selfcheck
    for fid in conditions(gen_root).forecast_id:
        folder = Path(gen_root) / 'conditions' / fid
        done = json.loads((folder / 'done.json').read_text())
        result['banks'].update(build_case_bank(banks, folder, fid, dates, prices))
        result.setdefault('generation', {})[fid] = done['splits']
    write_json(path, result)
    return result


def make_job(out, fid, event, seed, threads):
    folder = Path(out) / 'jobs' / f'{fid}_C_seed{seed:02d}'
    folder.mkdir(parents=True, exist_ok=True)
    config = {'name': folder.name, 'case': fid, 'case_id': EVENTS.index(event), 'group': 'C',
              'updates': UPDATES, 'repeat': 1, 'pool_size': 16, 'banks': str(Path(out) / 'banks'),
              'threads': threads, 'seed': seed, 'phase': 'main', 'k_max': 21, 'commission': FEE,
              'backend': 'BatchVecEnv', 'source_code_sha256': sha(e0.__file__),
              'shared_sources': e0.shared_sources(),
              'bank_manifest_sha256': sha(Path(out) / 'banks/manifest.json')}
    path = folder / 'job.json'
    if path.exists():
        assert json.loads(path.read_text()) == config, path
    else:
        write_json(path, config)
    return path


def train(out, gen_root, workers, threads):
    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    prepare(out, gen_root)
    cond = conditions(gen_root)
    # Nearest errors first so partial results are informative; seeds interleaved.
    cond = cond.assign(_a=cond.error_pct.abs()).sort_values(['_a', 'event_index', 'variable', 'error_pct'], kind='stable')
    jobs = [make_job(out, r.forecast_id, r.event, seed, threads) for r in cond.itertuples() for seed in SEEDS]
    write_json(out / 'plan.json', {
        'created_utc': now(), 'conditions': cond.forecast_id.tolist(), 'seeds': SEEDS, 'updates': UPDATES,
        'steps': UPDATES * BATCH, 'groups': ['C'], 'jobs_total': len(jobs),
        'worker': 'finrl.experiments.timediff_e0_multiseed.worker (unchanged)', 'worker_sha256': sha(e0.__file__), 'shared_sources': e0.shared_sources(),
        'module_sha256': sha(__file__), 'workers': workers, 'threads_per_worker': threads, 'python': sys.executable,
        'baseline': f'R and E0 C = checkpoint_{UPDATES:03d} of {E0_LONG}',
        'checkpoint_rule': f'last checkpoint (update {UPDATES}), no validation selection',
        'analysis_rule': __doc__.split('Event test:')[1].split('Commands:')[0].strip()})
    write_json(out / 'jobs.json', [str(p) for p in jobs])
    assert UPDATES * BATCH == 596_736
    e1.run_jobs(out, jobs, workers)
    write_json(out / 'training_complete.json', {'status': 'complete', 'completed_utc': now(), 'jobs': len(jobs)})


# ------------------------------------------------------------------ evaluation
def lock_selection(out):
    target = out / 'test_selection_locked.json'
    if target.exists():
        return json.loads(target.read_text())
    from stable_baselines3 import PPO
    rows = []
    for path in json.loads((out / 'jobs.json').read_text()):
        folder = Path(path).parent
        config = json.loads((folder / 'job.json').read_text())
        assert json.loads((folder / 'status.json').read_text())['status'] == 'complete', folder
        file = folder / f'checkpoint_{UPDATES:03d}.zip'
        assert PPO.load(file, device='cpu').num_timesteps == UPDATES * BATCH
        rows.append({'job': folder.name, 'seed': config['seed'], 'case': config['case'], 'group': 'C',
                     'update': UPDATES, 'path': str(file), 'sha256': sha(file)})
    long = pd.read_csv(E0_LONG / 'selected_checkpoints.csv')
    long = long[(long.selection == 'final600k') & long.group.isin(['R', 'H', 'C'])]
    assert (long['update'] == UPDATES).all()
    for r in long.itertuples():
        assert sha(r.path) == r.sha256
        rows.append({'job': r.job, 'seed': r.seed, 'case': r.case, 'group': r.group, 'update': UPDATES,
                     'path': r.path, 'sha256': r.sha256})
    pd.DataFrame(rows).to_csv(out / 'selected_checkpoints.csv', index=False)
    result = {'created_utc': now(), 'rule': f'fixed final checkpoint, update {UPDATES} ({UPDATES * BATCH} steps)',
              'rows': len(rows), 'selected_checkpoints_sha256': sha(out / 'selected_checkpoints.csv')}
    write_json(target, result)
    return result


def _evaluate_one(args):
    out, gen_root, seed, fid = args
    import torch
    from stable_baselines3 import PPO
    torch.set_num_threads(1)
    out = Path(out)
    folder = out / 'test' / f'{fid}_seed{seed:02d}'
    if (folder / 'complete.json').exists():
        return fid, seed, 'cached'
    folder.mkdir(parents=True, exist_ok=True)
    bt = e1._backtest_module()
    forecasts = pd.read_csv(Path(gen_root) / 'forecasts.csv').set_index('forecast_id')
    forecast = forecasts.loc[fid].to_dict()
    selected = pd.read_csv(out / 'selected_checkpoints.csv')
    market = bt.Market(json.loads((Path(gen_root) / 'manifest.json').read_text())['data'])
    last = int(market.dates.get_loc(pd.Timestamp(forecast['condition_end'])))
    forecast['activation_start'] = forecast['condition_start']
    forecast['activation_end_exclusive'] = market.dates[last + 1].strftime('%Y-%m-%d')
    realized = market.market_return.loc[forecast['condition_start']:forecast['condition_end']]
    assert len(realized) == 21 and abs((1 + realized).prod() - 1 - float(forecast['actual_return'])) < 1e-12
    event = forecast['event']
    if forecast['variable'] == 'ctl':  # baseline row per event: R, H, E0 C (from the 1M run)
        jobs = {'R': f'{event}_R_seed{seed:02d}', 'H': f'{event}_H_seed{seed:02d}', 'C': f'{event}_E0_f0_C_seed{seed:02d}'}
    else:
        jobs = {'C': f'{fid}_C_seed{seed:02d}'}
    records, days = [], []
    for group, job in jobs.items():
        row = selected[selected.job == job]
        assert len(row) == 1, job
        row = row.iloc[0]
        assert sha(row.path) == row.sha256
        model = PPO.load(row.path, device='cpu')
        daily = bt.run_account(market, {group: model}, forecast, group, 'aligned21')
        daily['forecast_id'], daily['seed'] = fid, seed
        days.append(daily[['forecast_id', 'seed', 'mode', 'group', 'date', 'wealth_before', 'wealth', 'end_stock_exposure', 'fee_fraction']])
        start, end = forecast['condition_start'], forecast['condition_end']
        data = daily[(daily.date >= start) & (daily.date <= end)]
        path = np.r_[float(data.wealth_before.iloc[0]), data.wealth.to_numpy()]
        log_returns = np.diff(np.log(path))
        records.append({'forecast_id': fid, 'event': event, 'variable': forecast['variable'], 'error_pct': forecast['error_pct'],
                        'seed': seed, 'mode': 'aligned21', 'period': 'first21', 'group': group, 'job': job,
                        **bt.metrics(daily, start, end), 'mean_stock_exposure': float(data.end_stock_exposure.mean()),
                        'sharpe': float(log_returns.mean() / log_returns.std(ddof=1) * np.sqrt(252)) if log_returns.std(ddof=1) > 0 else np.nan})
    pd.DataFrame(records).to_csv(folder / 'metrics.csv', index=False)
    pd.concat(days, ignore_index=True).to_csv(folder / 'daily.csv.gz', index=False)
    write_json(folder / 'complete.json', {'status': 'complete', 'completed_utc': now(),
                                           'selection_lock_sha256': sha(out / 'test_selection_locked.json')})
    return fid, seed, 'complete'


def evaluate(out, gen_root, workers):
    out = Path(out).resolve()
    assert json.loads((out / 'training_complete.json').read_text())['status'] == 'complete'
    lock_selection(out)
    forecasts = pd.read_csv(Path(gen_root) / 'forecasts.csv')
    fids = forecasts[forecasts.variable == 'ctl'].forecast_id.tolist() + conditions(gen_root).forecast_id.tolist()
    tasks = [(str(out), str(gen_root), seed, fid) for seed in SEEDS for fid in fids]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i, result in enumerate(pool.map(_evaluate_one, tasks), 1):
            print(f'[{now()}] test {i}/{len(tasks)}', *result, flush=True)
    metrics = pd.concat([pd.read_csv(out / 'test' / f'{f}_seed{s:02d}' / 'metrics.csv') for s in SEEDS for f in fids],
                        ignore_index=True)
    # Baseline rows must reproduce the E0 1M run's final600k test exactly.
    long = pd.read_csv(E0_LONG / 'test_per_seed.csv')
    long = long[(long.selection == 'final600k') & (long['mode'] == 'aligned21') & (long.period == 'first21')]
    base = metrics[metrics.variable == 'ctl'].set_index(['event', 'seed', 'group']).net_return
    if len(base):  # rounds without ctl rows reuse the first round's baseline
        ref = long.set_index(['event', 'seed', 'group']).net_return.reindex(base.index)
        check = {'rows': int(len(base)), 'max_abs_diff_vs_e0_1m_final600k': float(np.max(np.abs(base - ref)))}
        assert check['max_abs_diff_vs_e0_1m_final600k'] < 1e-12, check
    else:
        check = {'rows': 0, 'note': 'no ctl rows in this round'}
    write_json(out / 'baseline_reproduction.json', check)
    metrics.to_csv(out / 'test_per_seed.csv', index=False)
    print(f'wrote {out / "test_per_seed.csv"} ({len(metrics)} rows); baseline check {check}')


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('command', choices=['prepare', 'train', 'evaluate'])
    p.add_argument('--out', type=Path, default=DEFAULT_OUT)
    p.add_argument('--generation-root', type=Path, default=GEN_ROOT)
    p.add_argument('--workers', type=int, default=8)
    p.add_argument('--threads', type=int, default=2)
    a = p.parse_args(argv)
    if a.command == 'prepare':
        r = prepare(a.out, a.generation_root)
        print(json.dumps(r['builder_selfcheck_vs_e1_banks'], indent=1), len(r['banks']), 'banks')
    elif a.command == 'train':
        train(a.out, a.generation_root, a.workers, a.threads)
    else:
        evaluate(a.out, a.generation_root, a.workers)


if __name__ == '__main__':
    main()
