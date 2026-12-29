"""ETF10 lambda=1.0 E0 study: R/H/C/D x 3 events x PPO seeds 1..10, original E0 protocol.

banks -> D calibration (seed 0, ETF real 2018-2019 validation) -> 120 main jobs -> locked selection -> event tests.
Differences from the Dow10 study: universe; synthetic paths for train only; D parameters recalibrated on ETFs.
"""
import argparse, json
from pathlib import Path
from finrl.experiments import timediff_banks as bank, timediff_e0_multiseed as e0, timediff_e1_analysts as e1
from finrl.experiments.timediff_common import now, sha, write_json
from finrl.experiments.timediff_studies import E0_MULTISEED as STUDY

R = Path('/mnt/sda1/juliana/etf10'); GEN = R / 'lambda_1p0'; OUT = GEN / 'ppo'

def banks():
    d = OUT / 'banks'; path = d / 'manifest.json'
    if path.exists(): return json.loads(path.read_text())
    d.mkdir(parents=True, exist_ok=True)
    g = GEN / 'f0'; m = json.loads((g / 'manifest.json').read_text())
    assert m['generator_metadata']['args']['lambda_condition'] == 1.0 and m['tickers'] == bank.TICKERS and m['status'] == 'complete'
    assert sha(m['data']) == m['data_sha256'] and sha(m['checkpoint']) == m['checkpoint_sha256']
    dates, prices = bank.load_prices(m['data'], '2019-12-31')
    train, _, _ = bank.real_bank(prices, bank.split_bounds(dates, *bank.TRAIN_DATES), 1)
    val, starts, _ = bank.real_bank(prices, bank.split_bounds(dates, *bank.VALIDATION_DATES), bank.HORIZON, allow_prior_history=True)
    info = {'real_train': {'n': len(train), 'sha256': bank.save_bank(d, 'real_train', train)},
            'real_validation': {'n': len(val), 'sha256': bank.save_bank(d, 'real_validation', val), 'targets': bank.target_dates(dates, starts)}}
    for fid in STUDY.cases + ('H_historical',):
        src = g / fid / 'train/paths.npz'
        v, s, source_sha, keep, _, rounding = bank.path_bank(src, dates, prices, bank.split_bounds(dates, *bank.TRAIN_DATES), require_retained=True)
        info[f'{fid}_train'] = {'n': len(v), 'requested': s['requested'], 'excluded_insufficient_split_history': int((~keep).sum()),
                                'source_paths_sha256': source_sha, 'sha256': bank.save_bank(d, f'{fid}_train', v), **rounding}
    write_json(path, {'created_utc': now(), 'tickers': bank.TICKERS, 'generator_lambda': 1.0, 'cases': STUDY.cases, 'k_max': 21,
                      'generation': {'f0': {k: m[k] for k in ('data', 'data_sha256', 'checkpoint', 'checkpoint_sha256', 'status')}},
                      'synthetic_validation': 'none (train paths only)', 'reproduction_vs_original_banks': {}, 'banks': info})
    print({k: v['n'] for k, v in info.items()}, flush=True)

def main(workers, threads):
    banks()
    locked = e0.calibrate(OUT, workers, threads)
    print('D parameters', {k: locked[k] for k in ('environment_pool_size', 'minimum_repeats', 'maximum_repeats', 'improvement_threshold', 'regression_threshold')}, flush=True)
    adaptive = {k: locked[k] for k in ('minimum_repeats', 'maximum_repeats', 'improvement_threshold', 'regression_threshold')}
    jobs = [e0.make_job(OUT, name, case, group, STUDY.updates, pool=locked['environment_pool_size'] if group == 'D' else 16,
                        adaptive=adaptive if group == 'D' else None, seed=seed, phase='main', threads=threads)
            for name, case, group, seed in STUDY.jobs()]
    assert len(jobs) == 120
    write_json(OUT / 'jobs.json', [str(p) for p in jobs])
    e1.run_jobs(OUT, jobs, workers)
    write_json(OUT / 'training_complete.json', {'status': 'complete', 'completed_utc': now(), 'jobs': 120})
    e1.evaluate(OUT, GEN, workers, study=STUDY)

if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--workers', type=int, default=4); p.add_argument('--threads', type=int, default=2)
    p.add_argument('--banks-only', action='store_true'); a = p.parse_args()
    banks() if a.banks_only else main(a.workers, a.threads)
