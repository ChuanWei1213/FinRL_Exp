"""Build the E0 banks from lambda=1.0 paths; training/evaluation then reuse the unchanged E1/E0 code.

Everything except the generated paths is the original E0 setup: train targets 2005-2017, validation
targets 2018-2019, test = first 21 days of each event, 32 updates, seeds 1..10, groups R/H/C/D.
"""
import argparse
import json
from pathlib import Path

from finrl.experiments import timediff_banks as bank
from finrl.experiments import timediff_e1_analysts as e1
from finrl.experiments.timediff_common import now, sha, write_json
from finrl.experiments.timediff_studies import E0_MULTISEED


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--generation-root', type=Path, required=True, help='contains f0/')
    a = p.parse_args()
    banks = a.out / 'banks'
    path = banks / 'manifest.json'
    if path.exists():
        return
    banks.mkdir(parents=True, exist_ok=True)
    f0 = a.generation_root / 'f0'
    manifest = json.loads((f0 / 'manifest.json').read_text())
    assert manifest['generator_metadata']['args']['lambda_condition'] == 1.0
    assert manifest['forecast_seed'] == manifest['generation_seed'] == 0
    assert sha(manifest['data']) == manifest['data_sha256'] and sha(manifest['checkpoint']) == manifest['checkpoint_sha256']
    top_up = json.loads((f0 / 'top_up.json').read_text())
    dates, prices = bank.load_prices(manifest['data'], '2019-12-31')
    train, _, _ = bank.real_bank(prices, bank.split_bounds(dates, *bank.TRAIN_DATES), 1)
    val, starts, _ = bank.real_bank(prices, bank.split_bounds(dates, *bank.VALIDATION_DATES), bank.HORIZON,
                                    allow_prior_history=True)
    info = {'real_train': {'n': len(train), 'sha256': bank.save_bank(banks, 'real_train', train)},
            'real_validation': {'n': len(val), 'sha256': bank.save_bank(banks, 'real_validation', val),
                                'targets': bank.target_dates(dates, starts)}}
    for fid in E0_MULTISEED.cases + ('H_historical',):
        info.update(bank.build_case_bank(banks, f0 / fid, fid, dates, prices))
    original = json.loads((e1.E0_STUDY / 'banks/manifest.json').read_text())['banks']
    same = {n: {'original': original[n]['sha256'], 'here': info[n]['sha256'],
                'identical': original[n]['sha256'] == info[n]['sha256']} for n in ('real_train', 'real_validation')}
    assert all(v['identical'] for v in same.values()), same
    write_json(path, {'created_utc': now(), 'generation_root': str(a.generation_root), 'generator_lambda': 1.0,
                      'generation': {'f0': {k: manifest[k] for k in ('data', 'data_sha256', 'checkpoint',
                                                                     'checkpoint_sha256', 'versions', 'status')}},
                      'top_up': top_up, 'cases': E0_MULTISEED.cases, 'k_max': 21,
                      'train': list(bank.TRAIN_DATES), 'validation_targets': list(bank.VALIDATION_DATES),
                      'banks': info, 'reproduction_vs_original_banks': same})
    print(json.dumps({n: v['n'] for n, v in info.items()}, indent=1))


if __name__ == '__main__':
    main()
