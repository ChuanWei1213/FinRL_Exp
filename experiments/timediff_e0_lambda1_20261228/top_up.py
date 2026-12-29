"""Top up short lambda=1.0 E0/H conditions: 5x candidates -> 25x with the identical generator seed.

Same rule as the E1 tolerance generator (TimeDiff scenario_tolerance.py). The short 5x attempt is
kept as `<split>_x5_short`. Gate (+/-20%), quota and the 20-paths-per-background cap are unchanged.
E1 conditions made by the original CLI are not used by this study and are left alone.
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from finrl.experiments.timediff_paths import TIMEDIFF_ROOT

sys.path.insert(0, str(TIMEDIFF_ROOT))
import torch
import scenario_generation as sg
from data_provider.dow10_cond import load_features
from sample_joint_dow10 import load_conditioned_model, sha256


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--generation', type=Path, required=True, help='.../generation/f0')
    p.add_argument('--device', default='cuda:0')
    a = p.parse_args()
    torch.set_num_threads(4)
    root = a.generation
    manifest = json.loads((root / 'manifest.json').read_text())
    assert manifest['status'] in ('complete', 'completed_with_generation_failures')
    assert manifest['generator_metadata']['args']['lambda_condition'] == 1.0
    assert sha256(Path(manifest['data'])) == manifest['data_sha256']
    assert sha256(Path(manifest['checkpoint'])) == manifest['checkpoint_sha256']
    prices, features = load_features(manifest['data'])
    pools = {s: sg.background_pool(features, lo, hi) for s, (lo, hi, _) in sg.SPLITS.items()}
    forecasts = pd.read_csv(root / 'forecasts.csv', float_precision='round_trip').set_index('forecast_id', drop=False)
    model = None
    rows = []
    for old in manifest['summaries']:
        fid, split = old['forecast_id'], old['split']
        if '_E1_' in fid:
            continue
        folder = root / fid / split
        summary = json.loads((folder / 'summary.json').read_text())
        multiplier = 5
        if summary['status'] != 'complete':
            short = root / fid / f'{split}_x5_short'
            if short.exists():
                multiplier = 25  # already topped up, still below quota
            else:
                if model is None:
                    model, _, fs, cs = load_conditioned_model(
                        Path(manifest['checkpoint']), device=a.device, train_start='2005-01-01',
                        train_end='2017-12-31', data_sha256=manifest['data_sha256'])
                needed = sg.SPLITS[split][2]
                forecast = None if fid == 'H_historical' else forecasts.loc[fid].to_dict()
                folder.rename(short)
                summary = sg.generate_split(model, fs, cs, features, prices, pools[split], pools['train'], forecast,
                                            split, needed, folder, old['generation_seed'],
                                            batch_size=manifest['batch_size'], multiplier=25)
                multiplier = 25
        elif (root / fid / f'{split}_x5_short').exists():
            multiplier = 25
        with np.load(folder / 'paths.npz', allow_pickle=False) as z:
            assert len(z['close']) == summary['retained']
            if len(z['close']):
                assert (np.abs(z['realized'] - z['target']) <= .2 * np.abs(z['target']) + 1e-12).all()
                assert np.unique(z['background_id'], return_counts=True)[1].max() <= 20
                backgrounds = len(np.unique(z['background_id']))
            else:
                backgrounds = 0
        rows.append({'forecast_id': fid, 'split': split, 'generation_seed': old['generation_seed'],
                     'requested': summary['requested'], 'retained_5x': old['retained'], 'multiplier': multiplier,
                     'candidates': summary['generated'], 'retained': summary['retained'], 'status': summary['status'],
                     'distinct_backgrounds': backgrounds, 'hit_rate': summary['condition_hit_rate_before_selection'],
                     'paths_sha256': summary['artifacts_sha256']['paths.npz']})
        print(rows[-1], flush=True)
    sg.write_json(root / 'top_up.json', {'rule': '5x; if short, 25x with the same seed', 'completed_utc': sg.utcnow(),
                                        'checkpoint_sha256': manifest['checkpoint_sha256'], 'conditions': rows})


if __name__ == '__main__':
    main()
