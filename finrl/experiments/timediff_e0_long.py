"""E0 (exact analyst) trained to ~1M PPO steps to inspect long-run reward behaviour.

Identical to the E0 part of the E1 run (same banks, unchanged E0 multiseed worker,
locked D parameters, seeds 1..10, groups R/H/C/D, three events) except for the
training length: 124 updates x 8,064 steps = 999,936 steps instead of 32 updates.
The worker evaluates and checkpoints after every update; reward curves are read
off at the update nearest each 25k-step mark. The learning rate is constant
(3e-4), so a longer run changes nothing about the first 32 updates.

`evaluate` runs the real event test (aligned21, first 21 event days, all-cash start,
the E1 module's backtest path unchanged) on fixed-step checkpoints, no validation
selection: final258k = update 32 (the original final32, reproduces the E1 run),
final600k = update 74 (596,736 steps, nearest to 600k), final1M = update 124.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from finrl.experiments.timediff_paths import EXPERIMENT_ROOT
from finrl.experiments import timediff_e1_analysts as e1

UPDATES = 124  # 124 * 8,064 = 999,936 steps
GEN_ROOT = EXPERIMENT_ROOT / 'e1_analysts/generation'
DEFAULT_OUT = EXPERIMENT_ROOT / 'e0_1m/ppo'
FIXED = {'final258k': 32, 'final600k': 74, 'final1M': 124}


def configure():
    e1.CASES = list(e1.E0_CASES)
    e1.UPDATES = UPDATES
    e1.SELECTIONS = tuple(FIXED)  # read by e1._evaluate_one (fork workers inherit this)
    e1.lock_selection = lock_fixed
    assert UPDATES * e1.BATCH == 999_936


def lock_fixed(out):
    """Fix the checkpoint files for every model before any event price is evaluated."""
    target = out / 'test_selection_locked.json'
    if target.exists():
        return json.loads(target.read_text())
    from stable_baselines3 import PPO
    rows = []
    for path in json.loads((out / 'jobs.json').read_text()):
        folder = Path(path).parent
        config = json.loads((folder / 'job.json').read_text())
        assert json.loads((folder / 'status.json').read_text())['status'] == 'complete', folder
        scores = [float(sum(r['real']) / len(r['real'])) for r in json.loads((folder / 'validation_returns.json').read_text())]
        assert len(scores) == UPDATES + 1
        for selection, update in FIXED.items():
            file = folder / f'checkpoint_{update:03d}.zip'
            assert PPO.load(file, device='cpu').num_timesteps == update * e1.BATCH
            rows.append({'job': folder.name, 'seed': config['seed'], 'case': config['case'], 'group': config['group'],
                         'selection': selection, 'update': update, 'steps': update * e1.BATCH, 'path': str(file),
                         'sha256': e1.sha(file), 'validation_score': scores[update], 'initialization_selected': False})
    pd.DataFrame(rows).to_csv(out / 'selected_checkpoints.csv', index=False)
    result = {'created_utc': e1.now(), 'rule': 'fixed training length, no validation selection: ' +
              ', '.join(f'{k}=update {v}' for k, v in FIXED.items()),
              'rows': len(rows), 'selected_checkpoints_sha256': e1.sha(out / 'selected_checkpoints.csv')}
    e1.write_json(target, result)
    return result


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('command', nargs='?', choices=['train', 'evaluate'], default='train')
    p.add_argument('--out', type=Path, default=DEFAULT_OUT)
    p.add_argument('--generation-root', type=Path, default=GEN_ROOT)
    p.add_argument('--workers', type=int, default=7)
    p.add_argument('--threads', type=int, default=2)
    a = p.parse_args(argv)
    configure()
    if a.command == 'train':
        e1.train(a.out, a.generation_root, a.workers, a.threads)
    else:
        e1.evaluate(a.out, a.generation_root, a.workers)


if __name__ == '__main__':
    main()
