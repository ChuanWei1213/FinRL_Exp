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
from pathlib import Path

from finrl.experiments.timediff_studies import E0_LONG
from finrl.experiments.timediff_paths import EXPERIMENT_ROOT
from finrl.experiments import timediff_e1_analysts as e1

UPDATES = E0_LONG.updates
GEN_ROOT = EXPERIMENT_ROOT / 'e1_analysts/generation'
DEFAULT_OUT = EXPERIMENT_ROOT / 'e0_1m/ppo'
FIXED = dict(E0_LONG.selections)


def train(out, gen_root, workers, threads):
    return e1.train(out, gen_root, workers, threads, study=E0_LONG)


def lock_fixed(out):
    return e1.lock_selection(out, study=E0_LONG)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('command', nargs='?', choices=['train', 'evaluate'], default='train')
    p.add_argument('--out', type=Path, default=DEFAULT_OUT)
    p.add_argument('--generation-root', type=Path, default=GEN_ROOT)
    p.add_argument('--workers', type=int, default=7)
    p.add_argument('--threads', type=int, default=2)
    a = p.parse_args(argv)
    if a.command == 'train':
        train(a.out, a.generation_root, a.workers, a.threads)
    else:
        e1.evaluate(a.out, a.generation_root, a.workers, study=E0_LONG)


if __name__ == '__main__':
    main()
