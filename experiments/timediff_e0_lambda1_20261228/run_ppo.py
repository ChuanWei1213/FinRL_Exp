"""Train or evaluate the lambda=1.0 E0 study with the unchanged E0/E1 implementation."""
import argparse
from pathlib import Path

from finrl.experiments import timediff_e1_analysts as e1
from finrl.experiments.timediff_studies import E0_MULTISEED

if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('command', choices=['train', 'evaluate'])
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--generation-root', type=Path, required=True)
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--threads', type=int, default=2)
    a = p.parse_args()
    assert (a.out / 'banks/manifest.json').exists(), 'run prepare_banks.py first'
    if a.command == 'train':
        e1.train(a.out, a.generation_root, a.workers, a.threads, study=E0_MULTISEED)
    else:
        e1.evaluate(a.out, a.generation_root, a.workers, study=E0_MULTISEED)
