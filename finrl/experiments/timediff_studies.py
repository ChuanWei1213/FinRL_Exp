"""Immutable training and checkpoint settings for the E0, E1 and E2 studies."""

from dataclasses import dataclass
from typing import Optional, Tuple

EVENTS = ('crash_2020', 'rebound_2020', 'bear_2022')
ANALYSTS = (0, 1, 2, 3, 4)
SEEDS = tuple(range(1, 11))
E0_CASES = tuple(f'{event}_E0_f0' for event in EVENTS)
E1_CASES = tuple(f'{event}_E1_f{a}' for a in ANALYSTS for event in EVENTS)
E2_CASES = tuple(f'{event}_E2_f{a}' for a in ANALYSTS for event in EVENTS)
VALIDATION_SELECTIONS = (('best_validation', None), ('final32', 32))
VALIDATION_RULE = 'earliest argmax of 2018-2019 real validation mean (initialization allowed); final32'
LONG_SELECTIONS = (('final258k', 32), ('final600k', 74), ('final1M', 124))


@dataclass(frozen=True)
class Study:
    cases: Tuple[str, ...]
    updates: int
    selections: Tuple[Tuple[str, Optional[int]], ...]
    selection_rule: str
    shared_groups: Tuple[str, ...] = ('R', 'H')
    condition_groups: Tuple[str, ...] = ('C', 'D')
    seeds: Tuple[int, ...] = SEEDS

    def jobs(self):
        """Preserve the historical seed, event, case and group iteration order."""
        for seed in self.seeds:
            for event in EVENTS:
                for group in self.shared_groups:
                    yield f'{event}_{group}', event, group, seed
            for case in self.cases:
                for group in self.condition_groups:
                    yield f'{case}_{group}', case, group, seed


E0_MULTISEED = Study(E0_CASES, 32, VALIDATION_SELECTIONS, VALIDATION_RULE)
E1_ANALYSTS = Study(E0_CASES + E1_CASES, 32, VALIDATION_SELECTIONS, VALIDATION_RULE)
E2_DIRECTION = Study(E2_CASES, 32, VALIDATION_SELECTIONS, VALIDATION_RULE, shared_groups=())
E0_LONG = Study(
    E0_CASES, 124, LONG_SELECTIONS,
    'fixed training length, no validation selection: ' +
    ', '.join(f'{name}=update {update}' for name, update in LONG_SELECTIONS),
)
E1_TOLERANCE = Study(
    (), 74, (('final600k', 74),), 'fixed final checkpoint',
    shared_groups=(), condition_groups=('C',),
)
