from dataclasses import replace

import numpy as np
import pytest

from finrl.experiments import timediff_e0_long as long
from finrl.experiments import timediff_e1_analysts as e1
from finrl.experiments import timediff_e2_wrong_direction as e2
from finrl.experiments.timediff_banks import TICKERS, VALIDATION_DATES, build_case_bank
from finrl.experiments.timediff_common import sha, write_json
from finrl.experiments.timediff_studies import E0_LONG, E1_ANALYSTS, E2_DIRECTION


def test_studies_can_run_in_one_process(tmp_path, monkeypatch):
    calls = []

    def evaluate(out, gen_root, workers, *, study=E1_ANALYSTS, reuse_from=None):
        calls.append((study, reuse_from))

    original_source = e1.source_dir
    original_lock = e1.lock_selection
    monkeypatch.setattr(e1, 'evaluate', evaluate)
    long.main(['evaluate', '--out', str(tmp_path / 'long')])
    e2.main(['evaluate', '--out', str(tmp_path / 'direction'), '--e1-out', str(tmp_path / 'analysts')])
    evaluate(tmp_path / 'analysts', tmp_path, 1)

    assert calls == [(E0_LONG, None), (E2_DIRECTION, tmp_path / 'analysts'), (E1_ANALYSTS, None)]
    assert e1.CASES == E1_ANALYSTS.cases
    assert e1.UPDATES == 32
    assert e1.source_dir is original_source
    assert e1.lock_selection is original_lock
    assert len(list(replace(E2_DIRECTION, seeds=(1,)).jobs())) == 30


def test_validation_rejects_misaligned_ticker_order(tmp_path):
    import pandas as pd

    dates = pd.bdate_range('2005-01-01', VALIDATION_DATES[1])
    prices = np.ones((len(dates), len(TICKERS), 3))
    out = tmp_path / 'banks'
    out.mkdir()
    source = tmp_path / 'source'
    for split in ('train', 'validation'):
        folder = source / split
        folder.mkdir(parents=True)
        path = folder / 'paths.npz'
        if split == 'train':
            shape = (1, 63, len(TICKERS))
            np.savez(path, tickers=TICKERS, anchor_dates=[str(dates[70].date())], history_index=[0],
                     history_close=np.ones(shape), history_high=np.ones(shape), history_low=np.ones(shape),
                     anchor_close=np.ones((1, len(TICKERS))), close=np.ones((1, 21, len(TICKERS))),
                     high=np.ones((1, 21, len(TICKERS))), low=np.ones((1, 21, len(TICKERS))))
        else:
            np.savez(path, tickers=TICKERS[::-1])
        write_json(folder / 'summary.json', {'status': 'complete', 'retained': 1, 'requested': 1,
                                             'artifacts_sha256': {'paths.npz': sha(path)}})
    with pytest.raises(AssertionError, match='validation/paths.npz'):
        build_case_bank(out, source, 'example', dates, prices)
