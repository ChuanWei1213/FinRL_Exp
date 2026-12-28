"""Construct causal HLC banks for the TimeDiff random-prelude experiments."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .timediff_common import sha

HISTORY = 71
HORIZON = 21
K_MAX = 21
TICKERS = ['AAPL', 'AMGN', 'CRM', 'CSCO', 'IBM', 'INTC', 'MSFT', 'NKE', 'VZ', 'WMT']
PRICE_KEYS = ('close', 'high', 'low')
TRAIN_DATES = ('2005-01-01', '2017-12-31')
VALIDATION_DATES = ('2018-01-01', '2019-12-31')
OK_STATUS = ('complete', 'generation_failed_insufficient_paths')


def load_prices(path, last_date):
    frame = pd.read_csv(path, parse_dates=['date'])
    frame = frame[frame.date <= last_date]
    wide = [frame.pivot(index='date', columns='tic', values=key)[TICKERS] for key in PRICE_KEYS]
    return wide[0].index, np.stack([column.to_numpy() for column in wide], axis=-1)


def split_bounds(dates, start, end):
    eligible = np.flatnonzero((dates >= pd.Timestamp(start)) & (dates <= pd.Timestamp(end)))
    return int(eligible[0]), int(eligible[-1])


def price_roundoff(values):
    """Snap only source floating-point HLC discrepancies below 1e-9 relative."""
    assert np.isfinite(values).all() and (values > 0).all()
    close = values[..., 0]
    bad_high = values[..., 1] < close
    bad_low = values[..., 2] > close
    assert (values[..., 1] >= close * (1 - 1e-9)).all()
    assert (values[..., 2] <= close * (1 + 1e-9)).all()
    counts = {'high_roundoff_snaps': int(bad_high.sum()), 'low_roundoff_snaps': int(bad_low.sum()),
              'relative_tolerance': 1e-9}
    values[..., 1] = np.maximum(values[..., 1], close)
    values[..., 2] = np.minimum(values[..., 2], close)
    return counts


def real_bank(prices, bounds, stride, *, allow_prior_history=False):
    lo, hi = bounds
    starts = np.arange(lo if allow_prior_history else lo + HISTORY, hi - HORIZON + 2, stride)
    # E0 and later validation scores a final complete window through the end date.
    if allow_prior_history and starts[-1] + HORIZON - 1 < hi:
        starts = np.r_[starts, hi - HORIZON + 1]
    values = np.stack([prices[s - HISTORY:s + HORIZON] for s in starts])
    return values, starts, price_roundoff(values)


def target_dates(dates, starts):
    return [[str(dates[s].date()), str(dates[s + HORIZON - 1].date())] for s in starts]


def path_bank(src, dates, prices, bounds, *, allow_prior_history=False,
              statuses=('complete',), metadata=(), require_retained=False):
    """Verify stored histories and join real history to retained synthetic HLC paths."""
    src = Path(src)
    summary = json.loads((src.parent / 'summary.json').read_text())
    source_sha = sha(src)
    assert summary['status'] in statuses and source_sha == summary['artifacts_sha256']['paths.npz'], src
    if require_retained:
        assert summary['retained'] > 0, src
    lo, hi = bounds
    with np.load(src, allow_pickle=False) as data:
        assert data['tickers'].tolist() == TICKERS, src
        anchors = dates.get_indexer(pd.to_datetime(data['anchor_dates']))
        has_history = anchors >= HISTORY - 1
        fits_target = (anchors + HORIZON <= hi)
        if allow_prior_history:
            keep = has_history & fits_target & (anchors + 1 >= lo)
            assert keep.all(), src
        else:
            keep = fits_target & (anchors - (HISTORY - 1) >= lo) & (anchors >= 0)
            assert keep.any(), src
        history = np.stack([prices[a - (HISTORY - 1):a + 1] for a in anchors[keep]])
        stored = np.stack([data[f'history_{key}'][data['history_index'][keep]] for key in PRICE_KEYS], axis=-1)
        np.testing.assert_allclose(history[:, -63:], stored, rtol=1e-12, atol=1e-12)
        if not allow_prior_history:
            np.testing.assert_array_equal(history[:, -1, :, 0], data['anchor_close'][keep])
        future = np.stack([data[key][keep] for key in PRICE_KEYS], axis=-1)
        details = {key: data[key][keep].tolist() for key in metadata}
    values = np.concatenate([history, future], axis=1)
    return values, summary, source_sha, keep, details, price_roundoff(values)


def build_case_bank(banks, src_dir, fid, dates, prices):
    """Build the shared E1/E2/Tolerance bank pair, retaining their manifest fields."""
    info = {}
    src = Path(src_dir) / 'train' / 'paths.npz'
    values, summary, source_sha, keep, _, rounding = path_bank(
        src, dates, prices, split_bounds(dates, *TRAIN_DATES), statuses=OK_STATUS, require_retained=True)
    name = f'{fid}_train'
    info[name] = {'n': len(values), 'requested': summary['requested'], 'original_retained': len(keep),
                  'excluded_insufficient_split_history': int((~keep).sum()), 'source_paths': str(src),
                  'source_paths_sha256': source_sha, 'sha256': save_bank(banks, name, values), **rounding}
    bounds = split_bounds(dates, *VALIDATION_DATES)
    chunks = []
    for split in ('validation', 'test'):
        chunk, *_ = path_bank(Path(src_dir) / split / 'paths.npz', dates, prices, bounds,
                              allow_prior_history=True, statuses=OK_STATUS, require_retained=True)
        chunks.append(chunk)
    values = np.concatenate(chunks)
    name = f'{fid}_validation'
    info[name] = {'n': len(values), 'requested': 400, 'sha256': save_bank(banks, name, values)}
    return info


def save_bank(banks, name, values):
    path = banks / f'{name}.npy'
    np.save(path, values)
    return sha(path)
