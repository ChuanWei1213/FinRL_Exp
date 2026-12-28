"""Which forecast error hurts more at the same relative error level: return or volatility? (exploratory, no new runs)

For each event, error level e and seed (paired; same R, so R cancels):
    influence(e) = [C - R](volatility wrong by e) - [C - R](return wrong by e) = C_vol(e) - C_ret(e)   (pp)
> 0: the return error costs more than the same relative volatility error; < 0: the volatility error costs more.
e = 0 is 0 by construction. Mean and 95% t interval over 10 seeds. Only levels where both sweeps were trained.
Pooled panel: per seed, average over the events available at that level, then t interval over seeds
(hollow = fewer than 3 events available at that level).
A ratio of the two losses was not used: the volatility loss is often ~0 or negative (e.g. crash -80%: 3.95 vs 0.16),
so a ratio explodes or flips sign.
"""
from __future__ import annotations

import argparse
from pathlib import Path
from finrl.experiments.timediff_paths import EXPERIMENT_ROOT

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats

from figure_relative_layouts import EVENTS, EN, EVENT_COL, INK, INK2, GRID  # same style as figures 1-1 / 1-2

POOLED_COL = '#52514e'


def tci(v):
    v = np.asarray(v, float)
    half = stats.t.ppf(.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else np.nan
    return v.mean(), v.mean() - half, v.mean() + half, int((v > 1e-12).sum())


def influence(test_dirs):
    d = pd.concat([pd.read_csv(Path(x) / 'test_per_seed.csv') for x in test_dirs])
    d = d[(d['mode'] == 'aligned21') & (d.group == 'C')].assign(ret=lambda x: 100 * x.net_return)
    ctl = d[d.variable == 'ctl']
    c = pd.concat([d[d.variable.isin(['ret', 'vol'])]] + [ctl.assign(variable=v, error_pct=0) for v in ('ret', 'vol')])
    w = c.pivot_table(index=['event', 'error_pct', 'seed'], columns='variable', values='ret').dropna()
    w['influence'] = w.vol - w.ret
    w = w.reset_index()
    assert w.groupby(['event', 'error_pct']).size().eq(10).all()
    rows = []
    for (event, lv), g in w.groupby(['event', 'error_pct']):
        m, lo, hi, wins = tci(g.influence)
        rows.append({'event': event, 'error_pct': lv, 'n_events': 1, 'mean': m, 'lo': lo, 'hi': hi, 'ret_hurts_more_seeds': wins})
    for lv, g in w.groupby('error_pct'):
        per_seed = g.groupby('seed').influence.mean()
        m, lo, hi, wins = tci(per_seed)
        rows.append({'event': 'pooled', 'error_pct': lv, 'n_events': g.event.nunique(), 'mean': m, 'lo': lo, 'hi': hi,
                     'ret_hurts_more_seeds': wins, 'events': ','.join(sorted(g.event.unique()))})
    return pd.DataFrame(rows)


def main(test_dirs, report):
    rep = Path(report)
    res = influence(test_dirs)
    res.to_csv(rep / 'error_influence.csv', index=False)

    panels = EVENTS + ['pooled']
    fig, axes = plt.subplots(1, 4, figsize=(17, 4.4), sharey=True)
    for ax, key in zip(axes, panels):
        r = res[res.event == key].sort_values('error_pct')
        col = EVENT_COL.get(key, POOLED_COL)
        ax.axhspan(0, 100, color='#6250d6', alpha=.04, lw=0)
        ax.fill_between(r.error_pct, r.lo, r.hi, color=col, alpha=.15, lw=0)
        ax.plot(r.error_pct, r['mean'], color=col, lw=2)
        full = r.n_events.eq(3) | (key != 'pooled')
        ax.plot(r.error_pct[full], r['mean'][full], 'o', color=col, mec='white', mew=1, ms=6)
        ax.plot(r.error_pct[~full], r['mean'][~full], 'o', color='white', mec=col, mew=1.5, ms=6)
        ax.axhline(0, color=INK2, lw=.9)
        ax.axvline(0, color=GRID, lw=1.2, zorder=0)
        ax.set_xticks(range(-80, 101, 20))
        ax.set_xlim(-90, 110)
        ax.set_title(EN.get(key, 'three scenarios pooled'), loc='left', color=INK, fontsize=10)
        ax.set_xlabel('forecast error e (%)   (same e for return and volatility)')
    lo = min(res.lo.min(), -2) - .5
    hi = max(res.hi.max(), 2) + .5
    axes[0].set_ylim(lo, hi)
    axes[0].set_ylabel('C(vol wrong by e) − C(return wrong by e)  (pp)')
    axes[0].text(-86, hi - .3, '↑ return error hurts more', va='top', fontsize=8.5, color='#6250d6')
    axes[0].text(-86, lo + .3, '↓ volatility error hurts more', va='bottom', fontsize=8.5, color=INK2)
    fig.suptitle('Which error costs more at the same relative error? Paired by seed (R cancels); mean and 95% t interval '
                 'over 10 seeds; pooled = per-seed average over the scenarios available (hollow = only 2 scenarios)',
                 x=.01, ha='left', fontsize=9, color=INK2)
    fig.tight_layout()
    fig.savefig(rep / 'fig_error_influence.png'); plt.close(fig)
    print(res.round(2).to_string())


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    root = EXPERIMENT_ROOT / 'e1_tolerance'
    p.add_argument('--test-dirs', nargs='+', default=[root / x for x in ('ppo', 'ppo_ext80', 'ppo_ext100')])
    p.add_argument('--report', default=root / 'report_round3')
    a = p.parse_args()
    main(a.test_dirs, a.report)
