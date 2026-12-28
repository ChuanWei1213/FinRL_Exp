"""Seed-dispersion ratio of C - R: return error vs volatility error at the same relative error e (exploratory, no new runs).

For each event and error level e (only levels where both sweeps were trained):
    ratio(e) = SD over 10 seeds of (C - R | return wrong by e) / SD over 10 seeds of (C - R | volatility wrong by e)
> 1: outcomes under the return error are more spread out across seeds (less predictable) than under the same
relative volatility error; < 1: the reverse. e = 0 is the same runs on both sides, so exactly 1.
95% interval: paired seed bootstrap (2000 resamples of the 10 seeds, same resample for both SDs), percentile.
This measures dispersion (how consistent the result is across PPO seeds), not the average C - R.
"""
from __future__ import annotations

import argparse
from pathlib import Path
from finrl.experiments.timediff_paths import EXPERIMENT_ROOT

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from figure_relative_layouts import EVENTS, EN, EVENT_COL, INK, INK2, GRID  # same style as figures 1-1 / 1-2

B, SEED = 2000, 0


def sd_ratio(test_dirs):
    d = pd.concat([pd.read_csv(Path(x) / 'test_per_seed.csv') for x in test_dirs])
    d = d[d['mode'] == 'aligned21'].assign(r=lambda x: 100 * x.net_return)
    R = d[(d.variable == 'ctl') & (d.group == 'R')].set_index(['event', 'seed']).r
    c = d[d.group == 'C'].copy()
    c['C_R'] = c.r.values - R.reindex(pd.MultiIndex.from_frame(c[['event', 'seed']])).values
    ctl = c[c.variable == 'ctl']
    c = pd.concat([c[c.variable.isin(['ret', 'vol'])]] + [ctl.assign(variable=v, error_pct=0) for v in ('ret', 'vol')])
    w = c.pivot_table(index=['event', 'error_pct', 'seed'], columns='variable', values='C_R').dropna().reset_index()
    rng = np.random.default_rng(SEED)
    rows = []
    for (event, lv), g in w.groupby(['event', 'error_pct']):
        x = g.sort_values('seed')[['ret', 'vol']].to_numpy()
        assert len(x) == 10
        sd = x.std(axis=0, ddof=1)
        idx = rng.integers(0, len(x), (B, len(x)))
        boot = x[idx].std(axis=1, ddof=1)
        ratio = boot[:, 0] / boot[:, 1]
        lo, hi = np.percentile(ratio, [2.5, 97.5]) if lv != 0 else (1.0, 1.0)
        rows.append({'event': event, 'error_pct': lv, 'sd_ret_C_R': sd[0], 'sd_vol_C_R': sd[1],
                     'ratio': sd[0] / sd[1], 'lo': lo, 'hi': hi})
    return pd.DataFrame(rows)


def main(test_dirs, report):
    rep = Path(report)
    res = sd_ratio(test_dirs)
    res.to_csv(rep / 'sd_ratio.csv', index=False)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4), sharey=True)
    for ax, event in zip(axes, EVENTS):
        r = res[res.event == event].sort_values('error_pct')
        col = EVENT_COL[event]
        ax.fill_between(r.error_pct, r.lo, r.hi, color=col, alpha=.15, lw=0)
        ax.plot(r.error_pct, r.ratio, color=col, lw=2)
        ax.plot(r.error_pct, r.ratio, 'o', color=col, mec='white', mew=1, ms=6)
        ax.axhline(1, color=INK2, lw=.9)
        ax.axvline(0, color=GRID, lw=1.2, zorder=0)
        ax.set_yscale('log')
        ax.set_yticks([.25, .5, 1, 2, 4], ['0.25', '0.5', '1', '2', '4'])
        ax.minorticks_off()
        ax.set_ylim(.25, 4.5)
        ax.set_xticks(range(-80, 101, 20)); ax.set_xlim(-90, 110)
        ax.set_title(EN[event], loc='left', color=INK, fontsize=10)
        ax.set_xlabel('forecast error e (%)   (same e for return and volatility)')
    axes[0].set_ylabel('SD(C − R | return wrong) / SD(C − R | volatility wrong)')
    axes[0].text(-86, 4.2, '↑ return error: results more spread out', va='top', fontsize=8.5, color=INK2)
    axes[0].text(-86, .27, '↓ volatility error: results more spread out', va='bottom', fontsize=8.5, color=INK2)
    fig.suptitle('Ratio of seed-to-seed standard deviations of C − R (10 seeds), log scale; '
                 'band = 95% paired seed-bootstrap interval; only levels where both sweeps were trained',
                 x=.01, ha='left', fontsize=9, color=INK2)
    fig.tight_layout()
    fig.savefig(rep / 'fig_sd_ratio.png'); plt.close(fig)
    print(res.round(2).to_string())


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    root = EXPERIMENT_ROOT / 'e1_tolerance'
    p.add_argument('--test-dirs', nargs='+', default=[root / x for x in ('ppo', 'ppo_ext80', 'ppo_ext100')])
    p.add_argument('--report', default=root / 'report_round3')
    a = p.parse_args()
    main(a.test_dirs, a.report)
