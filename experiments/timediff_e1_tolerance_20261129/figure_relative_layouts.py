"""Figure 1 (single-variable sweep, relative error e) in two more layouts. Display only, no new runs.

  fig_tolerance_by_event.png     one panel per event; return and volatility curves together
  fig_tolerance_by_variable.png  one panel per variable (return, volatility); three events together
y axis: by_event = C - R in pp (same numbers as figure 1); by_variable = per-seed (1+C)/(1+R) - 1 in %.
Both: mean and 95% t interval over 10 seeds.
"""
from __future__ import annotations

import argparse
from pathlib import Path
from finrl.experiments.timediff_paths import EXPERIMENT_ROOT

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from figure_absolute_error import wealth_ratio  # same directory; also sets the shared rcParams

EVENTS = ['crash_2020', 'rebound_2020', 'bear_2022']
EN = {'crash_2020': '2020 crash', 'rebound_2020': '2020 rebound', 'bear_2022': '2022 bear'}
EVENT_COL = {'crash_2020': '#2a78d6', 'rebound_2020': '#eb6834', 'bear_2022': '#1baf7a'}  # same as figure 1b
VAR_COL = {'ret': '#6250d6', 'vol': '#eda100'}  # violet / yellow: not reused for events
VAR_STYLE = {'ret': ('-', 'o'), 'vol': ('--', 's')}
VAR_EN = {'ret': 'return forecast error', 'vol': 'volatility forecast error'}
INK, INK2, GRID = '#0b0b0b', '#52514e', '#e4e3df'
plt.rcParams.update({'font.size': 9, 'axes.edgecolor': INK2, 'axes.labelcolor': INK2, 'xtick.color': INK2,
                     'ytick.color': INK2, 'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': .6,
                     'axes.spines.top': False, 'axes.spines.right': False, 'legend.frameon': False,
                     'figure.dpi': 150, 'savefig.bbox': 'tight'})
XLABEL = 'forecast error e (%)   predicted = actual × (1 + e)'
NOTE = ('mean and 95% t interval over 10 seeds; hollow = fewer than 800 synthetic train paths; '
        '× = generation failed, not trained')


def curve(ax, p, f, col, ls='-', marker='o', label=None, y=('C_R_mean', 'C_R_lo', 'C_R_hi')):
    p = p.sort_values('error_pct')
    m, lo, hi = y
    ax.fill_between(p.error_pct, p[lo], p[hi], color=col, alpha=.12, lw=0)
    ax.plot(p.error_pct, p[m], ls, color=col, lw=2, label=label)
    full = p.train_paths >= 800
    ax.plot(p.error_pct[full], p[m][full], marker, color=col, mec='white', mew=1, ms=6)
    ax.plot(p.error_pct[~full], p[m][~full], marker, color='white', mec=col, mew=1.5, ms=6)
    ax.plot(f.error_pct, np.zeros(len(f)), 'x', color=col, mew=2, ms=8)


def finish(ax):
    ax.axhline(0, color=INK2, lw=.9)
    ax.axvline(0, color=GRID, lw=1.2, zorder=0)
    ax.set_xticks(range(-80, 101, 20))
    ax.set_xlabel(XLABEL)


def main(points, failures, report, test_dirs):
    rep = Path(report)
    pts, fail = pd.read_csv(points), pd.read_csv(failures)
    # figure 1-2 y axis: per-seed (1+C)/(1+R) - 1 in %, mean and 95% t interval over 10 seeds
    r = wealth_ratio(test_dirs)
    pts = pts.merge(r, on=['event', 'variable', 'error_pct'], how='left', validate='1:1')
    assert pts.n.eq(10).all()
    for k in ('mean', 'lo', 'hi'):
        pts[f'excess_{k}'] = 100 * (pts[f'ratio_{k}'] - 1)
    pts.sort_values(['event', 'variable', 'error_pct']).to_csv(rep / 'tolerance_points_excess_wealth.csv', index=False)
    sel = lambda d, e, v: d[(d.event == e) & (d.variable == v)]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
    for ax, event in zip(axes, EVENTS):
        for var in ['ret', 'vol']:
            ls, mk = VAR_STYLE[var]
            curve(ax, sel(pts, event, var), sel(fail, event, var), VAR_COL[var], ls, mk, VAR_EN[var])
        finish(ax)
        ax.set_title(EN[event], loc='left', color=INK, fontsize=10)
    axes[0].set_ylabel('C − R (pp)')
    axes[2].legend(loc='lower right')
    fig.suptitle('C − R on the real event by scenario: return vs volatility forecast error; ' + NOTE,
                 x=.01, ha='left', fontsize=9, color=INK2)
    fig.tight_layout()
    fig.savefig(rep / 'fig_tolerance_by_event.png'); plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
    titles = {'ret': 'Return forecast error (relative)', 'vol': 'Volatility forecast error (relative)'}
    for ax, var in zip(axes, ['ret', 'vol']):
        for event in EVENTS:
            curve(ax, sel(pts, event, var), sel(fail, event, var), EVENT_COL[event], label=EN[event],
                  y=('excess_mean', 'excess_lo', 'excess_hi'))
        finish(ax)
        ax.set_title(titles[var], loc='left', color=INK, fontsize=10)
        ax.set_ylabel('(1 + C) / (1 + R) − 1  (%)')
    axes[0].legend(loc='upper left', ncol=3)
    fig.suptitle('(1 + C) / (1 + R) − 1 on the real event (21 days, all-cash start) vs relative forecast error, three scenarios together; ' + NOTE,
                 x=.01, ha='left', fontsize=9, color=INK2)
    fig.tight_layout()
    fig.savefig(rep / 'fig_tolerance_by_variable.png'); plt.close(fig)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    root = EXPERIMENT_ROOT / 'e1_tolerance/report_round3'
    p.add_argument('--points', default=root / 'tolerance_points.csv')
    p.add_argument('--failures', default=root / 'generation_failures.csv')
    p.add_argument('--report', default=root)
    p.add_argument('--test-dirs', nargs='+', default=[root.parent / x for x in ('ppo', 'ppo_ext80', 'ppo_ext100')])
    a = p.parse_args()
    main(a.points, a.failures, a.report, a.test_dirs)
