"""Single-variable sweep re-expressed on an absolute (percentage-point) error axis. Display only, no new runs.

Relative error e (predicted = actual * (1+e)) becomes a magnitude error in pp:
    return:     |predicted| - |actual| = |actual return| * e   (negative = magnitude under-stated)
    volatility: predicted - actual     = actual vol * e
y axis: per-seed (1+C)/(1+R) (default) or C-R in pp (--metric diff).
Each event's curve is the same points, rescaled by that event's realized value; the three events now share one x axis.
"""
from __future__ import annotations

import argparse
from pathlib import Path
from finrl.experiments.timediff_paths import EXPERIMENT_ROOT

import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

EVENTS = ['crash_2020', 'rebound_2020', 'bear_2022']
EN = {'crash_2020': '2020 crash', 'rebound_2020': '2020 rebound', 'bear_2022': '2022 bear'}
COL = {'crash_2020': '#2a78d6', 'rebound_2020': '#eb6834', 'bear_2022': '#1baf7a'}  # categorical slots 1-3
INK, INK2, GRID = '#0b0b0b', '#52514e', '#e4e3df'
plt.rcParams.update({'font.size': 9, 'axes.edgecolor': INK2, 'axes.labelcolor': INK2, 'xtick.color': INK2,
                     'ytick.color': INK2, 'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': .6,
                     'axes.spines.top': False, 'axes.spines.right': False, 'legend.frameon': False,
                     'figure.dpi': 150, 'savefig.bbox': 'tight'})


def wealth_ratio(test_dirs):
    """Per seed (1 + C return) / (1 + R return) on aligned21; mean and 95% t interval over seeds per point."""
    d = pd.concat([pd.read_csv(Path(x) / 'test_per_seed.csv') for x in test_dirs])
    d = d[d['mode'] == 'aligned21']
    R = d[(d.variable == 'ctl') & (d.group == 'R')].set_index(['event', 'seed']).net_return
    c = d[d.group == 'C'].copy()
    c['ratio'] = (1 + c.net_return.values) / (1 + R.reindex(pd.MultiIndex.from_frame(c[['event', 'seed']])).values)
    ctl = c[c.variable == 'ctl']
    c = pd.concat([c[c.variable != 'ctl']] + [ctl.assign(variable=v, error_pct=0) for v in ('ret', 'vol')])
    rows = []
    for (event, var, err), g in c.groupby(['event', 'variable', 'error_pct']):
        v = g.ratio.to_numpy()
        half = stats.t.ppf(.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))
        rows.append({'event': event, 'variable': var, 'error_pct': err, 'n': len(v),
                     'ratio_mean': v.mean(), 'ratio_lo': v.mean() - half, 'ratio_hi': v.mean() + half,
                     'ratio_wins': int((v > 1 + 1e-12).sum())})
    return pd.DataFrame(rows)


def main(points, failures, forecasts, report, test_dirs, metric):
    rep = Path(report)
    pts = pd.read_csv(points)
    if metric == 'ratio':
        r = wealth_ratio(test_dirs)
        pts = pts.merge(r, on=['event', 'variable', 'error_pct'], how='left', validate='1:1')
        assert pts.n.eq(10).all()
        pts['Y'], pts['Y_lo'], pts['Y_hi'], base, ylabel = pts.ratio_mean, pts.ratio_lo, pts.ratio_hi, 1.0, '(1 + C) / (1 + R)'
    else:
        pts['Y'], pts['Y_lo'], pts['Y_hi'], base, ylabel = pts.C_R_mean, pts.C_R_lo, pts.C_R_hi, 0.0, 'C − R (pp)'
    fail = pd.read_csv(failures)
    actual = pd.read_csv(forecasts).drop_duplicates('event').set_index('event')
    scale = {('ret', e): 100 * abs(actual.loc[e, 'actual_return']) for e in EVENTS}
    scale |= {('vol', e): 100 * actual.loc[e, 'actual_volatility'] for e in EVENTS}
    pts['error_pp'] = [scale[(v, e)] * p / 100 for v, e, p in zip(pts.variable, pts.event, pts.error_pct)]
    fail['error_pp'] = [scale[(v, e)] * p / 100 for v, e, p in zip(fail.variable, fail.event, fail.error_pct)]
    suffix = '_ratio' if metric == 'ratio' else ''
    pts.sort_values(['event', 'variable', 'error_pct']).to_csv(rep / f'tolerance_points_pp{suffix}.csv', index=False)

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
    titles = {'ret': 'Return forecast error (magnitude, pp of 21-day return)',
              'vol': 'Volatility forecast error (pp of annualized volatility)'}
    for ax, var in zip(axes, ['ret', 'vol']):
        for event in EVENTS:
            p = pts[(pts.event == event) & (pts.variable == var)].sort_values('error_pp')
            col = COL[event]
            ax.fill_between(p.error_pp, p.Y_lo, p.Y_hi, color=col, alpha=.10, lw=0)
            ax.plot(p.error_pp, p.Y, color=col, lw=2, label=EN[event])
            full = p.train_paths >= 800
            ax.plot(p.error_pp[full], p.Y[full], 'o', color=col, mec='white', mew=1, ms=6)
            ax.plot(p.error_pp[~full], p.Y[~full], 'o', color='white', mec=col, mew=1.5, ms=6)
            f = fail[(fail.event == event) & (fail.variable == var)]
            ax.plot(f.error_pp, np.full(len(f), base), 'x', color=col, mew=2, ms=8)
        ax.axhline(base, color=INK2, lw=.9)
        ax.axvline(0, color=GRID, lw=1.2, zorder=0)
        ax.set_title(titles[var], loc='left', color=INK, fontsize=10)
        ax.set_xlabel('forecast error (pp)   negative = under-stated, positive = over-stated')
        ax.set_ylabel(ylabel)
    axes[0].legend(loc='upper left', ncol=3)
    fig.suptitle(f'{ylabel} on the real event (21 days, all-cash start) vs absolute forecast error; mean and 95% t interval over 10 seeds '
                 '(hollow = fewer than 800 synthetic train paths; × = generation failed, not trained)',
                 x=.01, ha='left', fontsize=9, color=INK2)
    fig.tight_layout()
    fig.savefig(rep / f'fig_tolerance_curves_pp{suffix}.png'); plt.close(fig)

    levels = sorted(set(pts.error_pct) | set(fail.error_pct))
    rows = ['| 誤差 e | ' + ' | '.join(f'{EN[e]} 報酬' for e in EVENTS) + ' | ' + ' | '.join(f'{EN[e]} 波動' for e in EVENTS) + ' |',
            '| --- ' * 7 + '|']
    for lv in levels:
        rows.append(f'| {lv:+d}% | ' + ' | '.join(f'{scale[(v, e)] * lv / 100:+.1f}' for v in ['ret', 'vol'] for e in EVENTS) + ' |')
    (rep / 'error_pp_conversion.md').write_text('\n'.join(rows) + '\n')
    print('\n'.join(rows))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    root = EXPERIMENT_ROOT / 'e1_tolerance'
    p.add_argument('--points', default=root / 'report_round3/tolerance_points.csv')
    p.add_argument('--failures', default=root / 'report_round3/generation_failures.csv')
    p.add_argument('--forecasts', default=root / 'generation/forecasts.csv')
    p.add_argument('--report', default=root / 'report_round3')
    p.add_argument('--test-dirs', nargs='+', default=[root / x for x in ('ppo', 'ppo_ext80', 'ppo_ext100')])
    p.add_argument('--metric', choices=['ratio', 'diff'], default='ratio',
                   help='ratio: per-seed (1+C)/(1+R), line at 1; diff: C-R in pp, line at 0')
    a = p.parse_args()
    main(a.points, a.failures, a.forecasts, a.report, a.test_dirs, a.metric)
