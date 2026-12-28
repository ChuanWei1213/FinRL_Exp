"""Figure 1-1 with forecast errors in historical standard deviations (exploratory display, no new runs).

x = forecast error / historical SD of that variable, so one unit of return error and one unit of volatility error are
equally unusual relative to history and the two curves' slopes can be compared directly:
    return:     (|predicted| - |actual|) / SD_ret = |actual return| * e / SD_ret   (negative = magnitude under-stated)
    volatility: (predicted - actual) / SD_vol     = actual vol * e / SD_vol
SD_ret, SD_vol = sample SD of the equal-weight Dow 10 21-day return and annualized volatility over every 21-day window
inside the training period 2005-01-01..2017-12-31 (same scenario_generation statistic as the forecasts; no test data).
y = C - R in pp (same numbers as figures 1 and 1-1).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from finrl.experiments.timediff_paths import EXPERIMENT_ROOT, TIMEDIFF_ROOT

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from figure_relative_layouts import EVENTS, EN, VAR_COL, VAR_STYLE, VAR_EN, INK, INK2, GRID, NOTE  # same style

TIMEDIFF = TIMEDIFF_ROOT


def historical_sd(start='2005-01-01', end='2017-12-31'):
    sys.path.insert(0, str(TIMEDIFF))
    from data_provider.dow10_cond import CLOSE_INDICES, PRED_LEN, load_features, portfolio_statistics
    _, f = load_features(TIMEDIFF / 'datasets/dow10/prices_2004.csv')
    pos = np.where((f.index >= start) & (f.index <= end))[0]
    stats = np.array([portfolio_statistics(f.iloc[s:s + PRED_LEN, CLOSE_INDICES].to_numpy())
                      for s in range(pos[0], pos[-1] - PRED_LEN + 2)]) * 100
    return {'period': [start, end], 'window_days': int(PRED_LEN), 'windows': int(len(stats)),
            'sd_return_pp': float(stats[:, 0].std(ddof=1)), 'sd_volatility_pp': float(stats[:, 1].std(ddof=1)),
            'mean_return_pct': float(stats[:, 0].mean()), 'mean_volatility_pct': float(stats[:, 1].mean())}


def main(points, failures, forecasts, report):
    rep = Path(report)
    sd = historical_sd()
    (rep / 'historical_sd.json').write_text(json.dumps(sd, indent=1))
    actual = pd.read_csv(forecasts).drop_duplicates('event').set_index('event')
    unit = {(e, 'ret'): 100 * abs(actual.loc[e, 'actual_return']) / sd['sd_return_pp'] for e in EVENTS}
    unit |= {(e, 'vol'): 100 * actual.loc[e, 'actual_volatility'] / sd['sd_volatility_pp'] for e in EVENTS}
    pts, fail = pd.read_csv(points), pd.read_csv(failures)
    for d in (pts, fail):
        d['error_sd'] = [unit[(e, v)] * p / 100 for e, v, p in zip(d.event, d.variable, d.error_pct)]
    pts.sort_values(['event', 'variable', 'error_pct']).to_csv(rep / 'tolerance_points_sd.csv', index=False)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
    for ax, event in zip(axes, EVENTS):
        for var in ['ret', 'vol']:
            ls, mk = VAR_STYLE[var]
            col = VAR_COL[var]
            p = pts[(pts.event == event) & (pts.variable == var)].sort_values('error_sd')
            ax.fill_between(p.error_sd, p.C_R_lo, p.C_R_hi, color=col, alpha=.12, lw=0)
            ax.plot(p.error_sd, p.C_R_mean, ls, color=col, lw=2, label=VAR_EN[var])
            full = p.train_paths >= 800
            ax.plot(p.error_sd[full], p.C_R_mean[full], mk, color=col, mec='white', mew=1, ms=6)
            ax.plot(p.error_sd[~full], p.C_R_mean[~full], mk, color='white', mec=col, mew=1.5, ms=6)
            f = fail[(fail.event == event) & (fail.variable == var)]
            ax.plot(f.error_sd, np.zeros(len(f)), 'x', color=col, mew=2, ms=8)
        ax.axhline(0, color=INK2, lw=.9)
        ax.axvline(0, color=GRID, lw=1.2, zorder=0)
        lo, hi = ax.get_xlim()
        step = .5 if hi - lo < 4 else 1
        ax.set_xticks(np.arange(np.ceil(lo / step) * step, hi + 1e-9, step))
        ax.set_title(f"{EN[event]}   (−80% = return −{0.8 * unit[(event, 'ret')]:.1f} SD, "
                     f"volatility −{0.8 * unit[(event, 'vol')]:.1f} SD)", loc='left', color=INK, fontsize=10)
        ax.set_xlabel('forecast error in historical SDs   − = under-stated')
    axes[0].set_ylabel('C − R (pp)')
    axes[2].legend(loc='lower right')
    fig.suptitle(f"C − R vs forecast error in historical standard deviations (2005–2017 21-day windows: "
                 f"SD return {sd['sd_return_pp']:.2f} pp, SD volatility {sd['sd_volatility_pp']:.2f} pp); " + NOTE,
                 x=.01, ha='left', fontsize=9, color=INK2)
    fig.tight_layout()
    fig.savefig(rep / 'fig_tolerance_by_event_sd.png'); plt.close(fig)
    print(json.dumps(sd, indent=1))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    root = EXPERIMENT_ROOT / 'e1_tolerance'
    p.add_argument('--points', default=root / 'report_round3/tolerance_points.csv')
    p.add_argument('--failures', default=root / 'report_round3/generation_failures.csv')
    p.add_argument('--forecasts', default=root / 'generation/forecasts.csv')
    p.add_argument('--report', default=root / 'report_round3')
    a = p.parse_args()
    main(a.points, a.failures, a.forecasts, a.report)
