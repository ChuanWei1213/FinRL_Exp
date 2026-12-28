"""Analyst-error tolerance: limits from the real event test (rule written before any test result).

Per event x variable (ret / vol), effect(e) = 10-seed mean of paired C-R (pp, 21-day net return,
aligned21), with e=0 the E0 C at 600k. Limit on each side = first crossing of the threshold when
moving away from e=0, by linear interpolation between adjacent tested points.
Primary threshold 0 pp (C no worse than R); reference -1 pp.
Uncertainty: 2,000 bootstrap resamples of whole seeds (same resampled seeds for every point of an
event); 95% percentile interval of the crossing; resamples with no crossing inside the tested range
count as 'beyond range'.
Next-step rules: a side whose effect at the outermost tested point is still >= 0 is extended by 20
(underestimate side down to -80, overestimate side up to +100); a crossing between tested points a, b
gets the midpoint (at most 2 bisection rounds).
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
ZH = {'crash_2020': '2020 急跌', 'rebound_2020': '2020 反彈', 'bear_2022': '2022 熊市'}
EN = {'crash_2020': '2020 crash', 'rebound_2020': '2020 rebound', 'bear_2022': '2022 bear'}
VAR_EN = {'ret': 'return forecast error', 'vol': 'volatility forecast error'}
VAR_ZH = {'ret': '報酬', 'vol': '波動'}
THRESHOLDS = [0.0, -1.0]
N_BOOT = 2000
INK, INK2, GRID, ACCENT = '#0b0b0b', '#52514e', '#e4e3df', '#2a78d6'
plt.rcParams.update({'font.size': 9, 'axes.edgecolor': INK2, 'axes.labelcolor': INK2, 'xtick.color': INK2,
                     'ytick.color': INK2, 'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': .6,
                     'axes.spines.top': False, 'axes.spines.right': False, 'legend.frameon': False,
                     'figure.dpi': 150, 'savefig.bbox': 'tight'})


def tci(v):
    v = np.asarray(v, float)
    half = stats.t.ppf(.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))
    return v.mean(), v.mean() - half, v.mean() + half, int((v > 1e-12).sum())


def crossing(es, ys, threshold, side):
    """es ascending incl. 0; returns crossing e on `side` (-1 / +1), np.inf if none in range, np.nan if fails at 0."""
    i0 = int(np.flatnonzero(es == 0)[0])
    if ys[i0] < threshold:
        return np.nan
    order = range(i0, 0, -1) if side < 0 else range(i0, len(es) - 1)
    for i in order:
        j = i - 1 if side < 0 else i + 1
        if ys[j] < threshold:
            return es[i] + (threshold - ys[i]) * (es[j] - es[i]) / (ys[j] - ys[i])
    return side * np.inf


def load(outs):
    d = pd.concat([pd.read_csv(Path(o) / 'test_per_seed.csv') for o in outs], ignore_index=True)
    d = d[(d['mode'] == 'aligned21') & (d.period == 'first21')].copy()
    d['ret'] = 100 * d.net_return
    base = d[d.variable == 'ctl'].pivot_table(index=['event', 'seed'], columns='group', values='ret')
    rows = []
    for r in d[d.variable != 'ctl'].itertuples():
        rows.append({'event': r.event, 'variable': r.variable, 'error_pct': int(r.error_pct), 'seed': r.seed, 'C': r.ret,
                     'exposure': 100 * r.mean_stock_exposure})
    for (event, seed), b in base.iterrows():  # e = 0 is E0 C for both variables
        for variable in ('ret', 'vol'):
            rows.append({'event': event, 'variable': variable, 'error_pct': 0, 'seed': seed, 'C': b.C, 'exposure': np.nan})
    c = pd.DataFrame(rows).merge(base[['R', 'H']].reset_index(), on=['event', 'seed'])
    c['C_R'], c['C_H'] = c.C - c.R, c.C - c.H
    return c


def main(outs, gen_roots, report):
    rep = Path(report)
    rep.mkdir(parents=True, exist_ok=True)
    c = load(outs)
    import json
    gens = []
    for root in gen_roots:
        g = pd.read_csv(Path(root) / 'forecasts.csv')
        splits = [json.loads((Path(root) / 'conditions' / f / 'done.json').read_text())['splits'] for f in g.forecast_id]
        g['train_retained'] = [s['train']['retained'] for s in splits]
        g['generation_failed'] = [any(v['retained'] == 0 for v in s.values()) for s in splits]  # same rule as training
        gens.append(g)
    gen = pd.concat(gens, ignore_index=True)
    failed = gen[(gen.variable != 'ctl') & gen.generation_failed]
    failed_set = set(zip(failed.event, failed.variable, failed.error_pct))
    failed[['forecast_id', 'event', 'variable', 'error_pct']].to_csv(rep / 'generation_failures.csv', index=False)

    points = []
    for (event, variable, e), x in c.groupby(['event', 'variable', 'error_pct']):
        m, lo, hi, w = tci(x.C_R)
        mh, loh, hih, wh = tci(x.C_H)
        g = gen[(gen.event == event) & (gen.variable == variable) & (gen.error_pct == e)]
        points.append({'event': event, 'variable': variable, 'error_pct': e, 'C_mean': x.C.mean(),
                       'C_R_mean': m, 'C_R_lo': lo, 'C_R_hi': hi, 'C_R_wins': w,
                       'C_H_mean': mh, 'C_H_lo': loh, 'C_H_hi': hih, 'C_H_wins': wh,
                       'exposure_mean': x.exposure.mean(),
                       'train_paths': int(g.train_retained.iloc[0]) if len(g) else 800})
    points = pd.DataFrame(points).sort_values(['event', 'variable', 'error_pct'])
    points.to_csv(rep / 'tolerance_points.csv', index=False)

    rng = np.random.default_rng(20261129)
    limits = []
    for event in EVENTS:
        seeds = np.sort(c[c.event == event].seed.unique())
        boots = [rng.choice(seeds, len(seeds), replace=True) for _ in range(N_BOOT)]
        for variable in ('ret', 'vol'):
            x = c[(c.event == event) & (c.variable == variable)].pivot_table(index='seed', columns='error_pct', values='C_R')
            es = np.array(sorted(x.columns), float)
            ys = x.mean().reindex(es).to_numpy()
            for threshold in THRESHOLDS:
                for side in (-1, 1):
                    est = crossing(es, ys, threshold, side)
                    bs = np.array([crossing(es, x.loc[b].mean().reindex(es).to_numpy(), threshold, side) for b in boots])
                    finite = bs[np.isfinite(bs)]
                    outer = es[0] if side < 0 else es[-1]
                    limits.append({
                        'event': event, 'variable': variable, 'threshold_pp': threshold,
                        'side': 'under' if side < 0 else 'over', 'limit_pct': est,
                        'boot_lo': np.percentile(np.where(np.isfinite(bs), bs, side * 1e9), 2.5) if len(finite) else np.nan,
                        'boot_hi': np.percentile(np.where(np.isfinite(bs), bs, side * 1e9), 97.5) if len(finite) else np.nan,
                        'boot_share_beyond_range': float(np.mean(np.isinf(bs))),
                        'boot_share_fail_at_0': float(np.mean(np.isnan(bs))),
                        'effect_at_outer': float(ys[0] if side < 0 else ys[-1]), 'outer_tested_pct': outer,
                        'next_step': ('generation failed at %+d' % (outer + 20 * side) if np.isinf(est) and (event, variable, outer + 20 * side) in failed_set
                                      else 'extend to %+d' % (outer + 20 * side) if np.isinf(est) and abs(outer + 20 * side) <= (80 if side < 0 else 100)
                                      else 'beyond max tested' if np.isinf(est)
                                      else 'bisect' if np.isfinite(est) else 'fails at 0')})
    limits = pd.DataFrame(limits)
    limits.to_csv(rep / 'tolerance_limits.csv', index=False)

    # Figure: C-R vs forecast error, one panel per event x variable.
    fig, axes = plt.subplots(2, 3, figsize=(13, 6.4), sharex=True)
    for j, event in enumerate(EVENTS):
        for i, variable in enumerate(('ret', 'vol')):
            ax = axes[i, j]
            p = points[(points.event == event) & (points.variable == variable)]
            ax.fill_between(p.error_pct, p.C_R_lo, p.C_R_hi, color=ACCENT, alpha=.15, lw=0)
            ax.plot(p.error_pct, p.C_R_mean, color=ACCENT, lw=2)
            full = p.train_paths >= 800
            ax.plot(p.error_pct[full], p.C_R_mean[full], 'o', color=ACCENT, ms=6, mec='white', mew=1)
            ax.plot(p.error_pct[~full], p.C_R_mean[~full], 'o', color='white', ms=6, mec=ACCENT, mew=1.5)
            ax.axhline(0, color=INK2, lw=.9)
            ax.axhline(-1, color=INK2, lw=.7, ls=':')
            for s in (-1, 1):
                lim = limits[(limits.event == event) & (limits.variable == variable) & (limits.threshold_pp == 0)
                             & (limits.side == ('under' if s < 0 else 'over'))].iloc[0]
                if np.isfinite(lim.limit_pct):
                    ax.axvline(lim.limit_pct, color=INK, lw=.9, ls='--')
            ax.set_title(f'{EN[event]} · {VAR_EN[variable]}', loc='left', color=INK, fontsize=9.5)
            if i == 1:
                ax.set_xlabel('forecast error e (%)  predicted = actual × (1 + e)')
            if j == 0:
                ax.set_ylabel('C − R (pp)')
    fig.suptitle('C − R on the real event (21 days, all-cash start), mean and 95% t interval over 10 seeds; '
                 'hollow = fewer than 800 synthetic train paths; dashed = limit at 0 pp', x=.01, ha='left', fontsize=9, color=INK2)
    fig.tight_layout()
    fig.savefig(rep / 'fig_tolerance_curves.png'); plt.close(fig)

    def fmt_lim(r):
        if np.isnan(r.limit_pct):
            return '在 0 就未過'
        if np.isinf(r.limit_pct):
            return f'超出測試範圍（>{abs(r.outer_tested_pct):.0f}%）'
        lo, hi = sorted([r.boot_lo, r.boot_hi])
        b = lambda v: ('範圍外' if abs(v) >= 1e8 else f'{v:+.0f}%')
        return f'{r.limit_pct:+.0f}% [{b(lo)}, {b(hi)}]'
    md = ['## 可接受界線（門檻 0：C 不比 R 差；括號為 seed bootstrap 95% 區間）',
          '| 情境 | 變數 | 低估側下限 | 高估側上限 | 下一步 |', '| --- | --- | --- | --- | --- |']
    for event in EVENTS:
        for variable in ('ret', 'vol'):
            l = limits[(limits.event == event) & (limits.variable == variable) & (limits.threshold_pp == 0)].set_index('side')
            md.append(f"| {ZH[event]} | {VAR_ZH[variable]} | {fmt_lim(l.loc['under'])} | {fmt_lim(l.loc['over'])} | "
                      f"{l.loc['under'].next_step}／{l.loc['over'].next_step} |")
    md += ['', '## 參考門檻 −1 pp', '| 情境 | 變數 | 低估側 | 高估側 |', '| --- | --- | --- | --- |']
    for event in EVENTS:
        for variable in ('ret', 'vol'):
            l = limits[(limits.event == event) & (limits.variable == variable) & (limits.threshold_pp == -1)].set_index('side')
            md.append(f"| {ZH[event]} | {VAR_ZH[variable]} | {fmt_lim(l.loc['under'])} | {fmt_lim(l.loc['over'])} |")
    md += ['', '## 各點 C−R（百分點，[95% t 區間]，C 勝 seed 數／10；C−H 同格式）',
           '| 情境 | 變數 | 誤差 | C 報酬 | C−R | C−H | train 路徑 |', '| --- | --- | --- | --- | --- | --- | --- |']
    for r in points.itertuples():
        md.append(f'| {ZH[r.event]} | {VAR_ZH[r.variable]} | {r.error_pct:+d}% | {r.C_mean:+.2f} | '
                  f'{r.C_R_mean:+.2f} [{r.C_R_lo:+.2f}, {r.C_R_hi:+.2f}] {r.C_R_wins} | '
                  f'{r.C_H_mean:+.2f} [{r.C_H_lo:+.2f}, {r.C_H_hi:+.2f}] {r.C_H_wins} | {r.train_paths} |')
    (rep / 'tolerance_tables.md').write_text('\n'.join(md) + '\n')
    print('\n'.join(md[:9]))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', nargs='+', default=[str(EXPERIMENT_ROOT / 'e1_tolerance/ppo')])
    p.add_argument('--generation-root', nargs='+', default=[str(EXPERIMENT_ROOT / 'e1_tolerance/generation')])
    p.add_argument('--report', default=None, help='default: <first out>/report')
    a = p.parse_args()
    main(a.out, a.generation_root, a.report or str(Path(a.out[0]) / 'report'))
