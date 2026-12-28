"""Four-corner check: return AND volatility forecast wrong at the same time (rule fixed before results).

Sets: A = extreme levels (crash r±80 v±80; rebound r-80/+60 v±80; bear r±80 v-60/+80),
      B = ±40% everywhere. Same C training/test as the single-variable sweep.
Per corner: paired C-R over 10 seeds (pp, aligned21), mean, 95% t interval, wins; C-H likewise.
Pass (primary) = mean C-R >= 0; also reported: lower bound > 0 (significant) and mean >= -1 (reference).
For comparison each corner lists the single-variable C-R at its return-only and volatility-only points.
A corner with 0 retained paths in any split is a generation failure (not trained).
"""
from __future__ import annotations

import argparse
import json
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
SET_COL = {'A': '#eb6834', 'B': '#2a78d6'}
INK, INK2, GRID = '#0b0b0b', '#52514e', '#e4e3df'
plt.rcParams.update({'font.size': 9, 'axes.edgecolor': INK2, 'axes.labelcolor': INK2, 'xtick.color': INK2,
                     'ytick.color': INK2, 'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': .6,
                     'axes.spines.top': False, 'axes.spines.right': False, 'legend.frameon': False,
                     'figure.dpi': 150, 'savefig.bbox': 'tight'})


def tci(v):
    v = np.asarray(v, float)
    half = stats.t.ppf(.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))
    return v.mean(), v.mean() - half, v.mean() + half, int((v > 1e-12).sum())


def main(out, gen_root, base_out, single_points, report):
    rep = Path(report)
    rep.mkdir(parents=True, exist_ok=True)
    gen = pd.read_csv(Path(gen_root) / 'forecasts.csv')
    splits = [json.loads((Path(gen_root) / 'conditions' / f / 'done.json').read_text())['splits'] for f in gen.forecast_id]
    gen['train_paths'] = [s['train']['retained'] for s in splits]
    gen['generation_failed'] = [any(v['retained'] == 0 for v in s.values()) for s in splits]
    base = pd.read_csv(Path(base_out) / 'test_per_seed.csv')
    base = base[base.variable == 'ctl'].assign(ret=lambda x: 100 * x.net_return).pivot_table(index=['event', 'seed'], columns='group', values='ret')
    test = pd.read_csv(Path(out) / 'test_per_seed.csv') if (Path(out) / 'test_per_seed.csv').exists() else pd.DataFrame(columns=['forecast_id'])
    single = pd.read_csv(single_points).set_index(['event', 'variable', 'error_pct'])

    rows = []
    for g in gen.itertuples():
        row = {'forecast_id': g.forecast_id, 'event': g.event, 'set': g.corner_set, 'ret_error_pct': g.ret_error_pct,
               'vol_error_pct': g.vol_error_pct, 'predicted_return': g.predicted_return, 'predicted_volatility': g.predicted_volatility,
               'train_paths': g.train_paths, 'generation_failed': g.generation_failed,
               'single_ret_only_C_R': single.C_R_mean.get((g.event, 'ret', g.ret_error_pct), np.nan),
               'single_vol_only_C_R': single.C_R_mean.get((g.event, 'vol', g.vol_error_pct), np.nan)}
        x = test[test.forecast_id == g.forecast_id]
        if len(x):
            x = x.assign(ret=100 * x.net_return).set_index('seed').ret
            b = base.loc[g.event]
            m, lo, hi, w = tci(x - b.R.reindex(x.index))
            mh, loh, hih, wh = tci(x - b.H.reindex(x.index))
            row.update({'C_mean': x.mean(), 'C_R_mean': m, 'C_R_lo': lo, 'C_R_hi': hi, 'C_R_wins': w,
                        'C_H_mean': mh, 'C_H_lo': loh, 'C_H_hi': hih, 'C_H_wins': wh,
                        'pass_mean_ge_0': m >= 0, 'significant_lo_gt_0': lo > 0, 'pass_mean_ge_minus1': m >= -1})
        rows.append(row)
    res = pd.DataFrame(rows)
    res.to_csv(rep / 'corner_results.csv', index=False)

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), sharey=False)
    for ax, event in zip(axes, EVENTS):
        r = res[res.event == event].reset_index(drop=True)
        labels = []
        for i, q in r.iterrows():
            labels.append(f"{q['set']}: r{q.ret_error_pct:+d}% v{q.vol_error_pct:+d}%")
            if q.generation_failed:
                ax.text(0, i, 'generation failed', va='center', ha='center', color=INK2, fontsize=8)
                continue
            col = SET_COL[q['set']]
            ax.plot([q.C_R_lo, q.C_R_hi], [i, i], color=col, lw=2, solid_capstyle='round')
            ax.plot(q.C_R_mean, i, 'o' if q.train_paths >= 800 else 'o', color=col if q.train_paths >= 800 else 'white',
                    mec=col, mew=1.5, ms=6)
        ax.axvline(0, color=INK2, lw=.9)
        ax.set_yticks(range(len(r)), labels)
        ax.invert_yaxis()
        ax.set_title(EN[event], loc='left', color=INK, fontsize=10)
        ax.set_xlabel('C − R (pp, 21-day return)')
    fig.suptitle('Four-corner check: return and volatility forecast both wrong; mean and 95% t interval over 10 seeds '
                 '(orange = set A extreme, blue = set B ±40%, hollow = fewer than 800 paths)', x=.01, ha='left', fontsize=9, color=INK2)
    fig.tight_layout()
    fig.savefig(rep / 'fig_corners.png'); plt.close(fig)

    md = ['## 四角驗證（報酬與波動同時錯）：C−R（百分點，[95% t 區間]，C 勝 seed 數／10）',
          '| 情境 | 組 | 報酬誤差 | 波動誤差 | 預測（報酬／波動） | C−R | 判定 | 只錯報酬 | 只錯波動 | train 路徑 |',
          '| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |']
    for q in res.itertuples():
        pred = f'{100 * q.predicted_return:+.1f}%／{100 * q.predicted_volatility:.1f}%'
        if q.generation_failed:
            cr, verdict = '—', '生成失敗'
        else:
            cr = f'{q.C_R_mean:+.2f} [{q.C_R_lo:+.2f}, {q.C_R_hi:+.2f}] {int(q.C_R_wins)}'
            verdict = ('通過・顯著' if q.significant_lo_gt_0 else '通過（區間含 0）') if q.pass_mean_ge_0 else '未通過'
        f = lambda v: '—' if pd.isna(v) else f'{v:+.2f}'
        md.append(f'| {ZH[q.event]} | {q.set} | {q.ret_error_pct:+d}% | {q.vol_error_pct:+d}% | {pred} | {cr} | {verdict} | '
                  f'{f(q.single_ret_only_C_R)} | {f(q.single_vol_only_C_R)} | {q.train_paths} |')
    (rep / 'corner_tables.md').write_text('\n'.join(md) + '\n')
    print('\n'.join(md))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', default=str(EXPERIMENT_ROOT / 'e1_tolerance/ppo_corners'))
    p.add_argument('--generation-root', default=str(EXPERIMENT_ROOT / 'e1_tolerance/generation_corners'))
    p.add_argument('--base-out', default=str(EXPERIMENT_ROOT / 'e1_tolerance/ppo'))
    p.add_argument('--single-points', default=str(EXPERIMENT_ROOT / 'e1_tolerance/report_round3/tolerance_points.csv'))
    p.add_argument('--report', default=str(EXPERIMENT_ROOT / 'e1_tolerance/report_corners'))
    a = p.parse_args()
    main(a.out, a.generation_root, a.base_out, a.single_points, a.report)
