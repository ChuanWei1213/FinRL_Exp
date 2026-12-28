"""Real event test (aligned21: first 21 event days, all-cash start) of the E0 1M run at fixed lengths.

Selections: final258k (update 32 = original final32), final600k (update 74), final1M (update 124).
Reference: the original E0 best_validation result (E1 run, same seeds/models up to update 32).
Return = 100 x net 21-day return (pp). Pairing within event and PPO seed; t interval over 10 seeds.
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
ZH = {'crash_2020': '2020 急跌', 'rebound_2020': '2020 反彈', 'bear_2022': '2022 熊市'}
SEL = ['best_validation', 'final258k', 'final600k', 'final1M']
SEL_ZH = {'best_validation': '原 best_val（≤258k）', 'final258k': '258k', 'final600k': '600k', 'final1M': '1M'}
PAIRS = [('C', 'R'), ('C', 'H'), ('D', 'R'), ('D', 'H')]
GROUPS = ['R', 'H', 'C', 'D', 'equal_weight', 'cash']
SEL_COL = {'best_validation': '#9a9893', 'final258k': '#2a78d6', 'final600k': '#eb6834', 'final1M': '#1baf7a'}
INK, INK2, GRID = '#0b0b0b', '#52514e', '#e4e3df'
plt.rcParams.update({'font.size': 9, 'axes.edgecolor': INK2, 'axes.labelcolor': INK2, 'xtick.color': INK2,
                     'ytick.color': INK2, 'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': .6,
                     'axes.spines.top': False, 'axes.spines.right': False, 'legend.frameon': False,
                     'figure.dpi': 150, 'savefig.bbox': 'tight'})


def ci(v):
    v = np.asarray(v, float)
    half = stats.t.ppf(.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))
    return v.mean(), v.mean() - half, v.mean() + half, int((v > 1e-12).sum()), int((v < -1e-12).sum())


def load(out, e1_out):
    m = pd.read_csv(Path(out) / 'test_per_seed.csv')
    ref = pd.read_csv(Path(e1_out) / 'test_per_seed.csv')
    ref = ref[(ref.setting == 'E0') & (ref['mode'] == 'aligned21')]
    # final258k must reproduce the E1 run's final32 exactly (same checkpoint files' contents).
    a = m[m.selection == 'final258k'].set_index(['case', 'seed', 'group']).net_return
    b = ref[ref.selection == 'final32'].set_index(['case', 'seed', 'group']).net_return.reindex(a.index)
    check = {'rows': len(a), 'max_abs_diff_net_return_vs_E1_final32': float(np.max(np.abs(a - b)))}
    d = pd.concat([m, ref[ref.selection == 'best_validation']], ignore_index=True)
    d = d[(d['mode'] == 'aligned21') & (d.period == 'first21')].copy()
    d['ret'] = 100 * d.net_return
    d['mdd'] = 100 * d.max_drawdown
    d['exposure'] = 100 * d.mean_stock_exposure
    return d, check


def main(out, e1_out):
    rep = Path(out) / 'report'
    rep.mkdir(exist_ok=True)
    d, check = load(out, e1_out)
    d.to_csv(rep / 'event_test_per_seed.csv', index=False)

    level = d.groupby(['event', 'selection', 'group'])[['ret', 'mdd', 'sharpe', 'exposure']].agg(['mean', 'std']).reset_index()
    level.columns = ['_'.join(c).strip('_') for c in level.columns]
    level.to_csv(rep / 'event_test_levels.csv', index=False)

    rows = []
    for (event, sel), x in d.groupby(['event', 'selection']):
        w = x.pivot_table(index='seed', columns='group', values='ret')
        for a, b in PAIRS:
            mean, lo, hi, win, loss = ci(w[a] - w[b])
            rows.append({'event': event, 'selection': sel, 'comparison': f'{a}-{b}', 'mean_pp': mean,
                         'ci_low': lo, 'ci_high': hi, 'seed_wins': win, 'seed_losses': loss})
    for event in EVENTS:  # same group, longer training minus 258k
        w = d[d.event == event].pivot_table(index='seed', columns=['group', 'selection'], values='ret')
        for g in ['R', 'H', 'C', 'D']:
            for sel in ['final600k', 'final1M']:
                mean, lo, hi, win, loss = ci(w[(g, sel)] - w[(g, 'final258k')])
                rows.append({'event': event, 'selection': sel, 'comparison': f'{g}({sel})-{g}(258k)', 'mean_pp': mean,
                             'ci_low': lo, 'ci_high': hi, 'seed_wins': win, 'seed_losses': loss})
    paired = pd.DataFrame(rows)
    paired.to_csv(rep / 'event_test_paired.csv', index=False)

    # Figure: paired effects (pp) with 95% CI, one panel per event.
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6), sharey=True)
    for j, event in enumerate(EVENTS):
        ax = axes[j]
        for i, (a, b) in enumerate(PAIRS):
            for k, sel in enumerate(SEL):
                r = paired[(paired.event == event) & (paired.selection == sel) & (paired.comparison == f'{a}-{b}')].iloc[0]
                y = i + (k - 1.5) * .18
                ax.plot([r.ci_low, r.ci_high], [y, y], color=SEL_COL[sel], lw=2, solid_capstyle='round')
                ax.plot(r.mean_pp, y, 'o', color=SEL_COL[sel], ms=6, mec='white', mew=1)
        ax.axvline(0, color=INK2, lw=.8)
        ax.set_yticks(range(len(PAIRS)), [f'{a} − {b}' for a, b in PAIRS])
        ax.invert_yaxis()
        ax.set_title(EN[event], loc='left', color=INK, fontsize=10)
        ax.set_xlabel('paired difference in 21-day return (pp)')
    handles = [plt.Line2D([], [], color=SEL_COL[s], marker='o', lw=2, label=l) for s, l in
               zip(SEL, ['best_validation (original, ≤258k)', '258k (final32)', '600k', '1M'])]
    fig.legend(handles=handles, loc='lower center', ncol=4, bbox_to_anchor=(.5, -.08))
    fig.suptitle('Real event test (first 21 event days, all-cash start): paired difference, mean and 95% CI over 10 seeds',
                 x=.01, ha='left', fontsize=9, color=INK2)
    fig.tight_layout()
    fig.savefig(rep / 'fig3_event_test_by_length.png'); plt.close(fig)

    md = ['## 真實事件 test：各組 21 日報酬（%，10 seeds 平均 ± sd）']
    for event in EVENTS:
        md.append(f'### {ZH[event]}'); md.append('| 組別 | ' + ' | '.join(SEL_ZH[s] for s in SEL) + ' |\n| --- |' + ' --- |' * len(SEL))
        for g in GROUPS:
            cells = []
            for s in SEL:
                x = level[(level.event == event) & (level.selection == s) & (level.group == g)]
                cells.append(f'{x.ret_mean.iloc[0]:.2f} ± {x.ret_std.iloc[0]:.2f}' if len(x) else '–')
            md.append(f'| {g} | ' + ' | '.join(cells) + ' |')
    md.append('## 平均持股比例（%）')
    md.append('| 情境 | 組別 | ' + ' | '.join(SEL_ZH[s] for s in SEL) + ' |\n| --- | --- |' + ' --- |' * len(SEL))
    for event in EVENTS:
        for g in ['R', 'H', 'C', 'D']:
            md.append(f'| {ZH[event]} | {g} | ' + ' | '.join(
                f"{level[(level.event == event) & (level.selection == s) & (level.group == g)].exposure_mean.iloc[0]:.0f}" for s in SEL) + ' |')
    md.append('## 配對差異（pp，95% CI，seed 勝/負）')
    md.append('| 情境 | 比較 | ' + ' | '.join(SEL_ZH[s] for s in SEL) + ' |\n| --- | --- |' + ' --- |' * len(SEL))
    fmt = lambda r: f'{r.mean_pp:+.2f} [{r.ci_low:+.2f}, {r.ci_high:+.2f}] {r.seed_wins}/{r.seed_losses}'
    for event in EVENTS:
        for a, b in PAIRS:
            md.append(f'| {ZH[event]} | {a}−{b} | ' + ' | '.join(
                fmt(paired[(paired.event == event) & (paired.selection == s) & (paired.comparison == f'{a}-{b}')].iloc[0]) for s in SEL) + ' |')
    md.append('## 同一組練更久 − 258k（pp，95% CI，seed 勝/負）')
    md.append('| 情境 | 組別 | 600k − 258k | 1M − 258k |\n| --- | --- | --- | --- |')
    for event in EVENTS:
        for g in ['R', 'H', 'C', 'D']:
            md.append(f'| {ZH[event]} | {g} | ' + ' | '.join(
                fmt(paired[(paired.event == event) & (paired.comparison == f'{g}({s})-{g}(258k)')].iloc[0]) for s in ['final600k', 'final1M']) + ' |')
    md.append(f'\n重現檢查（258k 對 E1 run 的 final32）：{check}')
    (rep / 'event_test_tables.md').write_text('\n'.join(f'\n{x}\n' if x.startswith('#') else x for x in md).strip() + '\n')
    print(check)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--out', default=str(EXPERIMENT_ROOT / 'e0_1m/ppo'))
    p.add_argument('--e1-out', default=str(EXPERIMENT_ROOT / 'e1_analysts/ppo'))
    a = p.parse_args()
    main(a.out, a.e1_out)
