"""Notion figures without anything based on the 2018-2019 validation period.

Drops the val-selected checkpoint rule, the real 2018-19 val reward and the synthetic
(2018/2019) val reward; keeps final32 / fixed-length checkpoints, training rollout reward
and the fixed train-sample reward. Reads existing results only; writes to report/final_only/.
"""
from __future__ import annotations
import importlib.util
from pathlib import Path
from finrl.experiments.timediff_paths import EXPERIMENT_ROOT
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
E1_OUT = EXPERIMENT_ROOT / 'e1_analysts/ppo'
LONG_OUT = EXPERIMENT_ROOT / 'e0_1m/ppo'


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


br = _load('build_report', HERE.parent / 'timediff_e1_analysts_20261122/build_report.py')
ar = _load('analyze_rewards', HERE / 'analyze_rewards.py')
et = _load('analyze_event_test', HERE / 'analyze_event_test.py')
EVENTS, EN, INK, INK2 = br.EVENTS, br.EN, br.INK, br.INK2


def e1_training(rep):
    t = pd.read_csv(E1_OUT / 'report/training_curves.csv')
    spec = [('R', 'E0', 'R', 'R'), ('H', 'E0', 'H', 'H'), ('C (E0)', 'E0', 'C', 'C_E0'), ('C (E1)', 'E1', 'C', 'C_E1'),
            ('D (E0)', 'E0', 'D', 'D_E0'), ('D (E1)', 'E1', 'D', 'D_E1')]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.4))
    for ax, event in zip(axes, EVENTS):
        for label, setting, group, key in spec:
            x = t[(t.event == event) & (t.group == group) & (t.setting == setting)]
            m = x.groupby(['seed', 'update'])['rollout'].mean().unstack('seed').mean(axis=1)
            ax.plot(m.index, m.values, color=br.COL[key], ls='--' if group == 'D' else '-', lw=1.8, label=label)
        ax.set_title(EN[event], loc='left', color=INK, fontsize=9.5)
        ax.set_xlabel('PPO update')
    axes[0].set_ylabel('training rollout reward (k+21 days)')
    axes[0].legend(fontsize=7.5, ncol=2)
    fig.tight_layout()
    fig.savefig(rep / 'fig2_training_curves.png'); plt.close(fig)


def e1_forest(rep):
    paired = pd.read_csv(E1_OUT / 'report/paired_effects.csv')
    comps = [('C-R', 'E0'), ('C-R', 'E1'), ('C-H', 'E0'), ('C-H', 'E1'), ('D-H', 'E0'), ('D-H', 'E1'),
             ('C(E1)-C(E0)', 'E1-E0'), ('D(E1)-D(E0)', 'E1-E0')]
    color = {'E0': br.COL['C_E0'], 'E1': br.COL['C_E1'], 'E1-E0': INK}
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), sharey=True)
    for ax, event in zip(axes, EVENTS):
        d = paired[(paired.selection == 'final32') & (paired['mode'] == 'aligned21') & (paired.event == event)]
        for y, (comp, setting) in enumerate(comps):
            r = d[(d.comparison == comp) & (d.setting == setting)].iloc[0]
            ax.plot([r.ci_low, r.ci_high], [y, y], color=color[setting], lw=2, solid_capstyle='round')
            ax.scatter(r.mean_pp, y, s=36, color=color[setting], edgecolor='white', lw=1.2, zorder=3)
        ax.axvline(0, color=INK2, lw=.8)
        ax.set_yticks(range(len(comps)), [f'{c} [{s}]' for c, s in comps])
        ax.set_title(f'{EN[event]} · final32 (258k)', loc='left', color=INK, fontsize=9.5)
        ax.set_xlabel('paired difference (pp, first 21 days)')
    axes[0].invert_yaxis()
    fig.suptitle('Paired seed differences, mean and 95% t interval over 10 seeds (E1: 5 analysts averaged within seed)',
                 x=0.01, ha='left', fontsize=9, color=INK2)
    fig.tight_layout()
    fig.savefig(rep / 'fig3_paired_effects.png'); plt.close(fig)


def e1_per_analyst(rep):
    per = pd.read_csv(E1_OUT / 'report/per_analyst_effects.csv')
    marker = {'crash_2020': 'o', 'rebound_2020': 's', 'bear_2022': '^'}
    fig, ax = plt.subplots(figsize=(6.2, 3.8))
    d = per[(per.selection == 'final32') & (per['mode'] == 'aligned21') & (per.comparison == 'C-H')]
    for k, event in enumerate(EVENTS):
        e = d[d.event == event]
        ax.errorbar(e.return_error_pp, e.mean_pp, yerr=[e.mean_pp - e.ci_low, e.ci_high - e.mean_pp], fmt=marker[event],
                    color=br.ANALYST_COL[k], ms=6, mec='white', capsize=0, lw=1.2, label=EN[event])
        for _, r in e.iterrows():
            ax.annotate(f'f{r.analyst}', (r.return_error_pp, r.mean_pp), xytext=(4, 3), textcoords='offset points',
                        fontsize=7, color=INK2)
    ax.axhline(0, color=INK2, lw=.8); ax.axvline(0, color=INK2, lw=.8, ls=':')
    ax.set_title('C(E1) − H per analyst · final32 (258k)', loc='left', color=INK, fontsize=9.5)
    ax.set_xlabel('analyst return error: predicted − realized (pp)')
    ax.set_ylabel('C − H (pp, first 21 days)')
    ax.legend(fontsize=7.5)
    fig.savefig(rep / 'fig4_per_analyst.png'); plt.close(fig)


def e1_wealth(daily, rep, value, fname, ylabel):
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.4))
    for ax, event in zip(axes, EVENTS):
        e = daily[(daily.selection == 'final32') & (daily.event == event)]
        for label, setting, group, key, ls in br.series_spec():
            x = e[(e.setting == setting) & (e.group == group)]
            per_seed = x.groupby(['seed', 'date'])[value].mean().unstack('date')
            per_seed.insert(0, 'start', 1.0 if value == 'wealth' else 0.0)
            m, s = per_seed.mean(), per_seed.std(ddof=1).fillna(0)
            t = np.arange(len(m))
            y = 100 * m if value != 'wealth' else m
            ax.plot(t, y, color=br.COL[key], ls=ls, lw=1.6 if ls == '--' else 2, label=label)
            if group != 'equal_weight':
                sc = 100 * s if value != 'wealth' else s
                ax.fill_between(t, y - sc, y + sc, color=br.COL[key], alpha=.10, lw=0)
        if value == 'wealth':
            ax.axhline(1, color=br.COL['cash'], lw=1.4, ls=':', label='Cash')
        ax.set_title(f'{EN[event]} · final32 (258k)', loc='left', color=INK, fontsize=9.5)
        ax.set_xlabel('trading day of event')
    axes[0].set_ylabel(ylabel)
    axes[0].legend(fontsize=7.5, ncol=2)
    fig.tight_layout()
    fig.savefig(rep / fname); plt.close(fig)


def long_curves(rep):
    s = pd.read_csv(LONG_OUT / 'report/reward_summary.csv')
    metrics = ar.METRICS[:2]  # rollout, fixed_train
    fig, axes = plt.subplots(2, 3, figsize=(13, 6.4), sharex=True)
    for i, (m, label) in enumerate(metrics):
        for j, event in enumerate(EVENTS):
            ax = axes[i, j]
            for group in ar.GROUPS:
                x = s[(s.event == event) & (s.group == group)].dropna(subset=[f'{m}_mean'])
                ax.plot(x.steps / 1e3, x[f'{m}_mean'], color=ar.COL[group], ls=ar.LS[group], lw=1.6)
                if group != 'D':
                    ax.fill_between(x.steps / 1e3, x[f'{m}_mean'] - x[f'{m}_std'], x[f'{m}_mean'] + x[f'{m}_std'],
                                    color=ar.COL[group], alpha=.10, lw=0)
            for step, txt in ((32, '258k'), (74, '600k')):
                ax.axvline(step * ar.BATCH / 1e3, color=INK2, lw=.8, ls=':')
                if i == 0:
                    ax.text(step * ar.BATCH / 1e3, 1.0, f' {txt}', transform=ax.get_xaxis_transform(), fontsize=7, color=INK2, va='top')
            if i == 0:
                ax.set_title(EN[event], loc='left', color=INK, fontsize=10)
            if j == 0:
                ax.set_ylabel(label)
            if i == 1:
                ax.set_xlabel('PPO steps (thousands)')
    handles = [Line2D([], [], color=ar.COL[g], ls=ar.LS[g], lw=2, label=g) for g in ar.GROUPS]
    fig.legend(handles=handles, loc='lower center', ncol=4, bbox_to_anchor=(.5, -.02))
    fig.suptitle('E0 to ~1M steps: mean over 10 seeds (band = ±1 seed sd; D without band). Rewards = 100 x log wealth ratio after 0.25% fees. '
                 'Each panel has its own y range.', x=.01, ha='left', fontsize=9, color=INK2)
    fig.tight_layout(rect=(0, .03, 1, .97))
    fig.savefig(rep / 'fig7_reward_curves_1m.png'); plt.close(fig)


# Previous E0 Notion report (original machine), final32 = 258k: (mean, ci_low, ci_high); C-R published as mean only.
PRIOR_258K = {
    'crash_2020': {'C-R': (6.78, None, None), 'C-H': (8.42, 3.68, 13.16), 'D-R': (7.68, 3.27, 12.09), 'D-H': (9.32, 4.55, 14.08)},
    'rebound_2020': {'C-R': (5.73, None, None), 'C-H': (6.12, 3.12, 9.11), 'D-R': (4.17, 0.74, 7.60), 'D-H': (4.56, 0.32, 8.80)},
    'bear_2022': {'C-R': (2.64, None, None), 'C-H': (2.04, 0.86, 3.22), 'D-R': (2.38, 0.49, 4.28), 'D-H': (1.78, 0.19, 3.37)},
}
PRIOR_COL = '#9a9893'


def long_event_test(rep):
    paired = pd.read_csv(LONG_OUT / 'report/event_test_paired.csv')
    # 258k shown only from the previous E0 report (local 258k rerun omitted at the user's request).
    sel = ['prior258k', 'final600k', 'final1M']
    labels = ['258k (previous E0 report)', '600k', '1M']
    colors = {'prior258k': PRIOR_COL, **et.SEL_COL}
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.0), sharey=True)
    for ax, event in zip(axes, EVENTS):
        for i, (a, b) in enumerate(et.PAIRS):
            for k, s in enumerate(sel):
                y = i + (k - 1) * .22
                if s == 'prior258k':
                    mean, lo, hi = PRIOR_258K[event][f'{a}-{b}']
                else:
                    r = paired[(paired.event == event) & (paired.selection == s) & (paired.comparison == f'{a}-{b}')].iloc[0]
                    mean, lo, hi = r.mean_pp, r.ci_low, r.ci_high
                if lo is not None:
                    ax.plot([lo, hi], [y, y], color=colors[s], lw=2, solid_capstyle='round')
                ax.plot(mean, y, 'o' if lo is not None else 'D', color=colors[s], ms=6, mec='white', mew=1)
        ax.axvline(0, color=INK2, lw=.8)
        ax.set_yticks(range(len(et.PAIRS)), [f'{a} − {b}' for a, b in et.PAIRS])
        ax.set_title(EN[event], loc='left', color=INK, fontsize=10)
        ax.set_xlabel('paired difference in 21-day return (pp)')
    axes[0].invert_yaxis()
    handles = [plt.Line2D([], [], color=colors[s], marker='o', lw=2, label=l) for s, l in zip(sel, labels)]
    handles.append(plt.Line2D([], [], color=PRIOR_COL, marker='D', ls='', label='previous report, mean only (no CI published)'))
    fig.legend(handles=handles, loc='lower center', ncol=4, bbox_to_anchor=(.5, -.08), fontsize=8)
    fig.suptitle('Real event test (first 21 event days, all-cash start): paired difference, mean and 95% CI over 10 seeds',
                 x=.01, ha='left', fontsize=9, color=INK2)
    fig.tight_layout()
    fig.savefig(rep / 'fig9_event_test_by_length.png'); plt.close(fig)


def main():
    rep1 = E1_OUT / 'report/final_only'
    rep2 = LONG_OUT / 'report/final_only'
    rep1.mkdir(exist_ok=True); rep2.mkdir(exist_ok=True)
    e1_training(rep1)
    e1_forest(rep1)
    e1_per_analyst(rep1)
    daily = br.load_daily(E1_OUT)
    e1_wealth(daily, rep1, 'wealth', 'fig5_real_test_wealth.png', 'wealth (start = 1)')
    e1_wealth(daily, rep1, 'end_stock_exposure', 'fig6_real_test_exposure.png', 'stock exposure (%)')
    long_curves(rep2)
    long_event_test(rep2)
    print(sorted(p.name for p in rep1.iterdir()), sorted(p.name for p in rep2.iterdir()))


if __name__ == '__main__':
    main()
