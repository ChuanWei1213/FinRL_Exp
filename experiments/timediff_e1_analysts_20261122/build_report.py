"""Figures and Markdown tables for the E1 (imperfect analyst) Notion report.

Reads the finished run (test_per_seed.csv, test/*/daily.csv.gz, jobs/*) plus summarize.py's
report/*.csv, and writes report/fig*.png and report/tables.md. Does not train or evaluate.
"""
from __future__ import annotations
import argparse, json
from pathlib import Path
from finrl.experiments.timediff_paths import EXPERIMENT_ROOT
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

EVENTS = ['crash_2020', 'rebound_2020', 'bear_2022']
ZH = {'crash_2020': '2020 急跌', 'rebound_2020': '2020 反彈', 'bear_2022': '2022 熊市'}
EN = {'crash_2020': '2020 crash', 'rebound_2020': '2020 rebound', 'bear_2022': '2022 bear'}
SEL = {'best_validation': 'val-selected', 'final32': 'final32'}
# reference categorical palette (fixed order), neutral for baselines
COL = {'R': '#2a78d6', 'H': '#eb6834', 'C_E0': '#1baf7a', 'C_E1': '#6250d6',
       'D_E0': '#1baf7a', 'D_E1': '#6250d6', 'EW': '#8a8984', 'cash': '#c3c2b7'}
ANALYST_COL = ['#2a78d6', '#eb6834', '#1baf7a', '#e34948', '#6250d6']
ANALYST_MARK = ['o', 's', '^', 'D', 'v']
INK, INK2, GRID = '#0b0b0b', '#52514e', '#e4e3df'

plt.rcParams.update({'font.size': 9, 'axes.edgecolor': INK2, 'axes.labelcolor': INK2, 'xtick.color': INK2,
                     'ytick.color': INK2, 'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': .6,
                     'axes.spines.top': False, 'axes.spines.right': False, 'legend.frameon': False,
                     'lines.linewidth': 2, 'figure.dpi': 150, 'savefig.bbox': 'tight'})


def fmt(x, nd=2, sign=True):
    return 'nan' if pd.isna(x) else (f'{x:+.{nd}f}' if sign else f'{x:.{nd}f}')


def series_spec():
    return [('R', 'E0', 'R', 'R', '-'), ('H', 'E0', 'H', 'H', '-'),
            ('C (E0)', 'E0', 'C', 'C_E0', '-'), ('C (E1)', 'E1', 'C', 'C_E1', '-'),
            ('Equal weight', 'E0', 'equal_weight', 'EW', '--')]


def fig_generation(gen, rep):
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
    for ax, event in zip(axes, EVENTS):
        e0 = pd.read_csv(gen / 'f0' / f'{event}_E0_f0' / 'train' / 'candidates.csv')
        ax.scatter(100 * e0.generated_return[e0.retained], 100 * e0.generated_volatility[e0.retained],
                   s=3, color='#c3c2b7', alpha=.5, lw=0, label='E0 retained', zorder=1)
        for a in range(5):
            c = pd.read_csv(gen / f'f{a}' / f'{event}_E1_f{a}' / 'train' / 'candidates.csv')
            kept = c[c.retained]
            ax.scatter(100 * kept.generated_return, 100 * kept.generated_volatility, s=3, alpha=.35, lw=0,
                       color=ANALYST_COL[a], zorder=2)
            tr, tv = 100 * c.target_return.iloc[0], 100 * c.target_volatility.iloc[0]
            ax.scatter(tr, tv, s=70, marker=ANALYST_MARK[a], color=ANALYST_COL[a], edgecolor='white', lw=1.2, zorder=4)
            ax.annotate(f'f{a} ({len(kept)})', (tr, tv), xytext=(5, 4), textcoords='offset points', fontsize=7.5, color=INK)
        ar, av = 100 * e0.target_return.iloc[0], 100 * e0.target_volatility.iloc[0]
        ax.scatter(ar, av, s=160, marker='*', color=INK, edgecolor='white', lw=1, zorder=5, label='realized (E0 target)')
        ax.set_title(EN[event], color=INK, loc='left', fontsize=10)
        ax.set_xlabel('21-day return (%)')
    axes[0].set_ylabel('annualized volatility (%)')
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], ls='', marker='o', ms=4, color='#c3c2b7', label='E0 retained paths'),
               Line2D([], [], ls='', marker='*', ms=11, color=INK, label='realized = E0 target')]
    handles += [Line2D([], [], ls='', marker=ANALYST_MARK[a], ms=7, color=ANALYST_COL[a], label=f'analyst f{a} target / paths')
                for a in range(5)]
    fig.legend(handles=handles, loc='lower center', ncol=7, fontsize=7.5, bbox_to_anchor=(0.5, -0.06))
    fig.suptitle('Retained training paths per analyst (colored) vs E0 (gray); markers = analyst targets, label = paths kept of 800',
                 x=0.01, ha='left', fontsize=9, color=INK2)
    fig.savefig(rep / 'fig1_generation_analysts.png'); plt.close(fig)


def fig_forest(paired, rep):
    comps = [('C-R', 'E0'), ('C-R', 'E1'), ('C-H', 'E0'), ('C-H', 'E1'), ('D-H', 'E0'), ('D-H', 'E1'),
             ('C(E1)-C(E0)', 'E1-E0'), ('D(E1)-D(E0)', 'E1-E0')]
    color = {'E0': COL['C_E0'], 'E1': COL['C_E1'], 'E1-E0': INK}
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.2), sharey=True)
    for i, sel in enumerate(['best_validation', 'final32']):
        for j, event in enumerate(EVENTS):
            ax = axes[i, j]
            d = paired[(paired.selection == sel) & (paired['mode'] == 'aligned21') & (paired.event == event)]
            for y, (comp, setting) in enumerate(comps):
                r = d[(d.comparison == comp) & (d.setting == setting)]
                if r.empty:
                    continue
                r = r.iloc[0]
                ax.plot([r.ci_low, r.ci_high], [y, y], color=color[setting], lw=2, solid_capstyle='round')
                ax.scatter(r.mean_pp, y, s=36, color=color[setting], edgecolor='white', lw=1.2, zorder=3)
            ax.axvline(0, color=INK2, lw=.8)
            ax.set_yticks(range(len(comps)), [f'{c} [{s}]' for c, s in comps])
            ax.invert_yaxis() if j == 0 and i == 0 else None
            ax.set_title(f'{EN[event]} · {SEL[sel]}', loc='left', color=INK, fontsize=9.5)
            if i == 1:
                ax.set_xlabel('paired difference (pp, first 21 days)')
    fig.suptitle('Paired seed differences, mean and 95% t interval over 10 seeds (E1: 5 analysts averaged within seed)',
                 x=0.01, ha='left', fontsize=9, color=INK2)
    fig.tight_layout()
    fig.savefig(rep / 'fig3_paired_effects.png'); plt.close(fig)


def fig_per_analyst(per, rep):
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
    marker = {'crash_2020': 'o', 'rebound_2020': 's', 'bear_2022': '^'}
    for ax, sel in zip(axes, ['best_validation', 'final32']):
        d = per[(per.selection == sel) & (per['mode'] == 'aligned21') & (per.comparison == 'C-H')]
        for k, event in enumerate(EVENTS):
            e = d[d.event == event]
            ax.errorbar(e.return_error_pp, e.mean_pp, yerr=[e.mean_pp - e.ci_low, e.ci_high - e.mean_pp], fmt=marker[event],
                        color=ANALYST_COL[k], ms=6, mec='white', capsize=0, lw=1.2, label=EN[event])
            for _, r in e.iterrows():
                ax.annotate(f'f{r.analyst}', (r.return_error_pp, r.mean_pp), xytext=(4, 3), textcoords='offset points',
                            fontsize=7, color=INK2)
        ax.axhline(0, color=INK2, lw=.8); ax.axvline(0, color=INK2, lw=.8, ls=':')
        ax.set_title(f'C(E1) − H per analyst · {SEL[sel]}', loc='left', color=INK, fontsize=9.5)
        ax.set_xlabel('analyst return error: predicted − realized (pp)')
    axes[0].set_ylabel('C − H (pp, first 21 days)')
    axes[0].legend(fontsize=7.5)
    fig.savefig(rep / 'fig4_per_analyst.png'); plt.close(fig)


def load_daily(out):
    frames = [pd.read_csv(p) for p in sorted((out / 'test').glob('*/daily.csv.gz'))]
    d = pd.concat(frames, ignore_index=True)
    d = d[d['mode'] == 'aligned21']
    d['setting'] = np.where(d.case.str.contains('_E1_'), 'E1', 'E0')
    d['event'] = d.case.str.extract(r'^(crash_2020|rebound_2020|bear_2022)')[0]
    return d


def fig_wealth(daily, rep, value, fname, ylabel):
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.2))
    for i, sel in enumerate(['best_validation', 'final32']):
        for j, event in enumerate(EVENTS):
            ax = axes[i, j]
            e = daily[(daily.selection == sel) & (daily.event == event)]
            for label, setting, group, key, ls in series_spec():
                x = e[(e.setting == setting) & (e.group == group)]
                if x.empty:
                    continue
                per_seed = x.groupby(['seed', 'date'])[value].mean().unstack('date')  # E1: average analysts in seed
                per_seed.insert(0, 'start', 1.0 if value == 'wealth' else 0.0)
                m, s = per_seed.mean(), per_seed.std(ddof=1).fillna(0)
                t = np.arange(len(m))
                y = 100 * m if value != 'wealth' else m
                ax.plot(t, y, color=COL[key], ls=ls, lw=1.6 if ls == '--' else 2, label=label)
                if group != 'equal_weight':
                    sc = 100 * s if value != 'wealth' else s
                    ax.fill_between(t, y - sc, y + sc, color=COL[key], alpha=.10, lw=0)
            if value == 'wealth':
                ax.axhline(1, color=COL['cash'], lw=1.4, ls=':', label='Cash')
            ax.set_title(f'{EN[event]} · {SEL[sel]}', loc='left', color=INK, fontsize=9.5)
            if i == 1:
                ax.set_xlabel('trading day of event')
            if j == 0:
                ax.set_ylabel(ylabel)
    axes[0, 0].legend(fontsize=7.5, ncol=2)
    fig.tight_layout()
    fig.savefig(rep / fname); plt.close(fig)


def fig_training(out, rep):
    rows = []
    for job in sorted((out / 'jobs').glob('*/job.json')):
        cfg = json.loads(job.read_text())
        folder = job.parent
        if not (folder / 'validation_returns.json').exists():
            continue
        val = [float(np.mean(r['real'])) for r in json.loads((folder / 'validation_returns.json').read_text())]
        upd = pd.read_csv(folder / 'updates.csv')
        case = cfg.get('case', '')
        setting = 'E1' if '_E1_' in case else 'E0'
        event = next(e for e in EVENTS if cfg['name'].startswith(e))
        for u, v in enumerate(val):
            rows.append({'event': event, 'group': cfg['group'], 'setting': setting, 'seed': cfg['seed'],
                         'name': cfg['name'], 'update': u, 'real_val': v,
                         'rollout': upd.rollout_reward_mean.iloc[u - 1] if u > 0 else np.nan})
    t = pd.DataFrame(rows)
    t.to_csv(rep / 'training_curves.csv', index=False)
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.2))
    spec = [('R', 'E0', 'R', 'R'), ('H', 'E0', 'H', 'H'), ('C (E0)', 'E0', 'C', 'C_E0'), ('C (E1)', 'E1', 'C', 'C_E1'),
            ('D (E0)', 'E0', 'D', 'D_E0'), ('D (E1)', 'E1', 'D', 'D_E1')]
    for i, (metric, ylabel) in enumerate([('rollout', 'training rollout reward (k+21 days)'),
                                          ('real_val', '2018–19 real val reward (21-day suffix)')]):
        for j, event in enumerate(EVENTS):
            ax = axes[i, j]
            for label, setting, group, key in spec:
                x = t[(t.event == event) & (t.group == group) & (t.setting == setting)]
                if x.empty:
                    continue
                m = x.groupby(['seed', 'update'])[metric].mean().unstack('seed').mean(axis=1)
                ax.plot(m.index, m.values, color=COL[key], ls='--' if group == 'D' else '-', lw=1.8, label=label)
            ax.set_title(EN[event], loc='left', color=INK, fontsize=9.5)
            if i == 1:
                ax.set_xlabel('PPO update')
            if j == 0:
                ax.set_ylabel(ylabel)
    axes[0, 0].legend(fontsize=7.5, ncol=2)
    fig.tight_layout()
    fig.savefig(rep / 'fig2_training_curves.png'); plt.close(fig)
    return t


def md_table(header, rows):
    out = ['| ' + ' | '.join(header) + ' |', '| ' + ' | '.join(['---'] * len(header)) + ' |']
    out += ['| ' + ' | '.join(str(c) for c in r) + ' |' for r in rows]
    return '\n'.join(out)


def tables(out, gen, rep, train_curves):
    m = pd.read_csv(out / 'test_per_seed.csv')
    paired = pd.read_csv(rep / 'paired_effects.csv')
    per = pd.read_csv(rep / 'per_analyst_effects.csv')
    method = pd.read_csv(rep / 'method_table.csv')
    init = pd.read_csv(rep / 'initialization_selected.csv')
    md = []

    # analysts' forecasts + generation
    md.append('## T1 analyst forecasts and generation')
    rows = []
    for a in range(5):
        f = pd.read_csv(gen / f'f{a}' / 'forecasts.csv').set_index('forecast_id')
        g = pd.read_csv(gen / f'f{a}' / 'generation_summary.csv')
        for event in EVENTS:
            r = f.loc[f'{event}_E1_f{a}']
            gs = g[g.forecast_id == f'{event}_E1_f{a}'].set_index('split')
            kept = lambda s: int(gs.loc[s, 'retained']) if s in gs.index else 0
            rows.append([ZH[event], f'f{a}', f'{100*r.predicted_return:+.1f}% ({100*(r.predicted_return-r.actual_return):+.1f})',
                         f'{100*r.predicted_volatility:.1f}% ({100*(r.predicted_volatility-r.actual_volatility):+.1f})',
                         f'{100*gs.loc["train","condition_hit_rate_before_selection"]:.1f}%',
                         f'{kept("train")} / {kept("validation")+kept("test")}'])
    rows.sort(key=lambda r: (EVENTS.index(next(e for e in EVENTS if ZH[e] == r[0])), r[1]))
    md.append(md_table(['情境', '分析師', '預測報酬（誤差 pp）', '預測波動（誤差 pp）',
                        'train 命中率', '保留：train / val＋test'], rows))

    for sel in ['best_validation', 'final32']:
        md.append(f'## T2 method table aligned21 {sel}')
        d = method[(method.selection == sel) & (method['mode'] == 'aligned21')]
        rows = []
        for label in d.method.unique():
            r = [label]
            for event in EVENTS:
                x = d[(d.event == event) & (d.method == label)].iloc[0]
                r += [f'{x.sharpe_mean:.2f}', f'{x.mdd_mean:.2f}%', f'{x.ret_mean:+.2f}%']
            rows.append(r)
        md.append(md_table(['方法'] + [f'{ZH[e]} {k}' for e in EVENTS for k in ('Sharpe', 'MDD', '報酬')], rows))

    for sel in ['best_validation', 'final32']:
        for mode in ['aligned21']:
            md.append(f'## T3 paired {sel} {mode}')
            d = paired[(paired.selection == sel) & (paired['mode'] == mode)]
            rows = []
            for event in EVENTS:
                for comp, setting in [('C-R', 'E0'), ('C-R', 'E1'), ('C-H', 'E0'), ('C-H', 'E1'), ('D-H', 'E0'), ('D-H', 'E1'),
                                      ('D-C', 'E0'), ('D-C', 'E1'), ('C(E1)-C(E0)', 'E1-E0'), ('D(E1)-D(E0)', 'E1-E0')]:
                    r = d[(d.event == event) & (d.comparison == comp) & (d.setting == setting)]
                    if r.empty:
                        continue
                    r = r.iloc[0]
                    rows.append([ZH[event], comp if setting == 'E1-E0' else f'{comp}（{setting}）', fmt(r.mean_pp),
                                 f'[{fmt(r.ci_low)}, {fmt(r.ci_high)}]', f'{r.seed_wins}/{r.seed_ties}/{r.seed_losses}'])
            md.append(md_table(['情境', '配對比較', '平均差（百分點）', '95% t 區間', '勝／平／負'], rows))

    for sel in ['best_validation', 'final32']:
        md.append(f'## T4 per analyst aligned21 {sel}')
        d = per[(per.selection == sel) & (per['mode'] == 'aligned21')]
        rows = []
        for event in EVENTS:
            for a in range(5):
                x = d[(d.event == event) & (d.analyst == a)].set_index('comparison')
                if x.empty:
                    continue
                rows.append([ZH[event], f'f{a}', fmt(x.loc['C-H', 'return_error_pp'], 1), fmt(x.loc['C-H', 'vol_error_pp'], 1),
                             f'{fmt(x.loc["C-R","mean_pp"])} ({x.loc["C-R","seed_wins"]}/10)',
                             f'{fmt(x.loc["C-H","mean_pp"])} [{fmt(x.loc["C-H","ci_low"])}, {fmt(x.loc["C-H","ci_high"])}] ({x.loc["C-H","seed_wins"]}/10)'])
        md.append(md_table(['情境', '分析師', '報酬誤差 pp', '波動誤差 pp', 'C−R pp（勝 seeds）',
                            'C−H pp [95% 區間]（勝 seeds）'], rows))

    md.append('## T5 initialization selected (best_validation)')
    rows = []
    for event in EVENTS:
        e = init[init.event == event]
        g = lambda grp, s: e[(e.group == grp) & (e.setting == s)]
        cell = lambda x: f'{int(x["sum"].sum())}/{int(x["count"].sum())}' if len(x) else '-'
        rows.append([ZH[event], cell(g('R', '-')), cell(g('H', '-')), cell(g('C', 'E0')), cell(g('C', 'E1')),
                     cell(g('D', 'E0')), cell(g('D', 'E1'))])
    md.append(md_table(['情境', 'R', 'H', 'C（E0）', 'C（E1）', 'D（E0）', 'D（E1）'], rows))

    md.append('## T6 training first4 -> last4 rollout reward')
    rows = []
    t = train_curves.dropna(subset=['rollout'])
    for event in EVENTS:
        for group, setting in [('R', 'E0'), ('H', 'E0'), ('C', 'E0'), ('C', 'E1'), ('D', 'E0'), ('D', 'E1')]:
            x = t[(t.event == event) & (t.group == group) & (t.setting == setting)]
            if x.empty:
                continue
            per_job = x.groupby('name').apply(lambda j: pd.Series({'a': j[j['update'] <= 4].rollout.mean(),
                                                                    'b': j[j['update'] >= 29].rollout.mean()}))
            rows.append([ZH[event], f'{group}（{setting}）' if group in 'CD' else group, f'{per_job.a.mean():.2f} → {per_job.b.mean():.2f}',
                         fmt(per_job.b.mean() - per_job.a.mean()), f'{int((per_job.b > per_job.a).sum())}/{len(per_job)}'])
    md.append(md_table(['情境', '組別', '前四次 → 末四次 reward', '改善量', '改善模型數'], rows))

    md.append('## T7 risk aligned21 best_validation and final32 (mean over seeds)')
    first = m[(m.period == 'first21') & (m['mode'] == 'aligned21')]
    rows = []
    for sel in ['best_validation', 'final32']:
        for event in EVENTS:
            for label, setting, group in [('R', 'E0', 'R'), ('H', 'E0', 'H'), ('C（E0）', 'E0', 'C'), ('C（E1）', 'E1', 'C'),
                                          ('D（E0）', 'E0', 'D'), ('D（E1）', 'E1', 'D')]:
                x = first[(first.selection == sel) & (first.event == event) & (first.setting == setting) & (first.group == group)]
                s = x.groupby('seed')[['max_drawdown', 'cost_pct_start_capital', 'mean_stock_exposure']].mean().mean()
                rows.append([SEL[sel], ZH[event], label, f'{100*s.max_drawdown:.2f}%', f'{100*s.cost_pct_start_capital:.3f}%',
                             f'{100*s.mean_stock_exposure:.1f}%'])
    md.append(md_table(['選模', '情境', '組別', '平均最大回撤', '交易成本／初始資金', '平均股票曝險'], rows))

    (rep / 'tables.md').write_text('\n\n'.join(md) + '\n')


def main(out, gen):
    out, gen = Path(out), Path(gen)
    rep = out / 'report'
    rep.mkdir(exist_ok=True)
    fig_generation(gen, rep)
    curves = fig_training(out, rep)
    fig_forest(pd.read_csv(rep / 'paired_effects.csv'), rep)
    fig_per_analyst(pd.read_csv(rep / 'per_analyst_effects.csv'), rep)
    daily = load_daily(out)
    fig_wealth(daily, rep, 'wealth', 'fig5_real_test_wealth.png', 'net wealth (start = 1)')
    fig_wealth(daily, rep, 'end_stock_exposure', 'fig6_real_test_exposure.png', 'stock exposure (%)')
    tables(out, gen, rep, curves)
    print('wrote', rep)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--out', default=str(EXPERIMENT_ROOT / 'e1_analysts/ppo'))
    p.add_argument('--gen', default=str(EXPERIMENT_ROOT / 'e1_analysts/generation'))
    a = p.parse_args()
    main(a.out, a.gen)
