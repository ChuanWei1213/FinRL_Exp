"""Wrong-direction analysts (E2) vs exact (E0), imperfect-but-right-direction (E1), R and H.

Combines the finished E1 run (R, H, C/D for E0 and E1) with the E2 run (C/D for E2).
R/H/baseline rows are taken from the E1 run; for aligned21 they must equal the E2 run's
copies exactly (same models, same prices). Pooling: average analysts within seed,
then a t interval over the 10 seeds. Writes report/*.csv, fig*.png and tables.md.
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
from matplotlib.lines import Line2D
from scipy import stats

EVENTS = ['crash_2020', 'rebound_2020', 'bear_2022']
ZH = {'crash_2020': '2020 急跌', 'rebound_2020': '2020 反彈', 'bear_2022': '2022 熊市'}
EN = {'crash_2020': '2020 crash', 'rebound_2020': '2020 rebound', 'bear_2022': '2022 bear'}
SEL = {'best_validation': 'val-selected', 'final32': 'final32'}
COL = {'R': '#2a78d6', 'H': '#eb6834', 'E0': '#1baf7a', 'E1': '#6250d6', 'E2': '#e34948', 'EW': '#8a8984', 'cash': '#c3c2b7'}
ANALYST_MARK = ['o', 's', '^', 'D', 'v']
INK, INK2, GRID = '#0b0b0b', '#52514e', '#e4e3df'
plt.rcParams.update({'font.size': 9, 'axes.edgecolor': INK2, 'axes.labelcolor': INK2, 'xtick.color': INK2,
                     'ytick.color': INK2, 'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': .6,
                     'axes.spines.top': False, 'axes.spines.right': False, 'legend.frameon': False,
                     'lines.linewidth': 2, 'figure.dpi': 150, 'savefig.bbox': 'tight'})


def ci(values):
    v = np.asarray(values, float)
    n, mean = len(v), v.mean()
    half = stats.t.ppf(.975, n - 1) * v.std(ddof=1) / np.sqrt(n) if n > 1 else np.nan
    return {'mean_pp': mean, 'ci_low': mean - half, 'ci_high': mean + half, 'seed_wins': int((v > 1e-12).sum()),
            'seed_ties': int((np.abs(v) <= 1e-12).sum()), 'seed_losses': int((v < -1e-12).sum())}


def fmt(x, nd=2):
    return 'nan' if pd.isna(x) else f'{x:+.{nd}f}'


def md_table(header, rows):
    out = ['| ' + ' | '.join(header) + ' |', '| ' + ' | '.join(['---'] * len(header)) + ' |']
    return '\n'.join(out + ['| ' + ' | '.join(str(c) for c in r) + ' |' for r in rows])


def load(e1_out, e2_out):
    # aligned21 is the only event test (no timing forecast).
    m1 = pd.read_csv(Path(e1_out) / 'test_per_seed.csv')
    m2 = pd.read_csv(Path(e2_out) / 'test_per_seed.csv')
    m1, m2 = m1[m1['mode'] == 'aligned21'], m2[m2['mode'] == 'aligned21']
    key = ['event', 'seed', 'selection', 'mode', 'period', 'group']
    # aligned21 R/H/baselines do not depend on the analyst: E2 copies must equal E1's exactly.
    base = ['R', 'H', 'cash', 'equal_weight']
    a1 = m1[(m1['mode'] == 'aligned21') & m1.group.isin(base) & (m1.setting == 'E0')].set_index(key).sort_index()
    a2 = m2[(m2['mode'] == 'aligned21') & m2.group.isin(base)].groupby(key)['net_return'].agg(['min', 'max'])
    joined = a2.join(a1['net_return'])
    assert np.allclose(joined['min'], joined['net_return'], atol=1e-12) and np.allclose(joined['max'], joined['net_return'], atol=1e-12)
    m = pd.concat([m1, m2[m2.group.isin(['C', 'D'])]], ignore_index=True)
    m['ret'] = 100 * m.net_return
    m['mdd'] = 100 * m.max_drawdown
    return m


def seed_means(d, setting, group, value='ret'):
    x = d[(d.setting == setting) & (d.group == group)]
    return x.groupby('seed')[value].mean()


def paired_effects(m):
    rows = []
    first = m[m.period == 'first21']
    pairs = [('C(E2)-R', ('E2', 'C'), ('E0', 'R')), ('C(E2)-H', ('E2', 'C'), ('E0', 'H')),
             ('D(E2)-H', ('E2', 'D'), ('E0', 'H')), ('C(E2)-C(E1)', ('E2', 'C'), ('E1', 'C')),
             ('C(E2)-C(E0)', ('E2', 'C'), ('E0', 'C')), ('D(E2)-D(E1)', ('E2', 'D'), ('E1', 'D')),
             ('C(E1)-H', ('E1', 'C'), ('E0', 'H')), ('C(E0)-H', ('E0', 'C'), ('E0', 'H')),
             ('C(E2)-EW', ('E2', 'C'), ('E0', 'equal_weight'))]
    for (selection, mode, event), d in first.groupby(['selection', 'mode', 'event']):
        for name, a, b in pairs:
            diff = seed_means(d, *a) - seed_means(d, *b)
            rows.append({'selection': selection, 'mode': mode, 'event': event, 'comparison': name, **ci(diff)})
    return pd.DataFrame(rows)


def per_analyst(m, gen2):
    first = m[(m.period == 'first21') & (m['mode'] == 'aligned21')]
    rows = []
    for a in range(5):
        f = pd.read_csv(Path(gen2) / f'f{a}' / 'forecasts.csv').set_index('event')
        for (selection, event), d in first.groupby(['selection', 'event']):
            w = lambda s, g: d[(d.setting == s) & (d.group == g) & ((d.analyst == a) if s != 'E0' else True)].groupby('seed').ret.mean()
            for name, x, y in [('C(E2)-H', w('E2', 'C'), w('E0', 'H')), ('C(E2)-C(E1)', w('E2', 'C'), w('E1', 'C')),
                               ('C(E2)-R', w('E2', 'C'), w('E0', 'R'))]:
                rows.append({'selection': selection, 'event': event, 'analyst': a, 'comparison': name,
                             'predicted_return_pct': 100 * f.loc[event, 'predicted_return'],
                             'actual_return_pct': 100 * f.loc[event, 'actual_return'], **ci(x - y)})
    return pd.DataFrame(rows)


def method_table(m):
    rows = []
    first = m[m.period == 'first21']
    specs = [('R', 'E0', 'R'), ('H', 'E0', 'H'), ('C（E0 精準）', 'E0', 'C'), ('C（E1 方向對）', 'E1', 'C'),
             ('C（E2 方向錯）', 'E2', 'C'), ('D（E0 精準）', 'E0', 'D'), ('D（E1 方向對）', 'E1', 'D'),
             ('D（E2 方向錯）', 'E2', 'D'), ('每日等權', 'E0', 'equal_weight')]
    for (selection, mode), d in first.groupby(['selection', 'mode']):
        for event in EVENTS:
            e = d[d.event == event]
            for label, setting, group in specs:
                x = e[(e.setting == setting) & (e.group == group)]
                s = x.groupby('seed')[['sharpe', 'mdd', 'ret', 'mean_stock_exposure']].mean()
                rows.append({'selection': selection, 'mode': mode, 'event': event, 'method': label,
                             **{f'{k}_mean': s[k].mean() for k in s}, **{f'{k}_sd': s[k].std(ddof=1) for k in s}})
    return pd.DataFrame(rows)


def fig_generation(gen1, gen2, rep):
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.9))
    for ax, event in zip(axes, EVENTS):
        for a in range(5):
            for setting, gen, color in (('E1', gen1, COL['E1']), ('E2', gen2, COL['E2'])):
                c = pd.read_csv(Path(gen) / f'f{a}' / f'{event}_{setting}_f{a}' / 'train' / 'candidates.csv')
                kept = c[c.retained]
                ax.scatter(100 * kept.generated_return, 100 * kept.generated_volatility, s=2, alpha=.25, lw=0, color=color)
                tr, tv = 100 * c.target_return.iloc[0], 100 * c.target_volatility.iloc[0]
                ax.scatter(tr, tv, s=46, marker=ANALYST_MARK[a], color=color, edgecolor='white', lw=1, zorder=4)
                if setting == 'E2':
                    ax.annotate(f'f{a} ({len(kept)})', (tr, tv), xytext=(-4, -11) if (event, a) == ('crash_2020', 4) else (4, 3),
                                textcoords='offset points', fontsize=7, color=INK, ha='right' if (event, a) == ('crash_2020', 4) else 'left')
        c = pd.read_csv(Path(gen1) / 'f0' / f'{event}_E0_f0' / 'train' / 'candidates.csv')
        ax.scatter(100 * c.target_return.iloc[0], 100 * c.target_volatility.iloc[0], s=150, marker='*', color=INK,
                   edgecolor='white', zorder=5)
        ax.axvline(0, color=INK2, lw=.8)
        ax.set_title(EN[event], loc='left', color=INK, fontsize=10)
        ax.set_xlabel('21-day return (%)')
    axes[0].set_ylabel('annualized volatility (%)')
    handles = [Line2D([], [], ls='', marker='*', ms=11, color=INK, label='realized'),
               Line2D([], [], ls='', marker='o', ms=6, color=COL['E1'], label='E1 analyst target / paths (right direction)'),
               Line2D([], [], ls='', marker='o', ms=6, color=COL['E2'], label='E2 analyst target / paths (wrong direction)')]
    fig.legend(handles=handles, loc='lower center', ncol=3, fontsize=8, bbox_to_anchor=(.5, -.06))
    fig.suptitle('E2 = the E1 forecast with the return sign reversed; label = training paths kept of 800',
                 x=.01, ha='left', fontsize=9, color=INK2)
    fig.savefig(rep / 'fig1_generation_e1_vs_e2.png'); plt.close(fig)


def fig_forest(paired, rep, mode):
    comps = ['C(E0)-H', 'C(E1)-H', 'C(E2)-H', 'D(E2)-H', 'C(E2)-R', 'C(E2)-C(E1)', 'C(E2)-C(E0)']
    color = {'C(E0)-H': COL['E0'], 'C(E1)-H': COL['E1']}
    fig, axes = plt.subplots(2, 3, figsize=(12, 5.6), sharey=True)
    for i, sel in enumerate(['best_validation', 'final32']):
        for j, event in enumerate(EVENTS):
            ax = axes[i, j]
            d = paired[(paired.selection == sel) & (paired['mode'] == mode) & (paired.event == event)].set_index('comparison')
            for y, comp in enumerate(comps):
                if comp not in d.index:
                    continue
                r = d.loc[comp]
                c = color.get(comp, COL['E2'] if 'E2' in comp else INK)
                ax.plot([r.ci_low, r.ci_high], [y, y], color=c, lw=2, solid_capstyle='round')
                ax.scatter(r.mean_pp, y, s=34, color=c, edgecolor='white', lw=1.2, zorder=3)
            ax.axvline(0, color=INK2, lw=.8)
            ax.set_yticks(range(len(comps)), comps)
            ax.set_title(f'{EN[event]} · {SEL[sel]}', loc='left', color=INK, fontsize=9.5)
            if i == 1:
                ax.set_xlabel('paired difference (pp, first 21 days)')
    axes[0, 0].invert_yaxis()
    fig.suptitle(f'Paired seed differences ({mode}), mean and 95% t interval over 10 seeds; analysts averaged within seed',
                 x=.01, ha='left', fontsize=9, color=INK2)
    fig.tight_layout()
    fig.savefig(rep / f'fig2_paired_effects_{mode}.png'); plt.close(fig)


def load_daily(e1_out, e2_out):
    frames = []
    for out, keep in ((e1_out, None), (e2_out, ['C', 'D'])):
        for p in sorted((Path(out) / 'test').glob('*/daily.csv.gz')):
            d = pd.read_csv(p)
            d = d[d['mode'] == 'aligned21']
            if keep:
                d = d[d.group.isin(keep)]
            frames.append(d)
    d = pd.concat(frames, ignore_index=True)
    d['setting'] = d.case.str.extract(r'_(E\d)_f')[0]
    d['event'] = d.case.str.extract(r'^(crash_2020|rebound_2020|bear_2022)')[0]
    return d


def fig_daily(daily, rep, value, fname, ylabel):
    specs = [('R', 'E0', 'R', COL['R'], '-'), ('H', 'E0', 'H', COL['H'], '-'), ('C (E0)', 'E0', 'C', COL['E0'], '-'),
             ('C (E1)', 'E1', 'C', COL['E1'], '-'), ('C (E2, wrong dir.)', 'E2', 'C', COL['E2'], '-'),
             ('Equal weight', 'E0', 'equal_weight', COL['EW'], '--')]
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.2))
    for i, sel in enumerate(['best_validation', 'final32']):
        for j, event in enumerate(EVENTS):
            ax = axes[i, j]
            e = daily[(daily.selection == sel) & (daily.event == event)]
            for label, setting, group, color, ls in specs:
                x = e[(e.setting == setting) & (e.group == group)]
                per_seed = x.groupby(['seed', 'date'])[value].mean().unstack('date')
                per_seed.insert(0, 'start', 1.0 if value == 'wealth' else 0.0)
                mu, sd = per_seed.mean(), per_seed.std(ddof=1).fillna(0)
                scale = 1 if value == 'wealth' else 100
                t = np.arange(len(mu))
                ax.plot(t, scale * mu, color=color, ls=ls, lw=1.6 if ls == '--' else 2, label=label)
                if group in ('C',):
                    ax.fill_between(t, scale * (mu - sd), scale * (mu + sd), color=color, alpha=.10, lw=0)
            if value == 'wealth':
                ax.axhline(1, color=COL['cash'], ls=':', lw=1.4, label='Cash')
            ax.set_title(f'{EN[event]} · {SEL[sel]}', loc='left', color=INK, fontsize=9.5)
            if i == 1:
                ax.set_xlabel('trading day of event')
            if j == 0:
                ax.set_ylabel(ylabel)
    axes[0, 0].legend(fontsize=7.5, ncol=2)
    fig.tight_layout()
    fig.savefig(rep / fname); plt.close(fig)


def main(e1_out, e2_out, gen1, gen2):
    rep = Path(e2_out) / 'report'
    rep.mkdir(exist_ok=True)
    m = load(e1_out, e2_out)
    paired = paired_effects(m); paired.to_csv(rep / 'paired_effects.csv', index=False)
    per = per_analyst(m, gen2); per.to_csv(rep / 'per_analyst_effects.csv', index=False)
    table = method_table(m); table.to_csv(rep / 'method_table.csv', index=False)
    sel = pd.read_csv(Path(e2_out) / 'selected_checkpoints.csv')
    sel = sel[(sel.selection == 'best_validation') & sel.group.isin(['C', 'D'])]
    sel['event'] = sel.case.str.extract(r'^(crash_2020|rebound_2020|bear_2022)')[0]
    init = sel.groupby(['event', 'group']).initialization_selected.agg(['sum', 'count']).reset_index()
    init.to_csv(rep / 'initialization_selected.csv', index=False)

    fig_generation(gen1, gen2, rep)
    fig_forest(paired, rep, 'aligned21')
    daily = load_daily(e1_out, e2_out)
    fig_daily(daily, rep, 'wealth', 'fig3_real_test_wealth.png', 'net wealth (start = 1)')
    fig_daily(daily, rep, 'end_stock_exposure', 'fig4_real_test_exposure.png', 'stock exposure (%)')

    md = ['## T1 E2 forecasts and generation']
    rows = []
    for event in EVENTS:
        for a in range(5):
            f = pd.read_csv(Path(gen2) / f'f{a}' / 'forecasts.csv').set_index('event').loc[event]
            g = pd.read_csv(Path(gen2) / f'f{a}' / 'generation_summary.csv').set_index('split')
            g1 = pd.read_csv(Path(gen1) / f'f{a}' / 'generation_summary.csv')
            g1 = g1[g1.forecast_id == f'{event}_E1_f{a}'].set_index('split')
            g = g[g.forecast_id == f'{event}_E2_f{a}'] if 'forecast_id' in g else g
            rows.append([ZH[event], f'f{a}', f'{100*f.actual_return:+.1f}%', f'{100*f.predicted_return:+.1f}%',
                         f'{100*f.predicted_volatility:.1f}%',
                         f'{100*g1.loc["train","condition_hit_rate_before_selection"]:.1f}% → {100*g.loc["train","condition_hit_rate_before_selection"]:.1f}%',
                         f'{int(g.loc["train","retained"])} / {int(g.loc["validation","retained"] + g.loc["test","retained"])}'])
    md.append(md_table(['情境', '分析師', '實際報酬', 'E2 預測報酬', '預測波動（同 E1）', 'train 命中率 E1 → E2', 'E2 保留：train / val＋test'], rows))
    for selection in ('best_validation', 'final32'):
        for mode in ('aligned21',):
            md.append(f'## T2 method table {selection} {mode}')
            d = table[(table.selection == selection) & (table['mode'] == mode)]
            rows = []
            for label in d.method.unique():
                r = [label]
                for event in EVENTS:
                    x = d[(d.event == event) & (d.method == label)].iloc[0]
                    r += [f'{x.sharpe_mean:.2f}', f'{x.mdd_mean:.2f}%', f'{x.ret_mean:+.2f}%', f'{100*x.mean_stock_exposure_mean:.0f}%']
                rows.append(r)
            md.append(md_table(['方法'] + [f'{ZH[e]} {k}' for e in EVENTS for k in ('Sharpe', 'MDD', '報酬', '曝險')], rows))
            md.append(f'## T3 paired {selection} {mode}')
            d = paired[(paired.selection == selection) & (paired['mode'] == mode)]
            rows = [[ZH[r.event], r.comparison, fmt(r.mean_pp), f'[{fmt(r.ci_low)}, {fmt(r.ci_high)}]',
                     f'{r.seed_wins}/{r.seed_ties}/{r.seed_losses}'] for r in d.itertuples()]
            md.append(md_table(['情境', '配對比較', '平均差（百分點）', '95% t 區間', '勝／平／負'], rows))
    for selection in ('best_validation', 'final32'):
        md.append(f'## T4 per analyst {selection} aligned21')
        d = per[per.selection == selection]
        rows = []
        for event in EVENTS:
            for a in range(5):
                x = d[(d.event == event) & (d.analyst == a)].set_index('comparison')
                rows.append([ZH[event], f'f{a}', f'{x.iloc[0].predicted_return_pct:+.1f}%',
                             f'{fmt(x.loc["C(E2)-H","mean_pp"])} [{fmt(x.loc["C(E2)-H","ci_low"])}, {fmt(x.loc["C(E2)-H","ci_high"])}] ({x.loc["C(E2)-H","seed_wins"]}/10)',
                             f'{fmt(x.loc["C(E2)-C(E1)","mean_pp"])} ({x.loc["C(E2)-C(E1)","seed_wins"]}/10)'])
        md.append(md_table(['情境', '分析師', 'E2 預測報酬', 'C(E2)−H pp [95%]（勝 seeds）', 'C(E2)−C(E1) pp（勝 seeds）'], rows))
    md.append('## T5 initialization selected (E2, best_validation)')
    md.append(md_table(['情境', '組別', '選到初始化'], [[ZH[r.event], r.group, f'{r["sum"]}/{r["count"]}'] for _, r in init.iterrows()]))
    (rep / 'tables.md').write_text('\n\n'.join(md) + '\n')
    pd.set_option('display.width', 220)
    print(paired[paired['mode'] == 'aligned21'].round(2).to_string(index=False))
    print('wrote', rep)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--e1-out', default=str(EXPERIMENT_ROOT / 'e1_analysts/ppo'))
    p.add_argument('--e2-out', default=str(EXPERIMENT_ROOT / 'e2_wrong_direction/ppo'))
    p.add_argument('--gen1', default=str(EXPERIMENT_ROOT / 'e1_analysts/generation'))
    p.add_argument('--gen2', default=str(EXPERIMENT_ROOT / 'e2_wrong_direction/generation'))
    a = p.parse_args()
    main(a.e1_out, a.e2_out, a.gen1, a.gen2)
