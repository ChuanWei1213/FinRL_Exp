"""Summarize R/H/C/D event tests of the lambda=1.0 E0 study; paired comparison with local lambda=0.5 E0.

Statistics: mean +/- SD over 10 PPO seeds; paired same-seed differences with 95% t intervals (df=9).
R does not depend on the generator, so its lambda=1.0 rows must equal the lambda=0.5 rows exactly.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from finrl.experiments.timediff_paths import EXPERIMENT_ROOT

EVENTS = ['crash_2020', 'rebound_2020', 'bear_2022']
ZH = {'crash_2020': '2020 急跌', 'rebound_2020': '2020 反彈', 'bear_2022': '2022 熊市'}
GROUPS = ['R', 'H', 'C', 'D']
SEL = {'best_validation': '主結果：真實驗證選模', 'final32': '敏感度：固定最後一次更新（258k 步）'}


def load(root):
    d = pd.read_csv(Path(root) / 'test_per_seed.csv')
    d = d[(d.setting == 'E0') & (d['mode'] == 'aligned21') & (d.period == 'first21')].copy()
    d['ret'] = 100 * d.net_return
    return d


def paired(x):
    x = np.asarray(x, float)
    half = stats.t.ppf(.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    return {'mean_pp': x.mean(), 'lo': x.mean() - half, 'hi': x.mean() + half,
            'wins': int((x > 1e-10).sum()), 'ties': int((abs(x) <= 1e-10).sum()), 'n': len(x)}


def cell(r):
    return f"{r.mean_pp:+.2f} [{r.lo:+.2f}, {r.hi:+.2f}] {r.wins}/{r.n}"


def main(new, old):
    a, b = load(new), load(old)
    rep = Path(new) / 'report'
    rep.mkdir(exist_ok=True)
    assert len(a) == 10 * 3 * 2 * 6
    key = ['event', 'selection', 'seed']
    r1, r0 = (d[d.group == 'R'].set_index(key).ret.sort_index() for d in (a, b))
    r_same = bool((r1 == r0.loc[r1.index]).all())
    picks = pd.read_csv(Path(new) / 'selected_checkpoints.csv')
    picks['event'] = picks['job'].str.extract(r'^(crash_2020|rebound_2020|bear_2022)')
    init = picks[picks.selection == 'best_validation'].groupby(['event', 'group']).initialization_selected.sum()
    summary = a.groupby(['selection', 'event', 'group']).agg(
        mean=('ret', 'mean'), sd=('ret', 'std'), mdd=('max_drawdown', lambda x: 100 * x.mean()),
        sharpe=('sharpe', 'mean'), exposure=('mean_stock_exposure', lambda x: 100 * x.mean()),
        cost=('cost_pct_start_capital', lambda x: 100 * x.mean())).reset_index()
    summary.to_csv(rep / 'summary.csv', index=False)
    rows = []
    for (s, e), g in a.groupby(['selection', 'event']):
        m = g.pivot(index='seed', columns='group', values='ret')
        for x, y in [('C', 'R'), ('D', 'R'), ('H', 'R'), ('C', 'H'), ('D', 'H'), ('D', 'C')]:
            rows.append({'selection': s, 'event': e, 'comparison': f'{x}-{y}', **paired(m[x] - m[y])})
        o = b[(b.selection == s) & (b.event == e)].pivot(index='seed', columns='group', values='ret')
        for x in ('H', 'C', 'D'):
            rows.append({'selection': s, 'event': e, 'comparison': f'{x}: lambda1.0-lambda0.5', **paired(m[x] - o[x])})
    pairs = pd.DataFrame(rows)
    pairs.to_csv(rep / 'paired.csv', index=False)
    out = [f'R 與 λ=0.5 逐列相同：{r_same}', '']
    for s, title in SEL.items():
        out += [f'## {title}', '', '| 情境 | R | H | C | D | 每日等權 | 現金 |', '|---|---|---|---|---|---|---|']
        S = summary[summary.selection == s].set_index(['event', 'group'])
        P = pairs[pairs.selection == s].set_index(['event', 'comparison'])
        for e in EVENTS:
            out.append(f'| {ZH[e]} | ' + ' | '.join(f'{S.loc[(e, g), "mean"]:+.2f} ± {S.loc[(e, g), "sd"]:.2f}' for g in GROUPS)
                       + f' | {S.loc[(e, "equal_weight"), "mean"]:+.2f} | {S.loc[(e, "cash"), "mean"]:+.2f} |')
        comps = ['C-R', 'D-R', 'H-R', 'C-H', 'D-H', 'D-C']
        out += ['', '| 情境 | ' + ' | '.join(comps) + ' |', '|---' * 7 + '|']
        out += [f'| {ZH[e]} | ' + ' | '.join(cell(P.loc[(e, c)]) for c in comps) + ' |' for e in EVENTS]
        comps = [f'{x}: lambda1.0-lambda0.5' for x in 'HCD']
        out += ['', '| λ1.0 − λ0.5 | H | C | D |', '|---|---|---|---|']
        out += [f'| {ZH[e]} | ' + ' | '.join(cell(P.loc[(e, c)]) for c in comps) + ' |' for e in EVENTS]
        out += ['', '| 情境 / 組 | 最大回撤 % | Sharpe | 股票曝險 % | 成本 % | 選到初始化 |', '|---|---|---|---|---|---|']
        for e in EVENTS:
            for g in GROUPS:
                r = S.loc[(e, g)]
                n = f'{int(init[(e, g)])}/10' if s == 'best_validation' else '—'
                out.append(f'| {ZH[e]} / {g} | {r.mdd:.2f} | {r.sharpe:.2f} | {r.exposure:.1f} | {r.cost:.2f} | {n} |')
        out.append('')
    (rep / 'tables.md').write_text('\n'.join(out) + '\n')
    print('\n'.join(out))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--new', type=Path, default=EXPERIMENT_ROOT / 'e0_lambda1/ppo')
    p.add_argument('--old', type=Path, default=EXPERIMENT_ROOT / 'e1_analysts/ppo')
    a = p.parse_args()
    main(a.new, a.old)
