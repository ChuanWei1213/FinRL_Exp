"""ETF10 lambda=1.0 E0 results: mean +/- SD over 10 PPO seeds, paired same-seed differences with 95% t CI (df=9)."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
root = Path(sys.argv[1] if len(sys.argv) > 1 else '/mnt/sda1/juliana/etf10/lambda_1p0/ppo')
rep = Path(sys.argv[2]) if len(sys.argv) > 2 else root / 'report'; rep.mkdir(parents=True, exist_ok=True)
EV = ['crash_2020', 'rebound_2020', 'bear_2022']; GR = ['R', 'H', 'C', 'D', 'equal_weight']
d = pd.read_csv(root / 'test_per_seed.csv'); d = d[(d.setting == 'E0') & (d['mode'] == 'aligned21') & (d.period == 'first21')]
assert len(d) == 360 and (d.groupby(['event', 'selection', 'group']).seed.nunique() == 10).all() and (d.trading_days == 21).all()
d = d.assign(ret=100*d.net_return, mdd=100*d.max_drawdown, exp=100*d.mean_stock_exposure, cost=100*d.cost_pct_start_capital)
p = pd.read_csv(root / 'selected_checkpoints.csv'); p['event'] = p.job.str.extract('^(crash_2020|rebound_2020|bear_2022)')
init = p[p.selection == 'best_validation'].groupby(['event', 'group']).initialization_selected.sum()
out, pairs = [], []
for s in ('best_validation', 'final32'):
    a = d[d.selection == s]; g = a.groupby(['event', 'group'])
    out += [f'## {s}', '| event | ' + ' | '.join(GR) + ' |', '|---' * 6 + '|']
    out += [f'| {e} | ' + ' | '.join(f"{g.ret.mean()[e, x]:+.2f} ± {g.ret.std()[e, x]:.2f}" for x in GR) + ' |' for e in EV]
    C = [('C','R'),('D','R'),('H','R'),('C','H'),('D','H'),('D','C')]
    out += ['', '| event | ' + ' | '.join(f'{x}-{y}' for x, y in C) + ' |', '|---' * 7 + '|']
    for e in EV:
        m = a[a.event == e].pivot(index='seed', columns='group', values='ret'); cells = []
        for x, y in C:
            v = (m[x] - m[y]).to_numpy(); h = stats.t.ppf(.975, 9) * v.std(ddof=1) / 10**.5
            pairs.append({'selection': s, 'event': e, 'comparison': f'{x}-{y}', 'mean_pp': v.mean(), 'lo': v.mean()-h, 'hi': v.mean()+h, 'wins': int((v > 1e-10).sum())})
            cells.append(f'{v.mean():+.2f} [{v.mean()-h:+.2f}, {v.mean()+h:+.2f}] {(v > 1e-10).sum()}/10')
        out.append(f'| {e} | ' + ' | '.join(cells) + ' |')
    out += ['', '| event/group | mdd | exposure | cost | sharpe | min..max ret | init picked |', '|---' * 7 + '|']
    for e in EV:
        for x in 'RHCD':
            q = a[(a.event == e) & (a.group == x)]
            out.append(f"| {e}/{x} | {q.mdd.mean():.2f} | {q.exp.mean():.1f} | {q.cost.mean():.2f} | {q.sharpe.mean():.2f} | {q.ret.min():+.2f}..{q.ret.max():+.2f} | {init[e, x] if s == 'best_validation' else '-'} |")
    out.append('')
pd.DataFrame(pairs).to_csv(rep / 'paired.csv', index=False); (rep / 'tables.md').write_text('\n'.join(out)); print('\n'.join(out))
