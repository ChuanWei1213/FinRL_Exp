"""Summaries for the imperfect-analyst (E1) experiment.

Pairing: every comparison is within the same event, PPO seed and selection rule.
E1 pooled = for each seed, average over the five analysts first, then a t interval
over the 10 seed values (analysts share seeds, so analyst-seed rows are not independent).
"""
from __future__ import annotations
import argparse
from pathlib import Path
from finrl.experiments.timediff_paths import EXPERIMENT_ROOT
import numpy as np
import pandas as pd
from scipy import stats

EVENTS = ['crash_2020', 'rebound_2020', 'bear_2022']
LABEL = {'crash_2020': '2020 Crash', 'rebound_2020': '2020 Rebound', 'bear_2022': '2022 Bear'}


def ci(values):
    values = np.asarray(values, float)
    n = len(values)
    mean = values.mean()
    half = stats.t.ppf(.975, n - 1) * values.std(ddof=1) / np.sqrt(n) if n > 1 else np.nan
    return mean, mean - half, mean + half, int((values > 1e-12).sum()), int((np.abs(values) <= 1e-12).sum()), int((values < -1e-12).sum())


def main(out, gen):
    out = Path(out)
    report = out / 'report'
    report.mkdir(exist_ok=True)
    m = pd.read_csv(out / 'test_per_seed.csv')
    m = m[m['mode'] == 'aligned21']  # the only event test (no timing forecast)
    m['ret'] = 100 * m.net_return
    m['mdd'] = 100 * m.max_drawdown
    forecasts = pd.concat([pd.read_csv(Path(gen) / f'f{a}' / 'forecasts.csv') for a in range(5)])
    forecasts = forecasts.drop_duplicates('forecast_id').set_index('forecast_id')

    # 1. Paired differences, E0 vs pooled E1, by selection/mode/event.
    rows = []
    first = m[m.period == 'first21']
    for (selection, mode, event), d in first.groupby(['selection', 'mode', 'event']):
        wide = d.pivot_table(index=['setting', 'analyst', 'seed'], columns='group', values='ret')
        for setting in ('E0', 'E1'):
            w = wide.loc[setting]
            seed_means = w.groupby(level='seed').mean()  # average analysts within seed
            for a, b in [('C', 'R'), ('C', 'H'), ('D', 'R'), ('D', 'H'), ('D', 'C'), ('C', 'equal_weight')]:
                mean, lo, hi, win, tie, loss = ci(seed_means[a] - seed_means[b])
                rows.append({'selection': selection, 'mode': mode, 'event': event, 'setting': setting,
                             'comparison': f'{a}-{b}', 'mean_pp': mean, 'ci_low': lo, 'ci_high': hi,
                             'seed_wins': win, 'seed_ties': tie, 'seed_losses': loss})
        # E1 minus E0 for C and D: cost of analyst error.
        for g in ('C', 'D'):
            e0 = wide.loc['E0'][g].groupby(level='seed').mean()
            e1 = wide.loc['E1'][g].groupby(level='seed').mean()
            mean, lo, hi, win, tie, loss = ci(e1 - e0)
            rows.append({'selection': selection, 'mode': mode, 'event': event, 'setting': 'E1-E0',
                         'comparison': f'{g}(E1)-{g}(E0)', 'mean_pp': mean, 'ci_low': lo, 'ci_high': hi,
                         'seed_wins': win, 'seed_ties': tie, 'seed_losses': loss})
    paired = pd.DataFrame(rows)
    paired.to_csv(report / 'paired_effects.csv', index=False)

    # 2. Per-analyst effect with that analyst's forecast errors.
    per = []
    for (selection, mode, case), d in first[first.setting == 'E1'].groupby(['selection', 'mode', 'case']):
        w = d.pivot_table(index='seed', columns='group', values='ret')
        f = forecasts.loc[case]
        for a, b in [('C', 'R'), ('C', 'H'), ('D', 'R')]:
            mean, lo, hi, win, tie, loss = ci(w[a] - w[b])
            per.append({'selection': selection, 'mode': mode, 'case': case, 'event': f.event,
                        'analyst': int(f.forecast_seed), 'comparison': f'{a}-{b}', 'mean_pp': mean,
                        'ci_low': lo, 'ci_high': hi, 'seed_wins': win, 'seed_losses': loss,
                        'return_error_pp': 100 * (f.predicted_return - f.actual_return),
                        'vol_error_pp': 100 * (f.predicted_volatility - f.actual_volatility)})
    per = pd.DataFrame(per)
    per.to_csv(report / 'per_analyst_effects.csv', index=False)

    # 3. Paper-style table: rows R, H, C(E0), C(E1), D(E0), D(E1), EW; Sharpe/MDD/Return per event.
    rows = []
    for (selection, mode), d in first.groupby(['selection', 'mode']):
        for event in EVENTS:
            e = d[d.event == event]
            specs = [('R', 'E0', 'R'), ('H', 'E0', 'H'), ('C (E0, exact analyst)', 'E0', 'C'),
                     ('C (E1, 5 analysts)', 'E1', 'C'), ('D (E0, exact analyst)', 'E0', 'D'),
                     ('D (E1, 5 analysts)', 'E1', 'D'), ('Equal weight', 'E0', 'equal_weight')]
            for label, setting, group in specs:
                x = e[(e.setting == setting) & (e.group == group)]
                seed_means = x.groupby('seed')[['sharpe', 'mdd', 'ret']].mean()
                rows.append({'selection': selection, 'mode': mode, 'event': event, 'method': label,
                             **{f'{k}_mean': seed_means[k].mean() for k in ('sharpe', 'mdd', 'ret')},
                             **{f'{k}_sd': seed_means[k].std(ddof=1) for k in ('sharpe', 'mdd', 'ret')}})
    table = pd.DataFrame(rows)
    table.to_csv(report / 'method_table.csv', index=False)

    # 4. Initialization selected counts.
    sel = pd.read_csv(out / 'selected_checkpoints.csv')
    sel = sel[sel.selection == 'best_validation']
    sel['setting'] = np.where(sel.case.str.contains('_E1_'), 'E1', np.where(sel.case.str.contains('_E0_'), 'E0', '-'))
    sel['event'] = sel.case.str.extract(r'^(crash_2020|rebound_2020|bear_2022)')[0]
    init = sel.groupby(['event', 'group', 'setting']).initialization_selected.agg(['sum', 'count']).reset_index()
    init.to_csv(report / 'initialization_selected.csv', index=False)

    pd.set_option('display.width', 220)
    pd.set_option('display.max_rows', 400)
    print('== paired effects (first21, pp) ==')
    show = paired[paired.comparison.isin(['C-R', 'C-H', 'D-R', 'C(E1)-C(E0)', 'D(E1)-D(E0)'])]
    print(show.round(2).to_string(index=False))
    print('\n== per analyst C-H ==')
    print(per[per.comparison == 'C-H'].round(2).to_string(index=False))
    print('\n== method table ==')
    print(table.round(2).to_string(index=False))
    print('\n== initialization selected ==')
    print(init.to_string(index=False))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--out', default=str(EXPERIMENT_ROOT / 'e1_analysts/ppo'))
    p.add_argument('--gen', default=str(EXPERIMENT_ROOT / 'e1_analysts/generation'))
    a = p.parse_args()
    main(a.out, a.gen)
