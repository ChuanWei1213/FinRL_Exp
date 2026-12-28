"""Does C - R change with the forecast error level, and by how much? Shape-free test per event and variable
(exploratory, no new runs).

For each event and variable (return / volatility), only the error levels where both sweeps were trained
(e = 0 = exact analyst included, shared by both sweeps), 10 seeds each:
    two-way ANOVA without replication, y = C - R (pp), factors = error level (categorical) x seed (block).
    Error level is a category, so no linear / monotone shape is assumed. Seed is a block because every level of a seed
    shares the same R and the same PPO seed.
    F = MS_level / MS_resid, df = (L - 1, (L - 1)(S - 1)), p = upper tail.
    effect SD sigma_level = sqrt(max((MS_level - MS_resid) / S, 0))  (pp)
        = sqrt(variance of the L level means - noise variance of one level mean), i.e. how far the mean C - R typically
        moves between error levels after removing what seed noise alone would produce. 0 = no detectable level effect.
    partial eta^2 = SS_level / (SS_level + SS_resid).
Influence ratio = effect SD (return) / effect SD (volatility) per event; 95% interval = paired seed bootstrap
(2000 resamples of the 10 seeds with replacement, same resample for both variables, percentile; inf when the
volatility effect SD is 0). With 10 seeds this interval is very wide, so the ratio is descriptive only.
No multiple-comparison correction (6 tests; Bonferroni 0.05 / 6 = 0.0083).

Outputs: level_anova.csv (one row per event x variable), level_anova_ratio.csv (one row per event).
"""
from __future__ import annotations

import argparse
from pathlib import Path
from finrl.experiments.timediff_paths import EXPERIMENT_ROOT

import numpy as np
import pandas as pd
from scipy import stats

EVENTS = ['crash_2020', 'rebound_2020', 'bear_2022']
B, SEED = 2000, 0


def c_minus_r(test_dirs):
    d = pd.concat([pd.read_csv(Path(x) / 'test_per_seed.csv') for x in test_dirs])
    d = d[d['mode'] == 'aligned21'].assign(r=lambda x: 100 * x.net_return)
    R = d[(d.variable == 'ctl') & (d.group == 'R')].set_index(['event', 'seed']).r
    c = d[d.group == 'C'].copy()
    c['C_R'] = c.r.values - R.reindex(pd.MultiIndex.from_frame(c[['event', 'seed']])).values
    ctl = c[c.variable == 'ctl']
    c = pd.concat([c[c.variable.isin(['ret', 'vol'])]] + [ctl.assign(variable=v, error_pct=0) for v in ('ret', 'vol')])
    # keep only levels where both sweeps were trained (same levels for the return and volatility test)
    return c.pivot_table(index=['event', 'error_pct', 'seed'], columns='variable', values='C_R').dropna()


def anova(y):
    """y: levels x seeds array. Two-way ANOVA without replication."""
    L, S = y.shape
    g = y.mean()
    ss_level = S * ((y.mean(axis=1) - g) ** 2).sum()
    ss_seed = L * ((y.mean(axis=0) - g) ** 2).sum()
    ss_resid = ((y - g) ** 2).sum() - ss_level - ss_seed
    df1, df2 = L - 1, (L - 1) * (S - 1)
    ms_level, ms_resid = ss_level / df1, ss_resid / df2
    f = ms_level / ms_resid
    return {'levels': L, 'seeds': S, 'df1': df1, 'df2': df2, 'F': f, 'p': stats.f.sf(f, df1, df2),
            'effect_sd_pp': np.sqrt(max((ms_level - ms_resid) / S, 0)), 'resid_sd_pp': np.sqrt(ms_resid),
            'partial_eta2': ss_level / (ss_level + ss_resid)}


def ratio(sd_ret, sd_vol):
    return np.where(sd_vol > 0, sd_ret / np.where(sd_vol > 0, sd_vol, 1), np.where(sd_ret > 0, np.inf, np.nan))


def main(test_dirs, report):
    w = c_minus_r(test_dirs)
    rng = np.random.default_rng(SEED)
    rows, ratios = [], []
    for event in EVENTS:
        we = w.loc[event]
        lv = sorted(we.index.get_level_values('error_pct').unique())
        assert we.groupby(level='error_pct').size().eq(10).all()
        y = {var: we[var].unstack('seed').loc[lv].to_numpy() for var in ('ret', 'vol')}
        for var in ('ret', 'vol'):
            rows.append({'event': event, 'variable': var, 'error_min': lv[0], 'error_max': lv[-1],
                         'error_levels': ' '.join(f'{x:g}' for x in lv), **anova(y[var])})
        idx = rng.integers(0, 10, (B, 10))
        boot = np.array([[anova(y[var][:, i])['effect_sd_pp'] for var in ('ret', 'vol')] for i in idx])
        rb = ratio(boot[:, 0], boot[:, 1])
        lo, hi = np.quantile(rb[~np.isnan(rb)], [.025, .975], method='inverted_cdf')
        ratios.append({'event': event, 'effect_sd_ret': rows[-2]['effect_sd_pp'], 'effect_sd_vol': rows[-1]['effect_sd_pp'],
                       'ratio_ret_over_vol': float(ratio(np.array(rows[-2]['effect_sd_pp']), np.array(rows[-1]['effect_sd_pp']))),
                       'ratio_lo': lo, 'ratio_hi': hi, 'boot_vol_sd_zero_share': float((boot[:, 1] == 0).mean())})
    res, rat = pd.DataFrame(rows), pd.DataFrame(ratios)
    res.to_csv(Path(report) / 'level_anova.csv', index=False)
    rat.to_csv(Path(report) / 'level_anova_ratio.csv', index=False)
    print(res.drop(columns='error_levels').round(3).to_string())
    print(rat.round(2).to_string())


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    root = EXPERIMENT_ROOT / 'e1_tolerance'
    p.add_argument('--test-dirs', nargs='+', default=[root / x for x in ('ppo', 'ppo_ext80', 'ppo_ext100')])
    p.add_argument('--report', default=root / 'report_round3')
    a = p.parse_args()
    main(a.test_dirs, a.report)
