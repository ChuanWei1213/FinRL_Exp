"""Reward curves of the E0 run trained to ~1M steps (124 updates x 8,064 steps).

Read off at the update nearest each 25k-step mark (k * 25,000, k = 1..40; update 0 =
initialization for the deterministic evaluations). Four rewards per checkpoint:
  rollout     training rollout reward (stochastic actions; mean of the last 100
              completed k+21-day episodes, logged before each gradient update)
  fixed_train deterministic 21-day suffix reward on a fixed train sample
              (R: 64 real paths; H/C/D: 64 real + 64 synthetic, equal weight)
  real_val    deterministic 21-day suffix reward on the 24 real 2018-2019 windows
              (all 22 k averaged) - the checkpoint-selection score
  syn_val     same on the group's 400 synthetic validation paths (H/C/D)
Each value: mean over 10 seeds (sd across seeds). Writes report/ CSVs, figures, tables.md.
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
from matplotlib.lines import Line2D

EVENTS = ['crash_2020', 'rebound_2020', 'bear_2022']
EN = {'crash_2020': '2020 crash', 'rebound_2020': '2020 rebound', 'bear_2022': '2022 bear'}
ZH = {'crash_2020': '2020 急跌', 'rebound_2020': '2020 反彈', 'bear_2022': '2022 熊市'}
GROUPS = ['R', 'H', 'C', 'D']
COL = {'R': '#2a78d6', 'H': '#eb6834', 'C': '#1baf7a', 'D': '#1baf7a'}
LS = {'R': '-', 'H': '-', 'C': '-', 'D': (0, (4, 2))}
BATCH = 8064
MARKS = [round(k * 25_000 / BATCH) for k in range(1, 41)]  # update nearest each 25k mark
INK, INK2, GRID = '#0b0b0b', '#52514e', '#e4e3df'
plt.rcParams.update({'font.size': 9, 'axes.edgecolor': INK2, 'axes.labelcolor': INK2, 'xtick.color': INK2,
                     'ytick.color': INK2, 'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': .6,
                     'axes.spines.top': False, 'axes.spines.right': False, 'legend.frameon': False,
                     'lines.linewidth': 2, 'figure.dpi': 150, 'savefig.bbox': 'tight'})


def load(out, complete_only=True):
    rows = []
    for job in sorted((Path(out) / 'jobs').iterdir()):
        cfg = json.loads((job / 'job.json').read_text())
        status = json.loads((job / 'status.json').read_text())['status'] if (job / 'status.json').exists() else 'running'
        if complete_only and status != 'complete':
            continue
        if not (job / 'updates.csv').exists():
            continue
        upd = pd.read_csv(job / 'updates.csv').set_index('update')
        val = {r['update']: r for r in json.loads((job / 'validation_returns.json').read_text())}
        event = next(e for e in EVENTS if cfg['case'].startswith(e))
        for u, r in val.items():
            mix = r['train_real'] + r['train_synthetic'] if cfg['group'] != 'R' else r['train_real']
            rows.append({'job': job.name, 'event': event, 'group': cfg['group'], 'seed': cfg['seed'], 'update': u,
                         'steps': u * BATCH,
                         'rollout': upd.rollout_reward_mean.get(u, np.nan) if u > 0 else np.nan,
                         'fixed_train': float(np.mean(mix)), 'real_val': float(np.mean(r['real'])),
                         'syn_val': float(np.mean(r['synthetic'])) if r['synthetic'] else np.nan,
                         'approx_kl': upd.approx_kl.get(u, np.nan) if u > 0 else np.nan})
    return pd.DataFrame(rows)


def summarize(d):
    g = d.groupby(['event', 'group', 'update'])
    s = g[['rollout', 'fixed_train', 'real_val', 'syn_val', 'approx_kl']].agg(['mean', 'std'])
    s.columns = [f'{a}_{b}' for a, b in s.columns]
    s['n_seeds'] = g.seed.nunique()
    s = s.reset_index()
    s['steps'] = s['update'] * BATCH
    return s


METRICS = [('rollout', 'training rollout reward\n(stochastic, k+21 days)'),
           ('fixed_train', 'fixed train sample\n(deterministic, 21-day suffix)'),
           ('real_val', '2018-19 real validation\n(deterministic, 21-day suffix)'),
           ('syn_val', 'synthetic validation\n(deterministic, 21-day suffix)')]


def fig_curves(s, rep):
    fig, axes = plt.subplots(len(METRICS), 3, figsize=(13, 12), sharex=True)
    for i, (m, label) in enumerate(METRICS):
        for j, event in enumerate(EVENTS):
            ax = axes[i, j]
            for group in GROUPS:
                x = s[(s.event == event) & (s.group == group)].dropna(subset=[f'{m}_mean'])
                if x.empty:
                    continue
                ax.plot(x.steps / 1e3, x[f'{m}_mean'], color=COL[group], ls=LS[group], lw=1.6)
                if group != 'D':
                    ax.fill_between(x.steps / 1e3, x[f'{m}_mean'] - x[f'{m}_std'], x[f'{m}_mean'] + x[f'{m}_std'],
                                    color=COL[group], alpha=.10, lw=0)
            ax.axvline(32 * BATCH / 1e3, color=INK2, lw=.8, ls=':')
            if i == 0:
                ax.set_title(EN[event], loc='left', color=INK, fontsize=10)
                ax.text(32 * BATCH / 1e3, 1.0, ' original E0 length (258k)', transform=ax.get_xaxis_transform(),
                        fontsize=7, color=INK2, va='top')
            if j == 0:
                ax.set_ylabel(label)
            if i == len(METRICS) - 1:
                ax.set_xlabel('PPO steps (thousands)')
    handles = [Line2D([], [], color=COL[g], ls=LS[g], lw=2, label=g) for g in GROUPS]
    fig.legend(handles=handles, loc='lower center', ncol=4, bbox_to_anchor=(.5, -.015))
    fig.suptitle('E0 to ~1M steps: mean over 10 seeds (band = ±1 seed sd; D shown without band). Rewards = 100 x log wealth ratio after 0.25% fees. '
                 'Each panel has its own y range.', x=.01, ha='left', fontsize=9, color=INK2)
    fig.tight_layout(rect=(0, .02, 1, .98))
    fig.savefig(rep / 'fig1_reward_curves_1m.png'); plt.close(fig)


def fig_best_update(d, rep):
    best = d.loc[d.groupby('job').real_val.idxmax()]
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.2), sharey=True)
    for j, event in enumerate(EVENTS):
        ax = axes[j]
        for k, group in enumerate(GROUPS):
            x = best[(best.event == event) & (best.group == group)]
            ax.scatter(x.steps / 1e3, np.full(len(x), k) + np.random.default_rng(0).uniform(-.15, .15, len(x)),
                       s=26, color=COL[group], edgecolor='white', lw=.8, marker='o' if group != 'D' else 's')
        ax.axvline(32 * BATCH / 1e3, color=INK2, lw=.8, ls=':')
        ax.set_yticks(range(4), GROUPS)
        ax.set_title(EN[event], loc='left', color=INK, fontsize=10)
        ax.set_xlabel('step of the best 2018-19 real-validation checkpoint (thousands)')
    fig.suptitle('Where the validation-selected checkpoint falls when training runs to ~1M steps (one point per seed; 0 = initialization)',
                 x=.01, ha='left', fontsize=9, color=INK2)
    fig.tight_layout()
    fig.savefig(rep / 'fig2_best_validation_step.png'); plt.close(fig)
    return best


def tables(s, d, best, rep):
    md = []
    show = [0] + [m for m in MARKS if m in (3, 6, 12, 31, 62, 93, 124)] + [32]
    show = sorted(set(show))
    for m, title in [('rollout', '訓練 rollout reward（隨機動作，k＋21 日）'), ('fixed_train', '固定 train 樣本（確定性，21 日）'),
                     ('real_val', '2018–19 真實 val（確定性，21 日）'), ('syn_val', '合成 val（確定性，21 日）')]:
        md.append(f'## {title}')
        header = ['情境', '組別'] + [f'{u * BATCH / 1e3:.0f}k' for u in show]
        rows = []
        for event in EVENTS:
            for group in GROUPS:
                x = s[(s.event == event) & (s.group == group)].set_index('update')
                if x.empty or x[f'{m}_mean'].isna().all():
                    continue
                rows.append([ZH[event], group] + [f'{x.loc[u, f"{m}_mean"]:.2f}' if u in x.index and pd.notna(x.loc[u, f'{m}_mean']) else '–'
                                                  for u in show])
        md.append('| ' + ' | '.join(header) + ' |\n| ' + ' | '.join(['---'] * len(header)) + ' |\n' +
                  '\n'.join('| ' + ' | '.join(r) + ' |' for r in rows))
    md.append('## 2018–19 真實 val 最佳 checkpoint 的位置（10 seeds）')
    rows = []
    for event in EVENTS:
        for group in GROUPS:
            x = best[(best.event == event) & (best.group == group)]
            if x.empty:
                continue
            rows.append([ZH[event], group, f'{int((x["update"] == 0).sum())}/{len(x)}', f'{int((x["update"] <= 32).sum())}/{len(x)}',
                         f'{x.steps.median() / 1e3:.0f}k', f'{x.steps.min() / 1e3:.0f}k–{x.steps.max() / 1e3:.0f}k'])
    md.append('| 情境 | 組別 | 選到初始化 | 落在 258k 以內 | 中位數步數 | 範圍 |\n| --- | --- | --- | --- | --- | --- |\n' +
              '\n'.join('| ' + ' | '.join(r) + ' |' for r in rows))
    (rep / 'tables.md').write_text('\n\n'.join(md) + '\n')


def determinism_check(d, e1_out):
    """First 32 updates should reproduce the E1 run's E0 jobs (same worker, seed, banks)."""
    if e1_out is None or not Path(e1_out).exists():
        return None
    rows = []
    for job in d.job.unique():
        ref = Path(e1_out) / 'jobs' / job / 'validation_returns.json'
        if not ref.exists():
            continue
        r = {x['update']: float(np.mean(x['real'])) for x in json.loads(ref.read_text())}
        mine = d[(d.job == job) & (d['update'] <= 32)].set_index('update').real_val
        rows.append(float(np.max(np.abs(mine - pd.Series(r).reindex(mine.index)))))
    return {'jobs_compared': len(rows), 'max_abs_diff_real_val_first32': max(rows) if rows else None}


def main(out, e1_out, partial):
    rep = Path(out) / 'report'
    rep.mkdir(exist_ok=True)
    d = load(out, complete_only=not partial)
    s = summarize(d)
    d.to_csv(rep / 'reward_per_seed.csv', index=False)
    s.to_csv(rep / 'reward_summary.csv', index=False)
    s[s['update'].isin([0] + MARKS)].to_csv(rep / 'reward_summary_25k.csv', index=False)
    fig_curves(s, rep)
    best = fig_best_update(d, rep)
    best.to_csv(rep / 'best_validation_checkpoint.csv', index=False)
    tables(s, d, best, rep)
    check = determinism_check(d, e1_out)
    (rep / 'determinism_check.json').write_text(json.dumps(check, indent=2) + '\n')
    print('jobs', d.job.nunique(), 'updates max', d['update'].max(), 'determinism', check)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--out', default=str(EXPERIMENT_ROOT / 'e0_1m/ppo'))
    p.add_argument('--e1-out', default=str(EXPERIMENT_ROOT / 'e1_analysts/ppo'))
    p.add_argument('--partial', action='store_true', help='include unfinished jobs (progress check)')
    a = p.parse_args()
    main(a.out, a.e1_out, a.partial)
