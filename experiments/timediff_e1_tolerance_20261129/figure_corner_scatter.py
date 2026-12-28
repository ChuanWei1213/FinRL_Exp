"""Four-corner table as a scatter: x = return forecast error, y = volatility forecast error (relative, %).
Display only, no new runs.

Colour = mean C - R (pp, 10 seeds), one diverging scale shared by all panels (red < 0 < blue, grey at 0).
Squares = corners only (set A / B); the exact analyst's C - R is given in each panel title for reference.
Black ring = 95% t interval includes 0. x = generation failed (not trained). Corners are labelled with their value.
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
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.lines import Line2D

EVENTS = ['crash_2020', 'rebound_2020', 'bear_2022']
EN = {'crash_2020': '2020 crash', 'rebound_2020': '2020 rebound', 'bear_2022': '2022 bear'}
INK, INK2, GRID = '#0b0b0b', '#52514e', '#e4e3df'
CMAP = LinearSegmentedColormap.from_list('div', ['#b3261e', '#e34948', '#d9d8d3', '#86b6ef', '#2a78d6', '#104281'])
plt.rcParams.update({'font.size': 9, 'axes.edgecolor': INK2, 'axes.labelcolor': INK2, 'xtick.color': INK2,
                     'ytick.color': INK2, 'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': .6,
                     'axes.spines.top': False, 'axes.spines.right': False, 'legend.frameon': False,
                     'figure.dpi': 150, 'savefig.bbox': 'tight'})


def main(corners, points, report):
    rep = Path(report)
    cor = pd.read_csv(corners)
    pts = pd.read_csv(points)
    exact = pts[pts.error_pct == 0].drop_duplicates('event').set_index('event').C_R_mean
    norm = TwoSlopeNorm(vcenter=0, vmin=min(cor.C_R_mean.min(), -1), vmax=cor.C_R_mean.max())

    fig, axes = plt.subplots(1, 3, figsize=(16, 5.4), constrained_layout=True)
    for ax, event in zip(axes, EVENTS):
        ax.axhline(0, color=GRID, lw=1.2, zorder=0)
        ax.axvline(0, color=GRID, lw=1.2, zorder=0)
        c = cor[(cor.event == event) & ~cor.generation_failed]
        ring = (c.C_R_lo <= 0).to_numpy()
        ax.scatter(c.ret_error_pct, c.vol_error_pct, c=c.C_R_mean, cmap=CMAP, norm=norm, s=260, marker='s', zorder=4,
                   edgecolors=np.where(ring, INK, 'white'), linewidths=np.where(ring, 2, 1))
        for q in c.itertuples():
            ax.annotate(f'{q.C_R_mean:+.2f}', (q.ret_error_pct, q.vol_error_pct), xytext=(0, 13), textcoords='offset points',
                        ha='center', va='bottom', fontsize=8.5, color=INK, fontweight='bold' if q.C_R_mean < 0 else 'normal')
        g = cor[(cor.event == event) & cor.generation_failed]
        ax.scatter(g.ret_error_pct, g.vol_error_pct, marker='x', color=INK2, s=110, lw=2.2, zorder=4)
        for q in g.itertuples():
            ax.annotate('gen. failed', (q.ret_error_pct, q.vol_error_pct), xytext=(0, 13), textcoords='offset points',
                        ha='center', va='bottom', fontsize=8, color=INK2)
        ax.set_xlim(-95, 115); ax.set_ylim(-95, 118)
        ax.set_xticks(range(-80, 101, 20)); ax.set_yticks(range(-80, 101, 20))
        ax.set_aspect('equal')
        ax.set_title(f'{EN[event]}   (exact analyst: C − R {exact[event]:+.2f})', loc='left', color=INK, fontsize=10)
        ax.set_xlabel('return forecast error e (%)   − = magnitude under-stated')
    axes[0].set_ylabel('volatility forecast error e (%)')
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=CMAP), ax=axes, shrink=.8, pad=.01)
    cb.set_label('C − R (pp, mean of 10 seeds)', color=INK2)
    cb.ax.axhline(0, color=INK, lw=1)
    handles = [Line2D([], [], marker='s', ls='', ms=11, mfc='#d9d8d3', mec='white', label='corner (both wrong; value labelled)'),
               Line2D([], [], marker='s', ls='', ms=11, mfc='white', mec=INK, mew=2, label='black ring = 95% interval includes 0'),
               Line2D([], [], marker='x', ls='', ms=8, color=INK2, mew=2, label='generation failed (not trained)')]
    fig.legend(handles=handles, loc='lower center', ncol=3, bbox_to_anchor=(.45, -.07))
    fig.suptitle('Four-corner check as a map: colour = C − R on the real event (21 days, all-cash start); '
                 'set A = outer corners, set B = ±40% corners', x=.01, ha='left', fontsize=9, color=INK2)
    fig.savefig(rep / 'fig_corners_map.png'); plt.close(fig)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    root = EXPERIMENT_ROOT / 'e1_tolerance'
    p.add_argument('--corners', default=root / 'report_corners/corner_results.csv')
    p.add_argument('--points', default=root / 'report_round3/tolerance_points.csv')
    p.add_argument('--report', default=root / 'report_corners')
    a = p.parse_args()
    main(a.corners, a.points, a.report)
