# SPDX-License-Identifier: GPL-3.0-or-later
"""Plots of signed reattachment errors, using only published step reports."""
import csv
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure

from .unified_core import read

SERIES = (('Midspan', 'error_pct', '#006981'), ('Span average', 'span_error_pct', '#be631a'))


def viewed_history(run, current):
    """One row per observed checkpoint, including nulls where shear never reversed."""
    rows = {}
    def add(d):
        if d['benchmark'] != current['benchmark']:
            return
        it = d['checkpoint_step']
        if it > current['checkpoint_step']:
            return
        r = d['estimates'][0]
        rows[it] = dict(iteration=it, mid_H=r['mid_H'], span_H=r['span_H'],
                        error_pct=r['error_pct'], span_error_pct=r['span_error_pct'])

    for name in sorted((Path(run)/'benchmark_live').glob('it_*/summary.json')):
        try:
            add(read(name))
        except (OSError, ValueError, KeyError, IndexError, TypeError):
            continue
    add(current)
    return [rows[k] for k in sorted(rows)]


def figure(data):
    fig = Figure(figsize=(10, 5.5), layout='constrained')
    now, trend = fig.subplots(2, 1, gridspec_kw={'height_ratios':[1.12,1]})
    fig.suptitle(f"Reattachment error vs Vogel–Eaton   •   Reference 6.667 H   •   Iteration {data['checkpoint_step']:,}",
                 fontsize=12, fontweight='bold')
    methods = ['Model shear', 'Centroid velocity', 'Wall velocity']
    y = np.arange(3)
    now.axvline(0., lw=1., color='#586c79')
    largest = max([1.] + [abs(r[k]) for r in data['estimates'] for _, k, _ in SERIES if r[k] is not None])
    for i, (label, key, color) in enumerate(SERIES):
        values = [r[key] for r in data['estimates']]
        pos = y + (i-.5)*.34
        now.barh(pos, [v if v is not None else 0. for v in values], height=.27,
                 color=color, label=label)
        for p, v in zip(pos, values):
            positive = v is None or v>=0.
            now.annotate('No crossing' if v is None else f'{v:+.2f}%',
                         (0. if v is None else v, p), xytext=(5 if positive else -5,0),
                         textcoords='offset points', ha='left' if positive else 'right',
                         va='center', color=color, fontsize=9, fontweight='bold')
        rows = data['viewed_history']
        trend.plot([r['iteration'] for r in rows],
                   [r[key] if r[key] is not None else np.nan for r in rows],
                   marker='o' if i==0 else 's', ms=4, color=color, label=label, lw=1.7)
    now.set(yticks=y, yticklabels=methods, ylim=(2.55,-.55), xlim=(-1.35*largest,1.35*largest),
            xlabel='Signed error in reattachment length (%)')
    now.grid(axis='x', alpha=.18)
    trend.axhline(0., color='#586c79', ls='--', lw=1.)
    trend.set(xlabel='Viewed checkpoint (iteration)', ylabel='Model shear error (%)')
    trend.grid(alpha=.2)
    trend.ticklabel_format(axis='x', useOffset=False, style='plain')
    if len(rows)==1:
        trend.set_xticks([rows[0]['iteration']])
        trend.set_xlim(rows[0]['iteration']-.5,rows[0]['iteration']+.5)
    else:
        margin=.04*(rows[-1]['iteration']-rows[0]['iteration'])
        trend.set_xlim(rows[0]['iteration']-margin,rows[-1]['iteration']+margin)
    if not any(r[key] is not None for r in rows for _,key,_ in SERIES):
        trend.text(.5,.68,'Waiting for a reverse-to-forward shear crossing',transform=trend.transAxes,ha='center')
    trend.legend(loc='best', ncol=2, fontsize=9)
    return fig


def export(folder, data):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    rows = data['viewed_history']
    with (folder/'reattachment_history.csv').open('w',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    fig = figure(data)
    FigureCanvasAgg(fig)
    fig.savefig(folder/'reattachment_errors.png', dpi=155)
    fig.clear()
