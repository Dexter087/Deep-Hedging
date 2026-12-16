"""A3 pilot analysis: plots and tables from a finished modern_clamp_ablation.py run folder.

Run from the project root after the pilot:
    python experiments/clamp_ablation/pilot_analysis.py --run <pilot output folder>

Reads only files the training script wrote (summary.json, history.csv, model.pth);
writes into <run>/analysis/:
    pilot_table.csv            final test metrics, one row per (cost, method)
    pilot_diff_vs_ww_hard.csv  differences to WW_HARD within each cost (same seed/device)
    pilot_validation.png       validation loss vs epoch, one panel per cost
    pilot_training.png         training loss and gradient norm vs epoch
    pilot_bands.png            learned bands at time-to-maturity 15/365 (diagnostic)
    pilot_checks.txt           completeness / NaN / near-zero-gradient checks

Comparisons are only made within one cost, one seed and one device. One seed,
2,048 paths and 100 epochs: descriptive, not statistically conclusive.
"""
import argparse
import json
import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / 'modern'))
import modern_clamp_ablation as ablation  # noqa: E402
base = ablation.base

METHODS = ['WW_HARD', 'WW_NTBN', 'WW_SOFTPLUS']
LABEL = {'WW_HARD': 'WW_HARD (hard clamp)', 'WW_NTBN': 'WW_NTBN (tanh, 2026)', 'WW_SOFTPLUS': 'WW_SOFTPLUS (ours)'}
STYLE = {'WW_HARD': '-', 'WW_NTBN': '--', 'WW_SOFTPLUS': '-.'}
TABLE_COLS = ['test_loss', 'premium', 'price_spread', 'mean_turnover', 'mean_transaction_cost',
              'no_trade_fraction', 'no_trade_fraction_lt_1e-5', 'no_trade_fraction_lt_1e-3',
              'trade_frequency', 'trade_frequency_gt_1e-5', 'trade_frequency_gt_1e-3',
              'pnl_std', 'cvar95_loss', 'mean_band_halfwidth', 'degenerate_band_fraction',
              'near_zero_grad_epochs', 'runtime_seconds']


def load(run):
    rows, hists = [], {}
    for folder in sorted(p for p in run.iterdir() if p.is_dir() and (p / 'summary.json').exists()):
        s = json.loads((folder / 'summary.json').read_text())
        s['folder'] = folder.name
        rows.append(s)
        hists[(s['option'], s['cost'], s['method'], s['seed'])] = pd.read_csv(folder / 'history.csv')
    return pd.DataFrame(rows), hists


def checks(df, hists, run, expected):
    lines = []
    def add(text, ok): lines.append(f'[{"PASS" if ok else "FAIL"}] {text}')
    add(f'{len(df)} of {expected} expected runs finished', len(df) == expected)
    for (cost, seed), g in df.groupby(['cost', 'seed']):
        add(f'cost {cost:.6g} seed {seed}: all three methods present (matched group)', set(g.method) == set(METHODS))
    for key, h in hists.items():
        later = h[h.epoch > 0]
        finite = bool(later.train_loss.map(math.isfinite).all() and later.grad_norm.map(math.isfinite).all())
        add(f'{key[2]} cost {key[1]:.6g}: finite training loss and gradient norm', finite)
        nz = int((later.grad_norm < ablation.NEAR_ZERO_GRAD).sum())
        lines.append(f'       {key[2]} cost {key[1]:.6g}: epochs with gradient norm < 1e-8: {nz}; '
                     f'min gradient norm {later.grad_norm.min():.3e}')
    cfg = json.loads((run / 'config.json').read_text())
    lines.append(f'config: {json.dumps(cfg)}')
    return lines


def table(df):
    t = df[['option', 'cost', 'seed', 'method'] + [c for c in TABLE_COLS if c in df.columns]]
    t = t.assign(method=pd.Categorical(t.method, METHODS, ordered=True)).sort_values(['option', 'cost', 'seed', 'method'])
    diffs = []
    for (option, cost, seed), g in t.groupby(['option', 'cost', 'seed'], observed=True):
        ref = g[g.method == 'WW_HARD']
        if ref.empty:
            continue
        for _, r in g.iterrows():
            d = {'option': option, 'cost': cost, 'seed': seed, 'method': r.method}
            for c in ('test_loss', 'premium', 'price_spread', 'mean_turnover', 'mean_transaction_cost',
                      'trade_frequency_gt_1e-3', 'pnl_std', 'cvar95_loss'):
                d[f'{c}_minus_ww_hard'] = r[c] - ref[c].iloc[0]
            d['price_spread_ratio_to_ww_hard'] = r.price_spread / ref.price_spread.iloc[0] if ref.price_spread.iloc[0] else float('nan')
            diffs.append(d)
    return t, pd.DataFrame(diffs)


def plot_validation(df, hists, out):
    costs = sorted(df.cost.unique())
    fig, axes = plt.subplots(1, len(costs), figsize=(6.5 * len(costs), 4.6), squeeze=False)
    for ax, cost in zip(axes[0], costs):
        for (option, c, method, seed), h in hists.items():
            if c != cost:
                continue
            v = h.dropna(subset=['validation_loss'])
            ax.plot(v.epoch, v.validation_loss, STYLE[method], marker='o', label=LABEL[method])
        ax.set(title=f'{option}: cost = {cost:.6g}, seed {seed}', xlabel='epoch', ylabel='validation loss  E[exp(-P&L)]')
        ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(out / 'pilot_validation.png', dpi=180); plt.close(fig)


def plot_training(df, hists, out):
    costs = sorted(df.cost.unique())
    fig, axes = plt.subplots(2, len(costs), figsize=(6.5 * len(costs), 8), squeeze=False)
    for j, cost in enumerate(costs):
        for (option, c, method, seed), h in hists.items():
            if c != cost:
                continue
            t = h[h.epoch > 0]
            axes[0, j].plot(t.epoch, t.train_loss, STYLE[method], lw=1.2, label=LABEL[method])
            axes[1, j].plot(t.epoch, t.grad_norm, STYLE[method], lw=1.2, label=LABEL[method])
        axes[0, j].set(title=f'training loss, cost = {cost:.6g}', xlabel='epoch', ylabel='E[exp(-P&L)] (training batch)')
        axes[1, j].set(title=f'global parameter gradient norm, cost = {cost:.6g}', xlabel='epoch', ylabel='||grad||', yscale='log')
        axes[0, j].legend(fontsize=8); axes[1, j].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(out / 'pilot_training.png', dpi=180); plt.close(fig)


def plot_bands(df, run, out):
    """European bands at 15 days to maturity (as in paper_reproduction_v2's band plot)."""
    eu = df[df.option == 'european']
    if eu.empty:
        return
    costs = sorted(eu.cost.unique())
    s = torch.linspace(-0.1, 0.1, 201)
    x = torch.stack([s, torch.full_like(s, 15 / 365), torch.full_like(s, base.SIGMA)], -1)
    d, g = base.greeks(x, 'european')
    spot = base.STRIKE['european'] * s.exp()
    fig, axes = plt.subplots(1, len(costs), figsize=(6.5 * len(costs), 4.6), squeeze=False)
    for ax, cost in zip(axes[0], costs):
        ax.plot(s, d, ':', color='black', label='BS delta')
        for _, r in eu[eu.cost == cost].iterrows():
            m = ablation.make_model('european', r.method, r.beta)
            m.load_state_dict(torch.load(run / r.folder / 'model.pth', map_location='cpu', weights_only=True))
            with torch.no_grad():
                lo, hi = m.bounds(x, d, g, spot, cost)
            line, = ax.plot(s, lo, STYLE[r.method], lw=1.4, label=LABEL[r.method])
            ax.plot(s, hi, STYLE[r.method], lw=1.4, color=line.get_color())
        ax.set(title=f'learned bands at 15/365 to maturity, cost = {cost:.6g}', xlabel='log moneyness', ylabel='hedge ratio')
        ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(out / 'pilot_bands.png', dpi=180); plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run', type=Path, required=True)
    p.add_argument('--expected', type=int, default=6)
    a = p.parse_args()
    out = a.run / 'analysis'; out.mkdir(exist_ok=True)
    df, hists = load(a.run)
    if df.empty:
        sys.exit(f'No finished runs in {a.run}')
    lines = checks(df, hists, a.run, a.expected)
    (out / 'pilot_checks.txt').write_text('\n'.join(lines) + '\n')
    t, diffs = table(df)
    t.to_csv(out / 'pilot_table.csv', index=False)
    diffs.to_csv(out / 'pilot_diff_vs_ww_hard.csv', index=False)
    plot_validation(df, hists, out); plot_training(df, hists, out); plot_bands(df, a.run, out)

    pd.set_option('display.width', 250); pd.set_option('display.max_columns', 30)
    print('\n'.join(lines))
    view = ['cost', 'method', 'test_loss', 'premium', 'price_spread', 'mean_turnover', 'mean_transaction_cost',
            'trade_frequency', 'trade_frequency_gt_1e-5', 'trade_frequency_gt_1e-3', 'no_trade_fraction_lt_1e-3',
            'pnl_std', 'cvar95_loss', 'mean_band_halfwidth', 'degenerate_band_fraction', 'runtime_seconds']
    print('\nFinal test metrics (one seed; compare only within a cost):')
    print(t[view].to_string(index=False, float_format='%.6g'))
    print('\nDifferences to WW_HARD within each cost:')
    print(diffs.to_string(index=False, float_format='%.4g'))
    print(f'\nSaved to {out}')


if __name__ == '__main__':
    main()
