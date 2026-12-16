"""A1: numerical comparison of the hard, tanh and normalized Softplus clamps.

Run from the project root (CPU, seconds):
    python experiments/clamp_ablation/a1_clamp_analysis.py

Writes
    experiments/clamp_ablation/results/clamp_metrics.csv
    experiments/clamp_ablation/results/a1_edge_cases.csv
    experiments/clamp_ablation/results/clamp_iteration_metrics.csv
    experiments/clamp_ablation/figures/clamp_curves.png
    experiments/clamp_ablation/figures/beta_sensitivity.png
    experiments/clamp_ablation/figures/clamp_iteration.png

Metrics are measured from the functions in clamp_functions.py; nothing is
hard-coded. Exit code 1 if a required check fails (violations are still saved).
"""
import json
import math
import platform
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from clamp_functions import hard_clamp, tanh_clamp, softplus_clamp, apply_clamp  # noqa: E402

RESULTS, FIGURES = HERE / 'results', HERE / 'figures'
BANDS = [(-1.0, 1.0), (0.2, 0.7), (0.495, 0.505)]
BETAS = [1., 2., 5., 10., 20., 50.]
N_GRID = 2001
N_STEPS = 28        # hedging decisions per path on the legacy_28 grid
TOL = {torch.float64: 1e-12, torch.float32: 1e-6}   # bound-violation tolerance


def z_grid(dtype):
    return torch.linspace(-2., 2., N_GRID, dtype=torch.float64).to(dtype)


def measure(name, beta, lo, hi, dtype):
    z = z_grid(dtype)
    m, h = (lo + hi) / 2, (hi - lo) / 2
    x = m + h * z
    lo_t = torch.tensor(lo, dtype=dtype)
    hi_t = torch.tensor(hi, dtype=dtype)
    with torch.no_grad():
        f = apply_clamp(name, x, lo_t, hi_t, beta if beta is not None else 10.)
        hard = hard_clamp(x, lo_t, hi_t)
    err = (f - hard).abs()
    interior = (x > lo_t) & (x < hi_t)          # strictly inside the band
    dev = (f - x).abs()[interior]
    tol = TOL[dtype]
    return dict(
        function=name, beta=beta if beta is not None else float('nan'), lo=lo, hi=hi,
        dtype=str(dtype).replace('torch.', ''), n_points=N_GRID,
        n_interior=int(interior.sum()),
        mae_to_hard=err.mean().item(), max_err_to_hard=err.max().item(),
        mae_to_hard_over_h=err.mean().item() / h, max_err_to_hard_over_h=err.max().item() / h,
        interior_mean_abs_change=dev.mean().item(), interior_max_abs_change=dev.max().item(),
        interior_mean_abs_change_over_h=dev.mean().item() / h,
        interior_max_abs_change_over_h=dev.max().item() / h,
        **{'interior_frac_changed_gt_1e-8': (dev > 1e-8).double().mean().item()},
        **{'interior_frac_changed_gt_1e-5': (dev > 1e-5).double().mean().item()},
        bound_violations=int(((f < lo_t - tol) | (f > hi_t + tol)).sum()),
        max_bound_violation=max(0., (lo_t - f).max().item(), (f - hi_t).max().item()),
        nonfinite=int((~torch.isfinite(f)).sum()),
    )


def edge_cases():
    """Each row: case, function, dtype, passed, detail."""
    rows = []

    def add(case, fn, dtype, ok, detail=''):
        rows.append(dict(case=case, function=fn, dtype=str(dtype).replace('torch.', ''),
                         passed=bool(ok), detail=detail))

    for dtype in (torch.float64, torch.float32):
        t = lambda v: torch.tensor(v, dtype=dtype)
        # 1. Degenerate band lo == hi.
        x = t([-3., 0.4, 0.5, 7.])
        for name in ('tanh', 'softplus'):
            f = apply_clamp(name, x, t(0.5), t(0.5))
            add('lo == hi returns midpoint', name, dtype, torch.equal(f, torch.full_like(x, 0.5)), str(f.tolist()))
        f = hard_clamp(x, t(0.5), t(0.5))
        add('lo == hi returns the common bound', 'hard', dtype, torch.equal(f, torch.full_like(x, 0.5)), str(f.tolist()))
        # 2. Crossed band lo > hi -> midpoint 0.5 for (0.7, 0.3).
        for name in ('hard', 'tanh', 'softplus'):
            f = apply_clamp(name, x, t(0.7), t(0.3))
            ok = torch.allclose(f, torch.full_like(x, 0.5), atol=TOL[dtype], rtol=0)
            add('lo > hi returns midpoint', name, dtype, ok, str(f.tolist()))
        # 3. Tiny but positive half-width (<= 1e-7) -> midpoint for smooth clamps.
        for name in ('tanh', 'softplus'):
            lo, hi = t(0.5), t(0.5) + t(1e-7)
            f = apply_clamp(name, x, lo, hi)
            add('h <= 1e-7 returns midpoint', name, dtype, torch.equal(f, ((lo + hi) / 2).expand_as(x)), str(f.tolist()))
        # 4. Batched bounds and broadcasting: x (5, 1) against bands (1, 3).
        xb = torch.linspace(-1., 2., 5, dtype=dtype)[:, None]
        lo_b = t([[0.0, 0.2, -1.0]]); hi_b = t([[1.0, 0.7, 1.0]])
        for name in ('hard', 'tanh', 'softplus'):
            f = apply_clamp(name, xb, lo_b, hi_b)
            loop = torch.stack([torch.stack([apply_clamp(name, xb[i, 0], lo_b[0, j], hi_b[0, j])
                                             for j in range(3)]) for i in range(5)])
            ok = f.shape == (5, 3) and f.dtype == dtype and torch.allclose(f, loop, atol=TOL[dtype], rtol=0)
            add('broadcast (5,1) x (1,3) equals elementwise loop', name, dtype, ok, f'shape={tuple(f.shape)}')
        # 5. Extreme z, ordered band [0.2, 0.7]: finite, inside bounds, saturated.
        lo, hi = t(0.2), t(0.7)
        m, h = (lo + hi) / 2, (hi - lo) / 2
        for zv in (1e4, 1e6):
            xe = m + h * t([-zv, zv])
            for name in ('hard', 'tanh', 'softplus'):
                for beta in BETAS:
                    f = apply_clamp(name, xe, lo, hi, beta)
                    ok = bool(torch.isfinite(f).all()) and \
                        abs(f[0].item() - lo.item()) <= 10 * TOL[dtype] and abs(f[1].item() - hi.item()) <= 10 * TOL[dtype]
                    add(f'|z|={zv:g} finite and saturates to bounds', f'{name} beta={beta:g}', dtype, ok, str(f.tolist()))
                    if name == 'hard':
                        break
        # 6. Invalid beta.
        for bad in (0., -1., float('nan'), float('inf')):
            for name in ('tanh', 'softplus'):
                try:
                    apply_clamp(name, x, t(0.2), t(0.7), bad)
                    add(f'beta={bad} rejected', name, dtype, False, 'no error raised')
                except ValueError:
                    add(f'beta={bad} rejected', name, dtype, True)
        # 7. dtype preserved.
        for name in ('hard', 'tanh', 'softplus'):
            f = apply_clamp(name, x, t(0.2), t(0.7))
            add('output dtype equals input dtype', name, dtype, f.dtype == dtype, str(f.dtype))
    return pd.DataFrame(rows)


def iterate_clamp(name, z0, beta, steps=N_STEPS):
    """Apply one clamp repeatedly to a FIXED normalized band [-1, 1].

    Isolates what the clamp alone does when its output is fed back as the next
    previous position (as in pnl()). In real hedging the band moves every step,
    so this is a diagnostic of the map, not a simulation of trading.
    Returns the trajectory, shape (steps + 1, len(z0)).
    """
    lo = torch.tensor(-1., dtype=z0.dtype); hi = torch.tensor(1., dtype=z0.dtype)
    path = [z0]
    with torch.no_grad():
        for _ in range(steps):
            path.append(apply_clamp(name, path[-1], lo, hi, beta))
    return torch.stack(path)


def iteration_metrics():
    """Cumulative movement when a clamp is applied N_STEPS times to a fixed band.

    Units are band half-widths h (multiply by h for hedge units). The starting
    positions are strictly interior, so the hard clamp's correct answer is
    zero movement at every step.
    """
    z0 = torch.linspace(-0.999, 0.999, 1999, dtype=torch.float64)
    rows = []
    for name in ('hard', 'tanh', 'softplus'):
        for beta in ([None] if name == 'hard' else BETAS):
            path = iterate_clamp(name, z0, beta if beta is not None else 10.)
            steps = (path[1:] - path[:-1]).abs()
            turnover = steps.sum(0)
            rows.append(dict(
                function=name, beta=beta if beta is not None else float('nan'), steps=N_STEPS,
                n_starts=len(z0),
                mean_cum_turnover_over_h=turnover.mean().item(),
                max_cum_turnover_over_h=turnover.max().item(),
                mean_first_step_change_over_h=steps[0].mean().item(),
                mean_later_steps_change_over_h=steps[1:].mean().item(),
                mean_final_drift_over_h=(path[-1] - z0).abs().mean().item(),
                **{'frac_starts_moved_gt_1e-3h': (turnover > 1e-3).double().mean().item()},
                **{'frac_end_within_1e-3h_of_boundary': ((1 - path[-1].abs()) < 1e-3).double().mean().item()},
                nonfinite=int((~torch.isfinite(path)).sum()),
            ))
    return pd.DataFrame(rows)


def plot_iteration():
    starts = torch.tensor([-0.9, -0.5, -0.2, -0.05, 0.05, 0.2, 0.5, 0.9], dtype=torch.float64)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), sharey=True)
    for ax, name in zip(axes, ('hard', 'tanh', 'softplus')):
        path = iterate_clamp(name, starts, 10.)
        for j in range(len(starts)):
            ax.plot(range(N_STEPS + 1), path[:, j], marker='.', lw=1)
        ax.axhspan(-1, 1, color='tab:gray', alpha=.1)
        ax.set(title=f'{name}' + ('' if name == 'hard' else ' (beta=10)'),
               xlabel='application number (fixed band)', ylabel='normalized position z')
    fig.suptitle(f'Repeated application of each clamp to a fixed band [-1, 1] ({N_STEPS} steps)')
    fig.tight_layout(); fig.savefig(FIGURES / 'clamp_iteration.png', dpi=180); plt.close(fig)


def plot_curves():
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    for ax, (lo, hi) in zip(axes, BANDS):
        m, h = (lo + hi) / 2, (hi - lo) / 2
        x = m + h * z_grid(torch.float64)
        ax.axvspan(lo, hi, color='tab:gray', alpha=.15, label='band [l, u]')
        ax.plot(x, x, ':', color='black', lw=1, label='identity')
        for name, style in (('hard', '-'), ('tanh', '--'), ('softplus', '-.')):
            f = apply_clamp(name, x, torch.tensor(lo, dtype=torch.float64), torch.tensor(hi, dtype=torch.float64), 10.)
            ax.plot(x, f, style, lw=1.8, label=name if name == 'hard' else f'{name} (beta=10)')
        ax.set(title=f'band [{lo:g}, {hi:g}]', xlabel='previous hedge x', ylabel='new hedge f(x)')
    axes[0].legend(fontsize=8)
    fig.suptitle('Clamp functions at beta = 10 (absolute hedge units)')
    fig.tight_layout(); fig.savefig(FIGURES / 'clamp_curves.png', dpi=180); plt.close(fig)


def plot_beta(metrics):
    z = z_grid(torch.float64)
    lo, hi = torch.tensor(-1., dtype=torch.float64), torch.tensor(1., dtype=torch.float64)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    for ax, name in zip(axes[:2], ('tanh', 'softplus')):
        ax.axvspan(-1, 1, color='tab:gray', alpha=.15)
        ax.plot(z, hard_clamp(z, lo, hi), color='black', lw=2.2, label='hard')
        for beta in BETAS:
            ax.plot(z, apply_clamp(name, z, lo, hi, beta), lw=1.2, label=f'beta={beta:g}')
        ax.set(title=f'{name} clamp, normalized band [-1, 1]', xlabel='normalized position z', ylabel='f / h')
        ax.legend(fontsize=7)
    ax = axes[2]
    # In units of h the three bands give identical curves (the clamps are
    # scale-invariant), so one band is plotted; all bands are in clamp_metrics.csv.
    d = metrics[(metrics.dtype == 'float64') & (metrics.function != 'hard') & (metrics.lo == -1.0)]
    for name, g in d.groupby('function'):
        ax.plot(g.beta, g.mae_to_hard_over_h, marker='o', ls='-' if name == 'softplus' else '--',
                label=f'{name}: full grid z in [-2, 2]')
        ax.plot(g.beta, g.interior_mean_abs_change_over_h, marker='s', ls=':',
                label=f'{name}: interior |f(x) - x|')
    ax.set(xscale='log', yscale='log', xlabel='beta', ylabel='mean error / h',
           title='Distance to hard clamp vs beta (units of h; same for all bands)')
    ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(FIGURES / 'beta_sensitivity.png', dpi=180); plt.close(fig)


def main():
    RESULTS.mkdir(parents=True, exist_ok=True); FIGURES.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    rows = []
    for dtype in (torch.float64, torch.float32):
        for lo, hi in BANDS:
            rows.append(measure('hard', None, lo, hi, dtype))
            for name in ('tanh', 'softplus'):
                for beta in BETAS:
                    rows.append(measure(name, beta, lo, hi, dtype))
    metrics = pd.DataFrame(rows)
    metrics.to_csv(RESULTS / 'clamp_metrics.csv', index=False)
    edges = edge_cases()
    edges.to_csv(RESULTS / 'a1_edge_cases.csv', index=False)
    iters = iteration_metrics()
    iters.to_csv(RESULTS / 'clamp_iteration_metrics.csv', index=False)
    plot_curves(); plot_beta(metrics); plot_iteration()

    # Required checks (handoff section 05).
    checks = []
    hard = metrics[metrics.function == 'hard']
    checks.append(('hard clamp preserves every interior point exactly',
                   bool((hard.interior_max_abs_change == 0).all())))
    checks.append(('hard clamp equals itself on the full grid (MAE 0)', bool((hard.mae_to_hard == 0).all())))
    checks.append(('no bound violations for ordered bands (all functions, dtypes)',
                   bool((metrics.bound_violations == 0).all())))
    checks.append(('all outputs finite', bool((metrics.nonfinite == 0).all())))
    sp = metrics[(metrics.function == 'softplus') & (metrics.dtype == 'float64')]
    mono = all(g.sort_values('beta').mae_to_hard.is_monotonic_decreasing for _, g in sp.groupby(['lo', 'hi']))
    checks.append(('softplus MAE to hard decreases with beta (float64, every band)', mono))
    checks.append(('all edge cases passed', bool(edges.passed.all())))
    checks.append(('hard clamp never moves an interior position under repetition',
                   bool((iters[iters.function == 'hard'].max_cum_turnover_over_h == 0).all())))
    checks.append(('repeated application stays finite', bool((iters.nonfinite == 0).all())))

    pd.set_option('display.width', 200); pd.set_option('display.max_columns', 20)
    print('Environment:', json.dumps(dict(python=platform.python_version(), torch=torch.__version__)))
    view = metrics[(metrics.dtype == 'float64') & (metrics.lo == 0.2)]
    print('\nBand [0.2, 0.7], float64 (absolute hedge units):')
    print(view[['function', 'beta', 'mae_to_hard', 'max_err_to_hard', 'interior_mean_abs_change',
                'interior_max_abs_change', 'interior_frac_changed_gt_1e-5']].to_string(index=False, float_format='%.3e'))
    print(f'\nRepeated application to a fixed band [-1, 1], {N_STEPS} steps (units of h):')
    print(iters[['function', 'beta', 'mean_cum_turnover_over_h', 'mean_first_step_change_over_h',
                 'mean_later_steps_change_over_h', 'frac_end_within_1e-3h_of_boundary']]
          .to_string(index=False, float_format='%.3e'))
    failed_edges = edges[~edges.passed]
    print(f'\nEdge cases: {int(edges.passed.sum())}/{len(edges)} passed')
    if len(failed_edges):
        print(failed_edges.to_string(index=False))
    print('\nRequired checks:')
    for text, ok in checks:
        print(f'  [{"PASS" if ok else "FAIL"}] {text}')
    print('\nSaved:', *(str(p.relative_to(HERE.parent.parent)) for p in
                        [RESULTS / 'clamp_metrics.csv', RESULTS / 'a1_edge_cases.csv',
                         RESULTS / 'clamp_iteration_metrics.csv', FIGURES / 'clamp_curves.png',
                         FIGURES / 'beta_sensitivity.png', FIGURES / 'clamp_iteration.png']), sep='\n  ')
    if not all(ok for _, ok in checks):
        sys.exit(1)


if __name__ == '__main__':
    main()
