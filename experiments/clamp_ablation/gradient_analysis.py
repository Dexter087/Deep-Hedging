"""A2: derivatives of the hard, tanh and normalized Softplus clamps.

Run from the project root (CPU, under a minute):
    python experiments/clamp_ablation/gradient_analysis.py

Writes
    experiments/clamp_ablation/results/gradient_metrics.csv
    experiments/clamp_ablation/results/boundary_gradient_checks.csv
    experiments/clamp_ablation/results/repeated_jacobian_metrics.csv
    experiments/clamp_ablation/figures/derivative_beta10.png
    experiments/clamp_ablation/figures/derivative_beta_sweep.png
    experiments/clamp_ablation/figures/repeated_jacobian.png

Analytical derivatives with respect to the previous hedge x (l, u fixed, h > 0):
    Hard:      df/dx = 1 if l < x < u, else 0          (undefined at x = l, u)
    Tanh:      df/dx = beta * (1 - tanh(beta*z)**2)
    Softplus:  df/dx = sigmoid(beta*(z+1)) - sigmoid(beta*(z-1))

All autograd values come from the A1 functions in clamp_functions.py; the
analytical formulas are used only as an independent check.

The |df/dx| < 1e-3 "saturation" fraction is a diagnostic of the local map. It is
not a universal vanishing-gradient criterion: training gradients also flow
through the band bounds (l, u), the P&L terms and 28 sequential steps.
Exit code 1 if a required check fails.
"""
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
from clamp_functions import apply_clamp  # noqa: E402

RESULTS, FIGURES = HERE / 'results', HERE / 'figures'
BANDS = [(-1.0, 1.0), (0.2, 0.7), (0.495, 0.505)]
BETAS = [1., 2., 5., 10., 20., 50.]
N_GRID = 2001
N_STEPS = 28
SAT = 1e-3            # |df/dx| below this counts as saturated (diagnostic only)
KINK_GAP = 1e-9       # hard clamp: skip points this close (in z) to l or u
AUTOGRAD_TOL = {torch.float64: 1e-8, torch.float32: 1e-4}
FD_EPS = 1e-6
FD_TOL = 1e-6


def analytic_dfdx(name, z, beta):
    """Analytical df/dx as a function of the normalized position z."""
    if name == 'hard':
        return ((z > -1) & (z < 1)).to(z.dtype)
    if name == 'tanh':
        return beta * (1 - torch.tanh(beta * z).square())
    if name == 'softplus':
        return torch.sigmoid(beta * (z + 1)) - torch.sigmoid(beta * (z - 1))
    raise ValueError(name)


def autograd_dfdx(name, x, lo, hi, beta):
    x = x.clone().detach().requires_grad_(True)
    y = apply_clamp(name, x, lo, hi, beta)
    (g,) = torch.autograd.grad(y.sum(), x)
    return y.detach(), g


def grid(lo, hi, dtype):
    z = torch.linspace(-2., 2., N_GRID, dtype=torch.float64).to(dtype)
    m, h = (lo + hi) / 2, (hi - lo) / 2
    return z, m + h * z


def gradient_metrics():
    rows = []
    for dtype in (torch.float64, torch.float32):
        for lo, hi in BANDS:
            lo_t, hi_t = torch.tensor(lo, dtype=dtype), torch.tensor(hi, dtype=dtype)
            z, x = grid(lo, hi, dtype)
            # Recompute z from x exactly as the clamp does, so both use the same point.
            z = (x - (lo_t + hi_t) / 2) / ((hi_t - lo_t) / 2)
            for name in ('hard', 'tanh', 'softplus'):
                for beta in ([None] if name == 'hard' else BETAS):
                    b = 10. if beta is None else beta
                    _, g = autograd_dfdx(name, x, lo_t, hi_t, b)
                    a = analytic_dfdx(name, z, b)
                    valid = torch.ones_like(z, dtype=torch.bool)
                    if name == 'hard':
                        valid = (z.abs() - 1).abs() > KINK_GAP
                    inside = (z > -1) & (z < 1) & valid
                    outside = ~((z >= -1) & (z <= 1)) & valid
                    err = (g - a).abs()[valid]
                    gi, go = g[inside].abs(), g[outside].abs()
                    rows.append({
                        'function': name, 'beta': float('nan') if beta is None else beta,
                        'lo': lo, 'hi': hi, 'dtype': str(dtype).replace('torch.', ''),
                        'n_points_compared': int(valid.sum()),
                        'max_abs_autograd_error': err.max().item(),
                        'median_interior_abs_dfdx': gi.median().item(),
                        'min_interior_abs_dfdx': gi.min().item(),
                        'max_interior_abs_dfdx': gi.max().item(),
                        'frac_interior_abs_dfdx_lt_1e-3': (gi < SAT).double().mean().item(),
                        'frac_interior_abs_dfdx_gt_1': (gi > 1 + (1e-12 if dtype == torch.float64 else 1e-6)).double().mean().item(),
                        'frac_outside_abs_dfdx_lt_1e-3': (go < SAT).double().mean().item(),
                        'nonfinite': int((~torch.isfinite(g)).sum()),
                    })
    return pd.DataFrame(rows)


def boundary_checks():
    """d f / d lo and d f / d hi: autograd vs central finite differences (float64).

    Points are chosen away from the hard clamp's kinks and away from the
    degenerate/crossed fallback, where finite differences are not meaningful.
    """
    lo0, hi0 = 0.2, 0.7
    m, h = (lo0 + hi0) / 2, (hi0 - lo0) / 2
    zs = [-1.5, -1.05, -0.95, -0.5, 0.0, 0.3, 0.95, 1.05, 1.5]
    rows = []
    for name in ('hard', 'tanh', 'softplus'):
        for beta in ([10.] if name == 'hard' else BETAS):
            for zv in zs:
                x = torch.tensor(m + h * zv, dtype=torch.float64)
                lo = torch.tensor(lo0, dtype=torch.float64, requires_grad=True)
                hi = torch.tensor(hi0, dtype=torch.float64, requires_grad=True)
                y = apply_clamp(name, x, lo, hi, beta)
                g_lo, g_hi = torch.autograd.grad(y, (lo, hi))
                with torch.no_grad():
                    f = lambda a, b: apply_clamp(name, x, torch.tensor(a, dtype=torch.float64),
                                                 torch.tensor(b, dtype=torch.float64), beta).item()
                    fd_lo = (f(lo0 + FD_EPS, hi0) - f(lo0 - FD_EPS, hi0)) / (2 * FD_EPS)
                    fd_hi = (f(lo0, hi0 + FD_EPS) - f(lo0, hi0 - FD_EPS)) / (2 * FD_EPS)
                rows.append({'function': name, 'beta': float('nan') if name == 'hard' else beta,
                             'z': zv, 'lo': lo0, 'hi': hi0,
                             'autograd_dlo': g_lo.item(), 'fd_dlo': fd_lo,
                             'autograd_dhi': g_hi.item(), 'fd_dhi': fd_hi,
                             'abs_err_dlo': abs(g_lo.item() - fd_lo), 'abs_err_dhi': abs(g_hi.item() - fd_hi)})
    return pd.DataFrame(rows)


def repeated_jacobian(name, z0, beta, steps=N_STEPS):
    """d z_steps / d z_0 when the clamp is applied `steps` times to a fixed band [-1, 1].

    Equals the product of the local derivatives along the trajectory (chain rule).
    A diagnostic of how the previous-position path carries gradient through the
    hedging sequence; the real band moves each step and has its own gradient path.
    """
    lo = torch.tensor(-1., dtype=z0.dtype); hi = torch.tensor(1., dtype=z0.dtype)
    z = z0.clone().detach().requires_grad_(True)
    out = z
    for _ in range(steps):
        out = apply_clamp(name, out, lo, hi, beta)
    (g,) = torch.autograd.grad(out.sum(), z)
    return out.detach(), g


def repeated_metrics():
    z0 = torch.linspace(-0.999, 0.999, 1999, dtype=torch.float64)
    rows = []
    for name in ('hard', 'tanh', 'softplus'):
        for beta in ([None] if name == 'hard' else BETAS):
            _, g = repeated_jacobian(name, z0, 10. if beta is None else beta)
            a = g.abs()
            rows.append({'function': name, 'beta': float('nan') if beta is None else beta,
                         'steps': N_STEPS, 'n_starts': len(z0),
                         'median_abs_dzT_dz0': a.median().item(), 'min_abs_dzT_dz0': a.min().item(),
                         'max_abs_dzT_dz0': a.max().item(),
                         'frac_lt_1e-3': (a < 1e-3).double().mean().item(),
                         'frac_gt_10': (a > 10).double().mean().item(),
                         'nonfinite': int((~torch.isfinite(g)).sum())})
    return pd.DataFrame(rows)


def plots():
    lo, hi = torch.tensor(-1., dtype=torch.float64), torch.tensor(1., dtype=torch.float64)
    z = torch.linspace(-2., 2., N_GRID, dtype=torch.float64)
    # Figure 1: three derivatives at beta = 10.
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
    for ax, yscale in zip(axes, ('linear', 'log')):
        ax.axvspan(-1, 1, color='tab:gray', alpha=.15, label='band')
        for name, style in (('hard', '-'), ('tanh', '--'), ('softplus', '-.')):
            _, g = autograd_dfdx(name, z, lo, hi, 10.)
            yv = g.abs().clamp_min(1e-16) if yscale == 'log' else g
            ax.plot(z, yv, style, lw=1.8, label=name if name == 'hard' else f'{name} (beta=10)')
        ax.axhline(1, color='black', lw=.6, ls=':')
        if yscale == 'log':
            ax.axhline(SAT, color='tab:red', lw=.8, ls=':', label='1e-3 saturation diagnostic')
        ax.set(yscale=yscale, xlabel='normalized previous position z', ylabel='df/dx',
               title=f'Derivative w.r.t. previous hedge ({yscale} scale)')
        ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(FIGURES / 'derivative_beta10.png', dpi=180); plt.close(fig)
    # Figure 2: beta sweep; tanh on log scale (peaks of size beta), Softplus linear.
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
    for ax, name in zip(axes, ('tanh', 'softplus')):
        ax.axvspan(-1, 1, color='tab:gray', alpha=.15)
        for beta in BETAS:
            _, g = autograd_dfdx(name, z, lo, hi, beta)
            ax.plot(z, g.abs().clamp_min(1e-16) if name == 'tanh' else g, lw=1.2, label=f'beta={beta:g}')
        _, gh = autograd_dfdx('hard', z, lo, hi, 10.)
        ax.plot(z, gh.clamp_min(1e-16) if name == 'tanh' else gh, color='black', lw=2, label='hard')
        if name == 'tanh':
            ax.set(yscale='log', ylim=(1e-12, 100))
        ax.set(xlabel='normalized previous position z', ylabel='df/dx', title=f'{name}: df/dx for each beta')
        ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(FIGURES / 'derivative_beta_sweep.png', dpi=180); plt.close(fig)
    # Figure 3: gradient through 28 repeated applications.
    z0 = torch.linspace(-0.999, 0.999, 1999, dtype=torch.float64)
    fig, ax = plt.subplots(figsize=(8, 4.6))
    for name, style in (('hard', '-'), ('tanh', '--'), ('softplus', '-.')):
        _, g = repeated_jacobian(name, z0, 10.)
        ax.plot(z0, g.abs().clamp_min(1e-300), style, lw=1.6, label=name if name == 'hard' else f'{name} (beta=10)')
    ax.set(yscale='log', xlabel='starting position z0 (inside band)', ylabel='|d z_28 / d z_0|',
           title=f'Gradient through {N_STEPS} repeated clamps (fixed band)')
    ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(FIGURES / 'repeated_jacobian.png', dpi=180); plt.close(fig)


def main():
    RESULTS.mkdir(parents=True, exist_ok=True); FIGURES.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    gm, bc, rj = gradient_metrics(), boundary_checks(), repeated_metrics()
    gm.to_csv(RESULTS / 'gradient_metrics.csv', index=False)
    bc.to_csv(RESULTS / 'boundary_gradient_checks.csv', index=False)
    rj.to_csv(RESULTS / 'repeated_jacobian_metrics.csv', index=False)
    plots()

    f64 = gm[gm.dtype == 'float64']
    f32 = gm[gm.dtype == 'float32']
    checks = [
        ('autograd df/dx equals analytical formula (float64, max error <= 1e-8)',
         bool((f64.max_abs_autograd_error <= AUTOGRAD_TOL[torch.float64]).all())),
        ('autograd df/dx close to analytical formula (float32, max error <= 1e-4)',
         bool((f32.max_abs_autograd_error <= AUTOGRAD_TOL[torch.float32]).all())),
        ('all gradients finite (float64 and float32)', bool((gm.nonfinite == 0).all())),
        ('hard clamp: df/dx = 1 inside and 0 outside (away from kinks)',
         bool(((gm[gm.function == 'hard'].min_interior_abs_dfdx == 1) &
               (gm[gm.function == 'hard']['frac_outside_abs_dfdx_lt_1e-3'] == 1)).all())),
        ('softplus: 0 <= df/dx <= 1 everywhere (rounding tolerance 1e-12 float64, 1e-6 float32)',
         bool((gm[gm.function == 'softplus'].frac_interior_abs_dfdx_gt_1 == 0).all())),
        ('d/dlo and d/dhi: autograd equals central finite differences (<= 1e-6)',
         bool(((bc.abs_err_dlo <= FD_TOL) & (bc.abs_err_dhi <= FD_TOL)).all())),
        ('repeated-application gradients finite', bool((rj.nonfinite == 0).all())),
    ]

    pd.set_option('display.width', 220); pd.set_option('display.max_columns', 20)
    print('Environment:', {'python': platform.python_version(), 'torch': torch.__version__})
    print('\ndf/dx w.r.t. previous hedge, band [0.2, 0.7], float64:')
    print(f64[f64.lo == 0.2][['function', 'beta', 'max_abs_autograd_error', 'median_interior_abs_dfdx',
                               'max_interior_abs_dfdx', 'frac_interior_abs_dfdx_lt_1e-3',
                               'frac_interior_abs_dfdx_gt_1', 'frac_outside_abs_dfdx_lt_1e-3']]
          .to_string(index=False, float_format='%.3e'))
    print(f'\nGradient through {N_STEPS} repeated clamps, fixed band [-1, 1]:')
    print(rj[['function', 'beta', 'median_abs_dzT_dz0', 'min_abs_dzT_dz0', 'max_abs_dzT_dz0',
              'frac_lt_1e-3', 'frac_gt_10']].to_string(index=False, float_format='%.3e'))
    print(f'\nBoundary derivatives (d/dlo, d/dhi) vs finite differences: {len(bc)} cases, '
          f'max error {max(bc.abs_err_dlo.max(), bc.abs_err_dhi.max()):.2e}')
    print('\nRequired checks:')
    for text, ok in checks:
        print(f'  [{"PASS" if ok else "FAIL"}] {text}')
    print('\nSaved results/gradient_metrics.csv, boundary_gradient_checks.csv, repeated_jacobian_metrics.csv')
    print('Saved figures/derivative_beta10.png, derivative_beta_sweep.png, repeated_jacobian.png')
    if not all(ok for _, ok in checks):
        sys.exit(1)


if __name__ == '__main__':
    main()
