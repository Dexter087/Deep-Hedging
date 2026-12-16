"""A1/A2 unit tests (plain unittest, no extra framework).

Run from the project root:
    python -m unittest discover -s experiments/clamp_ablation -p "test_*.py" -v

Includes equivalence tests against the ORIGINAL implementations:
  * hard_clamp == paper_reproduction_v2.clamp_band
  * tanh_clamp == modern_comparison.Band.forward (WW_NTBN soft branch)
Neither original file is modified; they are only imported.
"""
import math
import sys
import unittest
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / 'reproduction'))
sys.path.insert(0, str(ROOT / 'modern'))

from clamp_functions import hard_clamp, tanh_clamp, softplus_clamp, apply_clamp  # noqa: E402
from gradient_analysis import analytic_dfdx  # noqa: E402

BETAS = [1., 2., 5., 10., 20., 50.]
SMOOTH = ('tanh', 'softplus')
ALL = ('hard', 'tanh', 'softplus')


def random_bands(n, dtype, seed=0, crossed_fraction=0.2):
    g = torch.Generator().manual_seed(seed)
    a = torch.rand(n, generator=g, dtype=torch.float64) * 1.5 - 0.25
    b = torch.rand(n, generator=g, dtype=torch.float64) * 1.5 - 0.25
    lo, hi = torch.minimum(a, b), torch.maximum(a, b)
    k = int(n * crossed_fraction)
    lo[:k], hi[:k] = hi[:k].clone(), lo[:k].clone()          # crossed bands
    x = torch.randn(n, generator=g, dtype=torch.float64)
    return x.to(dtype), lo.to(dtype), hi.to(dtype)


class TestAgainstOriginalCode(unittest.TestCase):
    def test_hard_equals_base_clamp_band(self):
        import paper_reproduction_v2 as base
        for dtype in (torch.float64, torch.float32):
            x, lo, hi = random_bands(5000, dtype)
            self.assertTrue(torch.equal(hard_clamp(x, lo, hi), base.clamp_band(x, lo, hi)))

    def test_tanh_equals_modern_band_forward(self):
        import modern_comparison as modern
        import paper_reproduction_v2 as base
        torch.manual_seed(0)
        band = modern.Band('european', 'WW_NTBN', beta=10.).double()
        torch.nn.init.normal_(band.net[-1].weight, std=0.5)   # non-zero residuals -> includes crossed bands
        torch.nn.init.normal_(band.net[-1].bias, std=0.5)
        g = torch.Generator().manual_seed(1)
        data = base.market('european', 512, torch.device('cpu'), g, 'legacy_28')
        prices, x, delta, gamma, _ = (t.double() for t in data)
        prev = torch.rand(512, generator=g, dtype=torch.float64)
        for i in (0, 10, 27):
            for cost in (0., math.exp(-7.5), math.exp(-5)):
                with torch.no_grad():
                    expected = band(x[i], prev, delta[i], gamma[i], prices[i], cost)
                    lo, hi = band.bounds(x[i], delta[i], gamma[i], prices[i], cost)
                    got = tanh_clamp(prev, lo, hi, 10.)
                self.assertTrue(torch.equal(got, expected), f'step {i}, cost {cost}')


class TestValues(unittest.TestCase):
    def test_hard_identity_inside_and_saturation_outside(self):
        lo, hi = torch.tensor(0.2, dtype=torch.float64), torch.tensor(0.7, dtype=torch.float64)
        x = torch.linspace(0.2, 0.7, 1001, dtype=torch.float64)[1:-1]
        self.assertTrue(torch.equal(hard_clamp(x, lo, hi), x))
        self.assertTrue(torch.equal(hard_clamp(torch.tensor([-5., 5.], dtype=torch.float64), lo, hi),
                                    torch.stack([lo, hi])))

    def test_smooth_outputs_inside_ordered_bounds(self):
        for dtype, tol in ((torch.float64, 1e-12), (torch.float32, 1e-6)):
            x, lo, hi = random_bands(5000, dtype, crossed_fraction=0.)
            x = x * 100                                      # includes far-outside positions
            for name in SMOOTH:
                for beta in BETAS:
                    f = apply_clamp(name, x, lo, hi, beta)
                    self.assertTrue(bool(torch.isfinite(f).all()))
                    self.assertTrue(bool(((f >= lo - tol) & (f <= hi + tol)).all()), f'{name} {beta} {dtype}')

    def test_midpoint_fallbacks(self):
        x = torch.tensor([-2., 0.4, 3.], dtype=torch.float64)
        for name in ALL:
            f = apply_clamp(name, x, torch.tensor(0.7, dtype=torch.float64), torch.tensor(0.3, dtype=torch.float64))
            self.assertTrue(torch.allclose(f, torch.full_like(x, 0.5), atol=1e-15, rtol=0), name)
        for name in SMOOTH:
            for width in (0., 1e-8, 1.5e-7):                 # h = width / 2 < 1e-7
                lo = torch.tensor(0.5, dtype=torch.float64); hi = lo + width
                self.assertTrue(torch.equal(apply_clamp(name, x, lo, hi), ((lo + hi) / 2).expand(3)))

    def test_midpoint_is_fixed_point(self):
        for name in ALL:
            for beta in BETAS:
                f = apply_clamp(name, torch.tensor(0.45, dtype=torch.float64), 0.2, 0.7, beta)
                self.assertAlmostEqual(f.item(), 0.45, places=14)

    def test_softplus_converges_to_hard(self):
        lo, hi = torch.tensor(0.2, dtype=torch.float64), torch.tensor(0.7, dtype=torch.float64)
        x = 0.45 + 0.25 * torch.linspace(-2, 2, 2001, dtype=torch.float64)
        errs = [(softplus_clamp(x, lo, hi, b) - hard_clamp(x, lo, hi)).abs().mean().item() for b in BETAS]
        self.assertEqual(errs, sorted(errs, reverse=True))
        self.assertLess(errs[-1], 1e-4)

    def test_broadcasting_and_dtype(self):
        for dtype in (torch.float64, torch.float32):
            x = torch.linspace(-1, 2, 7, dtype=dtype)[:, None]
            lo = torch.tensor([[0., 0.2, 0.6]], dtype=dtype); hi = torch.tensor([[1., 0.7, 0.4]], dtype=dtype)
            for name in ALL:
                f = apply_clamp(name, x, lo, hi)
                self.assertEqual(tuple(f.shape), (7, 3)); self.assertEqual(f.dtype, dtype)
                for i in range(7):
                    for j in range(3):
                        self.assertAlmostEqual(f[i, j].item(), apply_clamp(name, x[i, 0], lo[0, j], hi[0, j]).item(), places=6)

    def test_invalid_beta(self):
        x = torch.zeros(3)
        for name in SMOOTH:
            for bad in (0., -1., float('nan'), float('inf')):
                with self.assertRaises(ValueError):
                    apply_clamp(name, x, 0., 1., bad)
            with self.assertRaises(TypeError):
                apply_clamp(name, x, 0., 1., True)


class TestGradients(unittest.TestCase):
    def test_autograd_matches_analytic_dfdx(self):
        for lo0, hi0 in ((-1., 1.), (0.2, 0.7), (0.495, 0.505)):
            lo, hi = torch.tensor(lo0, dtype=torch.float64), torch.tensor(hi0, dtype=torch.float64)
            m, h = (lo + hi) / 2, (hi - lo) / 2
            x = (m + h * torch.linspace(-2, 2, 2001, dtype=torch.float64)).requires_grad_(True)
            z = ((x - m) / h).detach()
            for name in ALL:
                for beta in BETAS:
                    (g,) = torch.autograd.grad(apply_clamp(name, x, lo, hi, beta).sum(), x)
                    keep = (z.abs() - 1).abs() > 1e-9 if name == 'hard' else torch.ones_like(z, dtype=torch.bool)
                    err = (g - analytic_dfdx(name, z, beta)).abs()[keep].max().item()
                    self.assertLessEqual(err, 1e-8, f'{name} beta={beta} band=({lo0},{hi0})')

    def test_softplus_derivative_in_unit_interval(self):
        z = torch.linspace(-5, 5, 4001, dtype=torch.float64, requires_grad=True)
        for beta in BETAS:
            (g,) = torch.autograd.grad(softplus_clamp(z, -1., 1., beta).sum(), z)
            self.assertTrue(bool(((g >= 0) & (g <= 1 + 1e-12)).all()), beta)

    def test_tanh_derivative_at_centre_equals_beta(self):
        for beta in BETAS:
            z = torch.zeros(1, dtype=torch.float64, requires_grad=True)
            (g,) = torch.autograd.grad(tanh_clamp(z, -1., 1., beta).sum(), z)
            self.assertAlmostEqual(g.item(), beta, places=10)

    def test_bound_gradients_match_finite_differences(self):
        eps = 1e-6
        for name in ALL:
            for beta in BETAS:
                for zv in (-1.5, -1.05, -0.95, -0.5, 0., 0.3, 0.95, 1.05, 1.5):
                    x = torch.tensor(0.45 + 0.25 * zv, dtype=torch.float64)
                    lo = torch.tensor(0.2, dtype=torch.float64, requires_grad=True)
                    hi = torch.tensor(0.7, dtype=torch.float64, requires_grad=True)
                    g_lo, g_hi = torch.autograd.grad(apply_clamp(name, x, lo, hi, beta), (lo, hi))
                    f = lambda a, b: apply_clamp(name, x, torch.tensor(a, dtype=torch.float64),
                                                 torch.tensor(b, dtype=torch.float64), beta).item()
                    self.assertAlmostEqual(g_lo.item(), (f(0.2 + eps, 0.7) - f(0.2 - eps, 0.7)) / (2 * eps), delta=1e-6)
                    self.assertAlmostEqual(g_hi.item(), (f(0.2, 0.7 + eps) - f(0.2, 0.7 - eps)) / (2 * eps), delta=1e-6)

    def test_float32_batched_gradients_finite(self):
        x, lo, hi = random_bands(8192, torch.float32)
        x = torch.cat([x, torch.tensor([1e4, -1e4, 1e6, -1e6])])
        lo = torch.cat([lo, torch.tensor([0.2, 0.2, 0.2, 0.2])]); hi = torch.cat([hi, torch.tensor([0.7, 0.7, 0.7, 0.7])])
        for name in ALL:
            for beta in BETAS:
                xs, ls, hs = (t.clone().requires_grad_(True) for t in (x, lo, hi))
                grads = torch.autograd.grad(apply_clamp(name, xs, ls, hs, beta).sum(), (xs, ls, hs))
                for g in grads:
                    self.assertIsNotNone(g)
                    self.assertTrue(bool(torch.isfinite(g).all()), f'{name} beta={beta}')

    def test_gradients_flow_to_all_inputs(self):
        """Nothing is detached: an ordered interior point gives gradients to x, lo and hi."""
        for name in SMOOTH:
            x = torch.tensor(0.6, dtype=torch.float64, requires_grad=True)
            lo = torch.tensor(0.2, dtype=torch.float64, requires_grad=True)
            hi = torch.tensor(0.7, dtype=torch.float64, requires_grad=True)
            gx, gl, gh = torch.autograd.grad(apply_clamp(name, x, lo, hi, 10.), (x, lo, hi))
            self.assertTrue(all(abs(g.item()) > 0 for g in (gx, gl, gh)), name)


if __name__ == '__main__':
    unittest.main()
