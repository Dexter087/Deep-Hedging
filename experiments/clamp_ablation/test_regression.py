"""A3 regression tests: modern_clamp_ablation.py vs the original modern_comparison.py.

Run from the project root (picked up by the same discover command as test_clamps.py):
    python -m unittest discover -s experiments/clamp_ablation -p "test_*.py" -v

All market data comes from the real base.market() (legacy_28 grid), never made-up arrays.
"""
import math
import sys
import types
import unittest
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
for p in (HERE, ROOT / 'reproduction', ROOT / 'modern'):
    sys.path.insert(0, str(p))

import paper_reproduction_v2 as base          # noqa: E402
import modern_comparison as old               # noqa: E402
import modern_clamp_ablation as new           # noqa: E402
from clamp_functions import softplus_clamp    # noqa: E402

CPU = torch.device('cpu')
COSTS = (0., base.LOW, base.HIGH)
OLD_BAND_METHODS = ('WW_HARD', 'WW_NTBN', 'ZERO_HARD', 'ZERO_SOFT')
WW_METHODS = ('WW_HARD', 'WW_NTBN', 'WW_SOFTPLUS')


def market(option, paths=256, seed=7):
    return base.market(option, paths, CPU, base.make_generator(CPU, seed), 'legacy_28')


def randomise_last_layer(model, seed=3, std=0.5, shift=0.):
    """Non-zero residuals so bands are asymmetric; a negative shift makes many bands crossed (lo > hi)."""
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        model.net[-1].weight.copy_(torch.randn(model.net[-1].weight.shape, generator=g) * std)
        model.net[-1].bias.copy_(torch.randn(model.net[-1].bias.shape, generator=g) * std + shift)


def loss_and_grads(module, model, data, cost, method):
    model.zero_grad(set_to_none=True)
    loss = (-module.pnl(data, cost, model, method)).exp().mean()
    loss.backward()
    return loss.detach(), [p.grad.detach().clone() for p in model.parameters()]


class TestUnchangedModelsMatchOriginal(unittest.TestCase):
    def test_band_outputs_loss_and_gradients_identical(self):
        crossed_seen = False
        for option in ('european', 'lookback'):
            data = market(option)
            prices, x, delta, gamma, _ = data
            for method in OLD_BAND_METHODS:
                for cost, shift in ((c, s) for c in COSTS for s in (0., -1.)):
                    torch.manual_seed(42)
                    m_old = old.Band(option, method, 10.)
                    randomise_last_layer(m_old, shift=shift)
                    m_new = new.Band(option, method, 10.)
                    m_new.load_state_dict(m_old.state_dict())
                    prev = torch.rand(x.shape[1], generator=torch.Generator().manual_seed(1))
                    with torch.no_grad():
                        for i in (0, 13, x.shape[0] - 1):
                            a = m_old(x[i], prev, delta[i], gamma[i], prices[i], cost)
                            b = m_new(x[i], prev, delta[i], gamma[i], prices[i], cost)
                            self.assertEqual(a.shape, b.shape)
                            self.assertTrue(torch.equal(a, b), f'{option} {method} {cost} step {i}')
                            lo, hi = m_old.bounds(x[i], delta[i], gamma[i], prices[i], cost)
                            crossed_seen |= bool((lo > hi).any())
                    l_old, g_old = loss_and_grads(old, m_old, data, cost, method)
                    l_new, g_new = loss_and_grads(new, m_new, data, cost, method)  # shift=-1 includes crossed bands
                    self.assertTrue(torch.isfinite(l_new))
                    self.assertTrue(torch.equal(l_old, l_new), f'loss {option} {method} {cost}')
                    for go, gn in zip(g_old, g_new):
                        self.assertTrue(torch.isfinite(gn).all())
                        self.assertTrue(torch.allclose(go, gn, rtol=1e-6, atol=1e-9), f'grad {option} {method} {cost}')
        self.assertTrue(crossed_seen, 'test inputs should include crossed bands')

    def test_ffn_and_ntbn_dispatch_unchanged(self):
        for option in ('european', 'lookback'):
            data = market(option)
            for method in ('FFN', 'NTBN'):
                torch.manual_seed(42); m_old = old.make_model(option, method, 10.)
                torch.manual_seed(42); m_new = new.make_model(option, method, 10.)
                self.assertIsInstance(m_new, base.Hedge)
                for (ka, va), (kb, vb) in zip(m_old.state_dict().items(), m_new.state_dict().items()):
                    self.assertEqual(ka, kb); self.assertTrue(torch.equal(va, vb))
                with torch.no_grad():
                    self.assertTrue(torch.equal(old.pnl(data, base.LOW, m_old, method),
                                                new.pnl(data, base.LOW, m_new, method)))

    def test_pnl_stats_original_outputs_identical(self):
        data = market('european')
        torch.manual_seed(42)
        m = old.Band('european', 'WW_NTBN', 10.); randomise_last_layer(m)
        with torch.no_grad():
            a = old.pnl(data, base.LOW, m, 'WW_NTBN', stats=True)
            b = new.pnl(data, base.LOW, m, 'WW_NTBN', stats=True)
        self.assertEqual(len(a), 4); self.assertEqual(len(b), 5)
        for u, v in zip(a, b[:4]):
            self.assertTrue(torch.equal(u, v))

    def test_evaluate_original_keys_identical_values(self):
        args = types.SimpleNamespace(eval_reps=2, paths=256, grid='legacy_28')
        for method in ('WW_HARD', 'WW_NTBN', 'NTBN'):
            torch.manual_seed(42)
            m = old.make_model('european', method, 10.)
            if method != 'NTBN':
                randomise_last_layer(m)
            r_old = old.evaluate('european', base.LOW, m, method, args, CPU, 2000042)
            r_new = new.evaluate('european', base.LOW, m, method, args, CPU, 2000042)
            for k, v in r_old.items():
                self.assertIn(k, r_new)
                self.assertEqual(v, r_new[k], f'{method} {k}')
            for k in ('trade_frequency_gt_1e-5', 'trade_frequency_gt_1e-3', 'no_trade_fraction_lt_1e-5',
                      'no_trade_fraction_lt_1e-3', 'mean_band_halfwidth', 'degenerate_band_fraction'):
                self.assertIn(k, r_new)
            self.assertLessEqual(r_new['trade_frequency_gt_1e-3'], r_new['trade_frequency_gt_1e-5'])
            self.assertLessEqual(r_new['trade_frequency_gt_1e-5'], r_new['trade_frequency'])


class TestMatchedWWVariants(unittest.TestCase):
    def test_identical_initial_parameters_prior_and_bounds(self):
        for option in ('european', 'lookback'):
            prices, x, delta, gamma, _ = market(option)
            models = {}
            for method in WW_METHODS:
                torch.manual_seed(42)
                models[method] = new.make_model(option, method, 10.)
            ref = models['WW_HARD'].state_dict()
            for method in WW_METHODS:
                sd = models[method].state_dict()
                self.assertEqual(list(sd), list(ref))
                for k in ref:
                    self.assertTrue(torch.equal(sd[k], ref[k]), f'{option} {method} {k}')
                self.assertTrue(models[method].prior)
                self.assertTrue(torch.equal(models[method].net[-1].weight, torch.zeros_like(models[method].net[-1].weight)))
                self.assertTrue(torch.equal(models[method].net[-1].bias, torch.zeros_like(models[method].net[-1].bias)))
            self.assertEqual({m: models[m].mode for m in WW_METHODS},
                             {'WW_HARD': 'hard', 'WW_NTBN': 'tanh', 'WW_SOFTPLUS': 'softplus'})
            with torch.no_grad():
                for i in (0, 10, x.shape[0] - 1):
                    for cost in COSTS:
                        b = [models[m].bounds(x[i], delta[i], gamma[i], prices[i], cost) for m in WW_METHODS]
                        for lo, hi in b[1:]:
                            self.assertTrue(torch.equal(lo, b[0][0]) and torch.equal(hi, b[0][1]))

    def test_same_beta_reaches_both_smooth_clamps(self):
        a = types.SimpleNamespace(beta=10.)
        m1 = new.make_model('european', 'WW_NTBN', a.beta); m2 = new.make_model('european', 'WW_SOFTPLUS', a.beta)
        self.assertEqual(m1.beta, m2.beta)


class TestSoftplusVariant(unittest.TestCase):
    def test_forward_uses_softplus_clamp(self):
        prices, x, delta, gamma, _ = market('european')
        torch.manual_seed(42)
        m = new.Band('european', 'WW_SOFTPLUS', 10.); randomise_last_layer(m)
        prev = torch.rand(x.shape[1], generator=torch.Generator().manual_seed(2))
        with torch.no_grad():
            lo, hi = m.bounds(x[5], delta[5], gamma[5], prices[5], base.LOW)
            self.assertTrue(torch.equal(m(x[5], prev, delta[5], gamma[5], prices[5], base.LOW),
                                        softplus_clamp(prev, lo, hi, 10.)))

    def test_finite_forward_backward_on_real_market(self):
        for option in ('european', 'lookback'):
            data = market(option, paths=512)
            for cost in COSTS:
                for shift in (None, 0., -1.):
                    torch.manual_seed(42)
                    m = new.make_model(option, 'WW_SOFTPLUS', 10.)
                    if shift is not None:
                        randomise_last_layer(m, shift=shift)
                    loss, grads = loss_and_grads(new, m, data, cost, 'WW_SOFTPLUS')
                    self.assertTrue(torch.isfinite(loss), f'{option} {cost}')
                    self.assertTrue(all(torch.isfinite(g).all() for g in grads), f'{option} {cost}')
                    self.assertGreater(sum(g.abs().sum().item() for g in grads), 0., f'{option} {cost} zero gradient')
                    with torch.no_grad():
                        p, t, f, tf, ex = new.pnl(data, cost, m, 'WW_SOFTPLUS', stats=True)
                    for v in (p, t, f, tf, ex['halfwidth'], ex['degenerate']):
                        self.assertTrue(torch.isfinite(v).all())

    def test_zero_cost_initial_band_is_degenerate_and_returns_delta(self):
        """cost 0 + zero residual: widths are 0, so every clamp returns delta (midpoint fallback)."""
        prices, x, delta, gamma, _ = market('european')
        prev = torch.rand(x.shape[1], generator=torch.Generator().manual_seed(4))
        for method in WW_METHODS:
            torch.manual_seed(42)
            m = new.make_model('european', method, 10.)
            with torch.no_grad():
                for i in (0, 20):
                    out = m(x[i], prev, delta[i], gamma[i], prices[i], 0.)
                    self.assertTrue(torch.equal(out, delta[i]), method)

    def test_one_training_step_finite_for_all_ww_variants(self):
        for method in WW_METHODS:
            torch.manual_seed(42)
            m = new.make_model('european', method, 10.)
            opt = torch.optim.Adam(m.parameters(), lr=1e-3)
            data = market('european', paths=256, seed=4200001)
            loss, _ = loss_and_grads(new, m, data, base.LOW, method)
            opt.step()
            self.assertTrue(torch.isfinite(loss))
            self.assertTrue(all(torch.isfinite(p).all() for p in m.parameters()))


if __name__ == '__main__':
    unittest.main()
