# A1–A3 findings note — clamp ablation (Ananya)

All numbers below are copied from Ananya's Colab runs (CPU, Python 3.13.18, torch 2.14.1+cpu,
15 December 2026). Nothing was estimated or filled in. Original scripts verified unmodified
(SHA-256 `5db6097f…` and `254fe2c1…`) before and after every stage.

## Status of every stage

| Stage | Command | Outcome |
|---|---|---|
| A1 clamp analysis | `python experiments/clamp_ablation/a1_clamp_analysis.py` | 8/8 required checks PASS, 96/96 edge cases |
| A2 gradient analysis | `python experiments/clamp_ablation/gradient_analysis.py` | 7/7 required checks PASS |
| Unit + regression tests | `python -m unittest discover -s experiments/clamp_ablation -p "test_*.py" -v` | 25/25 OK |
| CPU smoke (handoff command) | see README | 6/6 summaries, 21/21 checks PASS |
| Six-run pilot (CPU) | see README | 6/6 runs finished, matched groups, finite losses and gradients |

`modern/modern_clamp_ablation.py` SHA-256: `20bb45fc8135b9baf06a57ffd470606da2e87e799cf891e1b0d724249dc1b5d7`.
Regression tests show it gives bit-identical outputs and losses to `modern_comparison.py` for
WW_HARD, WW_NTBN, ZERO_HARD, ZERO_SOFT, FFN and NTBN (real `base.market()` paths, both options,
costs 0 / exp(−7.5) / exp(−5), including crossed bands).

## A1 — what the clamps do to a position (β = 10 unless stated)

Band [0.2, 0.7] (h = 0.25), float64, 2,001 points:

| | Hard | Tanh (2026) | Softplus |
|---|---|---|---|
| mean \|f(x) − x\| inside the band | 0 | 0.108 | 0.0020 |
| max \|f(x) − x\| inside the band | 0 | 0.192 | 0.017 |
| MAE to hard clamp (z ∈ [−2, 2]) | 0 | 0.054 | 0.0021 |

* Softplus converges to the hard clamp as β grows (MAE 0.085 → 0.000082 from β = 1 to 50);
  tanh moves *away* from it (MAE 0.022 → 0.061): at large β it becomes a step function.
* At small β (1, 2) Softplus is further from the hard clamp than tanh. Softplus is only a good
  hard-clamp approximation for moderately large β.
* Repeated application to a fixed band (28 steps, units of h): tanh moves interior positions by
  0.43h on the first application and puts 100 % of them on a band edge (β ≥ 5); Softplus moves
  them 0.008h on the first application and 0.071h in total, drifting slowly *towards the centre*
  (a real side effect); hard moves nothing. The band centre is an unstable fixed point of tanh
  (slope β > 1): a rounding-level offset is amplified until the position reaches an edge.

## A2 — derivatives w.r.t. the previous hedge (β = 10, band [0.2, 0.7])

| | Hard | Tanh | Softplus |
|---|---|---|---|
| median \|df/dx\| inside | 1 | 0.0018 | 0.993 |
| max \|df/dx\| inside | 1 | 10 (= β at the centre) | 0.9999 |
| interior fraction \|df/dx\| < 1e-3 | 0 | 0.47 | 0 |
| interior fraction \|df/dx\| > 1 | 0 | 0.18 | 0 |
| median \|dz₂₈/dz₀\|, 28 repeated clamps, fixed band | 1 | ≈ 1e-195 | 0.84 |

* Autograd equals the analytical derivatives (max error ≤ 7.1e-15, except 2.1e-9 for Softplus
  β = 50, caused by PyTorch's softplus switching to its linear branch above input 20).
* d/dl and d/du agree with central finite differences (117 cases, max error 8.4e-8).
* Softplus derivative lies in [0, 1] everywhere (never amplifies); tanh both amplifies (centre)
  and saturates (rest of band).
* These are local diagnostics of the previous-position path; the network also receives gradient
  through l and u, and the band moves every step. They do not by themselves prove training speed.

## A3 pilot — WW prior fixed, only the clamp changes

European option, seed 42, 2,048 paths × 100 epochs, 3 evaluation repetitions, validation every 25
epochs, Adam lr 0.001, β = 10, legacy_28 grid, CPU. Trade counts use |trade| > 1e-3 ("real trade");
the original 1e-8 convention counts Softplus's tiny adjustments as trades (≈ 1.0 for both smooth clamps).

### Low cost (exp(−7.5) ≈ 0.000553)

| | WW_HARD | WW_NTBN (tanh) | WW_SOFTPLUS |
|---|---|---|---|
| test loss | 1.023256 | 1.023738 | 1.023234 |
| price spread | 0.000903 | 0.001374 | 0.000882 |
| mean turnover | 0.416 | 2.041 | 0.429 |
| mean fees | 0.000238 | 0.001138 | 0.000245 |
| trade frequency (\|trade\| > 1e-3) | 0.226 | 0.953 | 0.546 |
| P&L std | 0.0188 | 0.0129 | 0.0183 |
| CVaR95 loss | 0.0627 | 0.0468 | 0.0629 |
| mean band half-width | 0.504 | 0.249 | 0.509 |
| degenerate/crossed band fraction | 0 | 0.037 | 0 |

### High cost (exp(−5) ≈ 0.006738)

| | WW_HARD | WW_NTBN (tanh) | WW_SOFTPLUS |
|---|---|---|---|
| test loss | 1.023390 | 1.039692 | 1.023399 |
| price spread | 0.001034 | 0.016837 | 0.001043 |
| mean turnover | 0 | 2.382 | 0.00124 |
| mean fees | 0 | 0.01620 | 0.0000085 |
| trade frequency (\|trade\| > 1e-3) | 0 | 0.954 | 0 |
| paths with total turnover < 1e-3 | 1.000 | 0 | 0.519 |
| P&L std | 0.0338 | 0.0268 | 0.0338 |
| CVaR95 loss | 0.1203 | 0.0891 | 0.1203 |
| mean band half-width | 1.888 | 0.372 | 2.130 |
| degenerate/crossed band fraction | 0 | 0.125 | 0 |
| epochs with gradient norm < 1e-8 | **38** (exactly 0 from ≈ epoch 62) | 0 | 0 (min 3.5e-5) |

### Observations (one seed — descriptive, not significance claims)

1. **Replacing tanh by Softplus removed the excess trading of WW_NTBN in this pilot.** Within each
   cost, WW_SOFTPLUS's turnover and fees are close to WW_HARD and far below WW_NTBN (low cost:
   0.429 vs 2.041 turnover; high cost: 0.0012 vs 2.38). Its price spread is within about 2–3 % of
   WW_HARD at low cost and 1 % at high cost, versus 1.5× and 16.3× higher for WW_NTBN.
2. **WW_NTBN under our settings reproduces Daksha's full-scale finding qualitatively**
   (full-scale seed 42: spread 0.001166 / 0.017511, high-cost turnover 2.47). It trades at about
   95 % of steps, learns narrower bands (0.25 / 0.37 vs ≈ 0.5 / ≈ 2 for the other two), has
   crossed/degenerate bands in 3.7 % / 12.5 % of evaluations, and reaches *lower* P&L std and CVaR
   — it hedges more tightly but pays more in fees than it saves in risk under the exponential
   objective. Hypothesis (untested): because the tanh clamp cannot hold a position, the optimiser
   narrows the band to track delta closely rather than exploit a no-trade region.
3. **WW_SOFTPLUS does not exactly reproduce no-trade behaviour.** At low cost it makes small
   adjustments: 54.6 % of steps have |trade| > 1e-3 versus 22.6 % for WW_HARD, at only 3 % more
   turnover. This matches the slow centre-ward drift found in A1.
4. **Hard clamp stopped learning at high cost; Softplus kept a gradient.** WW_HARD converged to a
   no-trade (unhedged) policy and its parameter gradient became exactly zero for the last 38
   epochs: once every position lies strictly inside the band, the hard clamp passes no gradient to
   the band boundaries. WW_SOFTPLUS reached a near-identical policy and loss but kept a small
   non-zero gradient (decaying to ≈ 4e-5). Within 100 epochs this did **not** translate into a
   better loss (difference ≈ 9e-6). Whether it helps escape the no-trade solution with a longer
   budget is an open question.
5. At high cost both WW_HARD and WW_SOFTPLUS are effectively unhedged (P&L std 0.0338). This
   mirrors the milestone-1 finding for the original NTBN. The pilot has no unhedged baseline on
   the same test paths, so "equals unhedged" is inferred from turnover = 0, not measured.
6. The WW_HARD vs WW_SOFTPLUS loss differences (2e-5 and 9e-6) are tiny. With one seed and three
   2,048-path evaluation repetitions they are very likely within Monte Carlo noise. They are not
   evidence that Softplus is better or worse than the hard clamp.

## Limitations

* One training seed, 2,048 paths, 100 epochs, 3 evaluation repetitions: a pilot, not a
  reproduction-scale or statistically conclusive experiment. No error bars.
* Not comparable with full-scale (50,000 × 1,000) results; compare only within a cost, seed and device.
* Fixed β = 10 for both smooth clamps (the 2026 paper's value); results may change with β.
* Our environment is the 2021 paper's 28-step, 30-day setup with lr 0.001, not the 2026 paper's
  one-year setup and lr 0.01. The pilot shows a limitation of the tanh clamp under these
  conditions, not that the 2026 architecture is generally inferior.
* A1/A2 repeated-application diagnostics use a fixed band; in training the band moves each step.
* Trade-frequency thresholds 1e-5 and 1e-3 are reporting choices (agreed with Ananya); the
  original 1e-8 column is kept unchanged.
* European option only in the pilot (lookback exercised only in tests and smoke).
* The Softplus function is not novel; the contribution is testing it as a band-enforcement
  mechanism in this controlled comparison.

## Suggested next steps for Daksha (not run)

* Same three-model comparison with seeds 42–44 (and ideally the full 50,000 × 1,000 budget) to
  attach error bars to the WW_HARD vs WW_SOFTPLUS differences.
* β sweep for WW_SOFTPLUS (e.g. 10, 20, 50), since A1/A2 show larger β is closer to hard clipping
  and reduces the centre-ward drift.
* Longer training at high cost to test whether Softplus's non-zero gradient lets the band leave
  the no-trade solution where the hard clamp's gradient is exactly zero.
* Add the unhedged (NAKED) reference on the same test stream for the high-cost comparison.
