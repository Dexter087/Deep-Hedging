# Ananya — A1–A3 clamp ablation (Deep Hedging project)

New files only. `reproduction/paper_reproduction_v2.py` and `modern/modern_comparison.py`
were never edited. Expected SHA-256 (from `SOURCE_SHA256.txt`), verified before and after every stage:

```
5db6097f99c4b7a0b7a1fefb49e4c66dac0680bd13f9927ec49d7706b2963297  reproduction/paper_reproduction_v2.py
254fe2c1fc36be8f4e31c59898a35f352ea2913adb9007e0e15db27a7e9f07a9  modern/modern_comparison.py
20bb45fc8135b9baf06a57ffd470606da2e87e799cf891e1b0d724249dc1b5d7  modern/modern_clamp_ablation.py (new)
```

Results and interpretation: **FINDINGS.md**.

## Files (place inside the unzipped `DeepHedging_Handoff/` project root)

```
experiments/clamp_ablation/
  clamp_functions.py     A1  hard / tanh / normalized Softplus clamps (pure PyTorch)
  a1_clamp_analysis.py   A1  grid metrics, edge cases, repeated application, plots
  gradient_analysis.py   A2  autograd vs analytical df/dx, d/dl d/du vs finite differences, repeated-clamp gradient
  test_clamps.py         A1/A2 unit tests (15), incl. equality with base.clamp_band and the original tanh Band
  test_regression.py     A3 regression tests (10) against modern_comparison.py
  pilot_analysis.py      A3 pilot tables and plots (reads run folders only)
  results/ figures/      A1/A2 outputs
modern/
  modern_clamp_ablation.py  copy of modern_comparison.py + WW_SOFTPLUS + extra metrics
outputs/
  smoke_cpu/                 CPU smoke run (6 runs)
  pilot_2048_100_cpu/        six-run pilot (+ analysis/)
notebooks/                   the Colab notebooks that ran everything
```

## Changes in modern_clamp_ablation.py relative to modern_comparison.py

* New method `WW_SOFTPLUS`: WW prior + zero-initialised residual + normalized Softplus clamp (same β).
* Band clamp mode is explicit: hard (ZERO_HARD, WW_HARD), tanh (ZERO_SOFT, WW_NTBN), softplus (WW_SOFTPLUS).
  `Band.bounds`, the hard branch and the tanh formula are unchanged.
* Extra evaluation-only columns: `trade_frequency_gt_1e-5`, `trade_frequency_gt_1e-3`,
  `no_trade_fraction_lt_1e-5`, `no_trade_fraction_lt_1e-3`, `mean_band_halfwidth`, `degenerate_band_fraction`.
* `history.csv` gains `grad_near_zero` (norm < 1e-8); summary gains `near_zero_grad_epochs`.
* Config version `clamp_v1` with SHA-256 of sources; clear error if CUDA requested but unavailable.

## Commands (run from the project root)

| Stage | Command |
|---|---|
| Tests (25) | `python -m unittest discover -s experiments/clamp_ablation -p "test_*.py" -v` |
| A1 | `python experiments/clamp_ablation/a1_clamp_analysis.py` |
| A2 | `python experiments/clamp_ablation/gradient_analysis.py` |
| Smoke | `python modern/modern_clamp_ablation.py --stage smoke --device cpu --methods WW_HARD WW_NTBN WW_SOFTPLUS --options european lookback --paths 128 --epochs 2 --eval-reps 1 --val-every 1 --seeds 42 --beta 10 --grid legacy_28 --output <dir>/smoke_cpu` |
| Pilot | `python modern/modern_clamp_ablation.py --stage ablation --device cpu --methods WW_HARD WW_NTBN WW_SOFTPLUS --options european --costs 0.0005530843701478336 0.006737946999085467 --seeds 42 --paths 2048 --epochs 100 --eval-reps 3 --val-every 25 --lr 0.001 --beta 10 --grid legacy_28 --output <dir>/pilot_2048_100_cpu` |
| Pilot analysis | `python experiments/clamp_ablation/pilot_analysis.py --run <dir>/pilot_2048_100_cpu` |

The pilot was run in two cells (one cost each) into the same folder; this is equivalent to the single command above.

## Stage log

| Stage | Date | Device | Result |
|---|---|---|---|
| Stage 0 | 2026-12-15 | Colab CPU (Python 3.13.18, torch 2.14.1+cpu) | both original hashes PASS |
| A1 | 2026-12-15 | Colab CPU | 8/8 required checks PASS, 96/96 edge cases |
| A2 | 2026-12-15 | Colab CPU | 15/15 unit tests OK, 7/7 required checks PASS |
| A3 tests + smoke | 2026-12-15 | Colab CPU | 25/25 tests OK; smoke 21/21 checks PASS (6 summaries) |
| A3 pilot | 2026-12-15 | Colab CPU | 6/6 runs, 10–15 s each; see FINDINGS.md |
