# Consolidated audit and research findings
**Project:** Deep Hedging — no-transaction bands and smooth projection  
**Team:** Daksha Mothukuri and V S S Ananya Yamali  
**Status:** main computational phase complete; local artifacts still need final verification.

## 1. Scope and numerical checks
The eight summary CSVs (2)–(9) contain 738 unique configurations: 660 in the 2021 sweep and 78 modern configurations. Of these, 518 are 1,000-epoch neural training runs and 220 are analytical WW evaluations. All use 50,000 paths and 20 evaluation repetitions. For these rows, summed recorded runtime is approximately 15.37 hours, not necessarily wall-clock elapsed time. Separate smoke, public repository, convergence, appendix and pilot runs are not included in this count.

Passed: full expected cost/seed/method/LR Cartesian grids, no duplicate configurations, finite present numeric values, positive test losses, nonnegative turnover/fees, consistency of price spread and utility, expected epochs, validation intervals, and zero-cost delta reference equality across methods/settings at the same option/seed. Identical zero-cost premiums support matching evaluation settings but do not alone prove bitwise equality of every path or correctness of weights. Missing optional diagnostic columns remain null.

The market is a common simulated Black–Scholes/GBM environment, legacy_28: nominal maturity 30 days, dt=1/365, 28 stochastic moves (repository-informed inference, not confirmed paper protocol), initial spot 1, volatility .20, European strike 1 and Lookback strike 1.03. The source snapshots are from archival handoffs. The current machine's final configuration files, weights and complete training histories have not yet been audited.

## 2. Five-seed baseline
Across 21 positive transaction cost levels per option and seeds 42–46, NTBN has a smaller spread than FFN in 210/210 matched pairs (105 per option). NTBN beats WW in 178/210 pairs, loses 17, and ties 15. The baseline sweep includes cost zero separately. Mean premiums at zero transaction cost are very close and slight negative estimated spreads can arise from Monte Carlo variation.

The learning curves and original architecture/learning-rate ablations in earlier archives are not counted as extra observations for this sweep. At sufficiently high cost, original NTBN learns to hold zero stock in every seed; this is observed at cost >=0.1171% for European and >=0.0912% for Lookback. Lower transaction cost does not guarantee lower payoff risk; report utility, fees and risk together.

## 3. Matched modern comparison
The 96 rows at LR=.001 include original methods WW, FFN, NTBN plus ZERO_HARD, ZERO_SOFT, WW_HARD, WW_NTBN (tanh), WW_SOFTPLUS. Three matching seeds, two options, two selected costs.

Mean price spreads:

| Option/cost | WW-hard | WW-tanh | WW-Softplus | Softplus reduction vs tanh | Softplus higher vs hard |
|---|---:|---:|---:|---:|---:|
| European, 0.0553% | .000324179 | .001169616 | .000328929 | 71.88% | 1.47% |
| European, 0.6738% | .000533463 | .015812364 | .000536909 | 96.60% | .65% |
| Lookback, 0.0553% | .000246132 | .001335007 | .000255232 | 80.88% | 3.70% |
| Lookback, 0.6738% | .000313200 | .010131417 | .000314606 | 96.89% | .45% |

Softplus achieves lower test loss and lower spread than tanh in all 12 matched base-LR runs. WW-hard achieves lower test loss and spread than Softplus in all 12. Softplus vs the historical NTBN has 3 wins, 9 losses (at the four matched settings), with mean differences modest. Original NTBN and WW-hard are not interchangeable: different residual initialization/prior.

Hard is the stronger economic baseline at LR .001. At low cost Softplus trades on almost every step using the 1e-8 threshold, not an exact hold rule, but its total turnover is near WW-hard (European .358 vs .340; Lookback .187 vs .188). Tanh has higher turnover (1.994 and 2.316). At high cost WW-hard holds zero and Softplus incurs small residual trades. Tanh can have lower P&L standard deviation/tail loss despite worse exponential-risk utility: a financial risk-versus-fees tradeoff.

## 4. Structural-prior × clamp ablation
All four variants use zero final-layer residual initialization, isolated WW prior versus no prior, hard versus tanh. Prior addition improves low-cost hard spread by 5.45% European and 3.55% Lookback, ties at high cost. For tanh, the prior worsens spread by 22.43% and 217.24% in European low/high, worsens 5.01% for Lookback low and improves 34.55% at Lookback high. Switching tanh to hard improves spread for each option/cost and each prior condition. This is descriptive evidence that clamp choice has a larger observed economic effect than prior inclusion under these settings, not a universal causal claim beyond the controlled simulation. Use the raw-scale paired 2×2 contrasts to quantify interactions.

## 5. Learning-rate sensitivity
In the additional European LR=.01 study, all three clamp methods were run at both costs with three seeds. Tanh improves substantially at .01, but Softplus still reduces spread relative to tanh by 63.98% (low) and 79.15% (high), with all six matched test losses lower. This brings the all-settings tanh-versus-Softplus tally to 18/18 paired comparisons. Hard versus Softplus at .01: Softplus wins all three low-cost pairs, loses all three high-cost pairs. Softplus mean spread varied by +.16% at low cost and -.34% at high cost versus LR .001. This shows robustness to the **two tested** learning rates, not general hyperparameter insensitivity.

At LR=.01 and high cost, tanh seed 42 and 44 report degenerate fraction 1, signed mean halfwidth -0.611823 and -0.516283 respectively. Seed 43 has fraction 0 and positive width. The code measures pre-fallback signed width; these are not negative executed physical bands. Both hard/Softplus have 0 degenerate states across observed full-scale diagnostic runs. Attribution to clamp alone is not established by these diagnostic cases.

## 6. Mathematical and gradient motivation
Use the local fixed-band analysis from A1/A2 (earlier evidence). Let m=(l+u)/2, h=(u-l)/2>0, z=(previous position-m)/h, beta=10:
- Hard: m+h clip(z,-1,1).
- Tanh: m+h tanh(beta z); derivative beta(1-tanh²(beta z)).
- Normalized Softplus: m+h[-1+(softplus(beta(z+1))-softplus(beta(z-1)))/beta]; derivative sigmoid(beta(z+1))-sigmoid(beta(z-1)).
- Code uses midpoint fallback if h<=1e-7. The existing hard clamp has its own crossed-band midpoint convention.

At beta=10 the documented fixed-band interior median derivative is 1 hard, .001816 tanh, .9933 Softplus. The 28 repeated-clamp median Jacobian is 1, approximately 1e-195, .8413. These are local derivatives with fixed boundaries, not whole-network guarantees; Softplus slowly drifts toward the center on repeated interior steps. The smooth map is a proposed application, not a claim of mathematical novelty.

The full-scale diagnostic counts global parameter gradient norm <1e-8 per epoch. High-cost WW-hard means: 946.3/1000 European LR=.001; 991.7/1000 European LR=.01; 999/1000 Lookback LR=.001. Softplus 0 in all corresponding runs. This supports gradient activity, not a claim of faster learning or better economic policy. A zero gradient may be appropriate once zero trading is learned.

## 7. Statistical interpretation
Reported SD is sample SD across independent seed labels. The same seed is paired across methods and costs; do not treat 210 baseline pairs or 18 modern pairs as independent observations. For a combined summary, we average raw candidate benefit within each seed over the stated option/cost conditions and test across seed summaries. Benefits are reference minus candidate (positive favors candidate). The exact two-sided sign test with 5 wins / 5 seeds has p=.0625, and 3 wins / 3 seeds has p=.25. In the baseline FFN comparison the seed-aggregated mean price-spread benefit is approximately .000367, 5/5 seeds; in base-LR tanh vs Softplus it is .006753, 3/3 seeds. The accompanying t intervals assume approximate normality with tiny samples and are exploratory, not definitive. No correction for multiple comparisons was applied; do not claim statistical significance or equivalence. Relative reductions refer to the mean spread, not to hedging accuracy or total premium unless expressly specified.

## 8. Report-ready framing and remaining evidence
The core narrative is (i) reproduce original repository, (ii) independently reconstruct 2021 experiments, (iii) evaluate the newer 2026 architecture under a common setup, (iv) isolate prior and clamp changes, (v) propose and test normalized Softplus projection, and (vi) report performance/gradient/risk tradeoffs, including near-unhedged high-cost behavior.

The 2026 paper has not been reproduced in its native maturity, option set, architecture, QVI benchmark or pricing convention. Treat this as a common-environment comparison and Lookback extension. The modern three-seed comparison uses only two positive transaction cost levels; no claims about all possible transaction fees, markets, or convergence speed. The 2021 grid and exact deviations from paper values must be described transparently. Time comparisons are recorded compute time, confounded by concurrent jobs/hardware load.

Before final submission: obtain local repository commit/clean status, current source and configuration hashes, complete per-run histories/summaries, repository reproduction outputs, representative final weights and existing figures; verify the original and modern result counts against CSVs, review degenerate tanh diagnostics, and check published citation details. Do not retrain solely to regenerate figures. Use the local evidence collector; final report and editable PPT are separate deliverables.
