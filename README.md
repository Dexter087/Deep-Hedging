# Deep Hedging: Reproduction and Structural-Prior Clamp Ablations

**Team:** V S S Ananya Yamali · Daksha Mothukuri  
**Course:** Deep Learning, BS Data Science and Artificial Intelligence, IIT Madras Zanzibar

## Research objective
Learn transaction-cost-aware option hedging policies with neural networks. Reproduce the published No-Transaction Band Network (NTBN), reconstruct research-paper experiments, compare a recent WW-prior architecture in the same simulated market, isolate the roles of its prior and clamp, and test a normalized Softplus projection as a differentiable alternative.

The project uses synthetic market paths, not a downloaded historical financial dataset. The comparison is a research simulation, not investment advice or a live trading system.

## What is included
| Path | Purpose |
|---|---|
| original/ | Public repository snapshot, original README and license. Export metadata reports commit c061a1a673a82d63278ba6a3a4bf869a615a6c48 and an empty git status. |
| reproduction/ | Repository notebook, independent paper implementations, financial/time-grid audit. |
| modern/ | WW-prior/tanh architecture and matched clamp extension. |
| experiments/clamp_ablation/ | Clamp functions, analytical and gradient tests, pilot scripts and local diagnostic outputs. |
| results/ | Experiment config files, summary CSV/JSON, histories, final model weights and representative plots. Results include earlier stages and six duplicate European hard-clamp runs for provenance. |
| models/, figures/ | Original repository reproduction weights and figures. |
| analysis/ | The eight canonical input CSVs, reproducible consolidation script, paired statistics, plots, and earlier evidence including Ananya's CPU pilot. |
| audit/ | Original evidence manifest, omissions list, verification script and audit report. |
| requirements.txt | Recorded Windows GPU environment freeze; not a portable one-command installation guarantee. |
| requirements-portable.txt | Minimal cross-platform Python library list; install a suitable PyTorch build separately. |
| docs/ | Final report PDF, eight-slide presentation PDF and editable PPTX, and LaTeX report source. |
| SUBMISSION_SHA256.txt | SHA-256 hashes for files included in this package. |

**Compact package policy:** all exported source, numeric results, histories, final weights and configuration files are retained unchanged. The only original evidence files omitted are 324 redundant PNGs from the full transaction-cost sweep, listed explicitly in audit/omitted_redundant_sweep_pngs.txt. Their underlying numeric data and selected representative plots remain. The unabridged evidence export is DeepHedging_Evidence_20261216_135625.zip. Optimizer checkpoints and the virtual environment were excluded by the evidence collector before this package was made.

## Final documents
- [Final research report](docs/Deep_Hedging_Final_Report.pdf)
- [Final presentation (PDF)](docs/Deep_Hedging_Final_Presentation.pdf)
- [Final presentation (editable PowerPoint)](docs/Deep_Hedging_Final_Presentation.pptx)
- [Report source](docs/report_source/)

## Start here: reproduce the figures without a GPU
From the extracted project root, use the existing Python environment with NumPy, pandas, Matplotlib and SciPy:
```cmd
python analysis\analyze.py
python audit\verify_package.py
```
Run the regeneration command in a separate working copy if you want to preserve the byte-identical archive (generated SVG timestamps/IDs may change). The analysis script reads analysis/data/raw and creates precomputed tables and figures in analysis/tables and analysis/figures. It does not train models. Exact analysis dependency versions are in analysis/requirements_analysis.txt. A different analysis environment may change plotting details slightly.

The evidence verifier independently checks retained archive hashes, all 738 canonical summary rows against individual JSONs, 518 full training histories, gradient-count consistency where available, source hashes, ZIP serialization CRCs and finite stored float32 parameters. Optional on a machine with PyTorch:
```cmd
python audit\verify_package.py --torch-load
```
This additionally loads all final state dictionaries on CPU using weights_only=True. It does not re-evaluate test P&L. Existing audit was performed without PyTorch, so actual state-dict loading and CUDA inference remain unverified in that external environment.

## Environment and dataset
Recorded training hardware: NVIDIA GeForce RTX 5060 Laptop GPU (8 GB); CUDA runtime 13.0, PyTorch 2.13.0+cu130, Python 3.13.14 under Windows, with Adam. CPU is supported for smoke tests; full 50,000-path training can be much slower. Reuse the existing known-working virtual environment or install a compatible PyTorch build for your own GPU and analysis libraries. The recorded freeze contains platform-specific packages; do not blindly install it on Colab or another OS. The project simulates GBM paths with S0=1, volatility .20, dt=1/365 and nominal 30-day maturity, European strike 1 and path-dependent Lookback payoff with strike 1.03 as defined by the source. Consult the payoff code for exact definitions.

The legacy_28 grid is a repository-informed inference (28 stochastic price moves), not a confirmed setting of all experiments in the 2021 paper. paper_30 and consistent_28 are implemented as alternative grids. The modern comparison uses the same reconstructed short-maturity setting for fairness; it is **not** a full recreation of the 2026 native experiments.

## Optional quick smoke tests
Run from this project root. These write to new reruns/ directories, preserving archived results.
```cmd
python reproduction\paper_reproduction_v2.py --stage smoke --device cpu --paths 128 --epochs 2 --eval-reps 1 --val-every 1 --seeds 42 --grid legacy_28 --output reruns\baseline_smoke
python modern\modern_clamp_ablation.py --stage smoke --device cpu --methods WW_SOFTPLUS --options european lookback --paths 128 --epochs 2 --eval-reps 1 --val-every 1 --seeds 42 --beta 10 --grid legacy_28 --output reruns\softplus_smoke
python -m unittest discover -s experiments/clamp_ablation -p "test_*.py" -v
```
The teammate's saved logs document the CPU pilot, analytical tests and regression tests. The team's previous audit reran 25 unit/regression tests successfully; the final packaging environment has no PyTorch, so those tests were not rerun in this packaging step. CPU and GPU use different random streams and need not reproduce CUDA values exactly.

## Full reproduction recipes (optional — no need to retrain for review)
The archived notebooks and result folders are the primary evidence. Use a **separate copy** of the project when rerunning reproduction/repository_reproduction.ipynb; the notebook writes to the fixed repository_50000_200 output directories, and must be opened with working directory reproduction/. The original source notebook is retained in original/.

The following Windows CMD examples are expensive. Avoid running multiple full CUDA jobs simultaneously. All commands here write to fresh reruns/ directories. Existing archive folder names are listed in analysis/tables/source_inventory.csv and audit/verify_package.py.

### Independent 2021 reconstruction
```cmd
python reproduction\paper_reproduction_v2.py --stage convergence --grid legacy_28 --device cuda --paths 50000 --epochs 1000 --eval-reps 20 --val-every 10 --seeds 42 --output reruns\convergence
python reproduction\paper_reproduction_v2.py --stage appendix --grid legacy_28 --device cuda --paths 50000 --epochs 1000 --eval-reps 20 --val-every 10 --seeds 42 --output reruns\appendix
python reproduction\paper_reproduction_v2.py --stage sweep --grid legacy_28 --methods WW NTBN FFN --paths 50000 --epochs 1000 --eval-reps 20 --val-every 1000 --save-every 50 --seeds 42 43 44 45 46 --device cuda --output reruns\full_sweep
```

### Controlled WW prior / clamp comparison
```cmd
python modern\modern_comparison.py --stage compare --methods ZERO_HARD ZERO_SOFT --options european lookback --seeds 42 43 44 --paths 50000 --epochs 1000 --eval-reps 20 --val-every 1000 --lr 0.001 --grid legacy_28 --device cuda --output reruns\zero_prior
python modern\modern_clamp_ablation.py --stage ablation --methods WW_HARD WW_NTBN WW_SOFTPLUS --options european lookback --seeds 42 43 44 --paths 50000 --epochs 1000 --eval-reps 20 --val-every 1000 --lr 0.001 --beta 10 --grid legacy_28 --device cuda --output reruns\clamp_compare
python modern\modern_clamp_ablation.py --stage ablation --methods WW_HARD WW_NTBN WW_SOFTPLUS --options european --seeds 42 43 44 --paths 50000 --epochs 1000 --eval-reps 20 --val-every 1000 --lr 0.01 --beta 10 --grid legacy_28 --device cuda --output reruns\higher_lr
```
Regression tests show the extended implementation preserves the other methods' behavior. The canonical European tanh CSV was produced by modern_comparison.py before the diagnostic extension; it has no near-zero-gradient count or degenerate-band fraction, and missing diagnostics are left blank.

## Results in brief
- 660 original-sweep configurations (440 training runs, 220 analytical WW).
- 78 modern configurations; 738 total canonical rows, 518 trained-model histories. Six additional replicated European WW-hard runs are retained but excluded from the canonical count because a later diagnostic run has identical financial results.
- At nonzero costs, original NTBN beat FFN in 210/210 paired baseline comparisons.
- Softplus reduced mean spread relative to tanh by 63.98–96.89% across the tested option, cost and LR conditions; 18/18 matched runs had lower test loss.
- WW-hard generally gave the lowest spread, so Softplus is a differentiable alternative, not a universal improvement. It has nonzero small rebalancing trades and no exact interior hold.
- At high cost hard clamp had many near-zero-gradient epochs while Softplus had none under the recorded global threshold. This does not demonstrate superior optimization when holding zero is economically preferable.
- Sign tests are seed-level, not run-level; sample sizes are too small for strong statistical claims.

Price spread in this project is the entropic premium relative to the matching seed's zero-cost delta premium, not the 2026 paper's bid–ask price spread. Model architecture, diagnostics, metrics, and limitations are documented in analysis/notes/AUDIT.md.

## Research references
- Imaki et al., *No-Transaction Band Network: A Neural Network Architecture for Efficient Deep Hedging*. 2021 preprint: https://arxiv.org/abs/2103.01775 ; original repository: https://github.com/pfnet-research/NoTransactionBandNetwork
- Arzel and Lehdili, *Bridging Stochastic Control and Deep Hedging: Structural Priors for No-Transaction Band Networks*. 2026 preprint: https://arxiv.org/abs/2603.29994

The original repository license is preserved in original/LICENSE. The team implementation and analysis are distinguished from original authors' materials. The PDF citations and exact published protocol should be checked in the final academic report.
