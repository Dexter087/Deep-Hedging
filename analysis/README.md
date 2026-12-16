# Deep Hedging — consolidated experimental analysis
Daksha Mothukuri · V S S Ananya Yamali

This is an **analysis/evidence bundle**, not the final submission repository. It rebuilds all statistics and six figures from the eight user-provided summary CSVs without training another model. Older convergence, appendix, and teammate pilot artifacts are preserved separately; none are counted again in the 738-run audit.

## Quick start (Windows, project environment)
Extract the ZIP, open Command Prompt in this folder, activate your existing Deep Hedging virtual environment if available, and run:
```cmd
python analyze.py
```
Dependencies for the analysis alone: Python, NumPy, pandas, Matplotlib, SciPy. No PyTorch or GPU required. Package versions used to generate these files are listed in requirements_analysis.txt.

## Contents
- `data/raw/`: exact original summary files (2)–(9); inspect source_inventory.csv for SHA-256 and provenance.
- `tables/all_runs.csv`: 738 unique rows. Empty optional diagnostic fields mean unavailable, not zero.
- `tables/baseline_five_seed_summary.csv`: complete 22-level baseline, 42–46.
- `tables/matched_eight_method_summary.csv`: 96 rows collapsed into 32 method/option/cost groups, seeds 42–44 only; mean, sample SD and nonmissing count for each metric.
- `tables/learning_rate_summary.csv`: European clamp comparison at two learning rates (36 matched runs including previously trained .001 configurations).
- `tables/paired_runs.csv`, `paired_by_setting.csv`, `paired_seed_level_aggregate.csv`: paired price-spread and selected test-loss comparisons. Positive benefit = lower candidate endpoint. Exact two-sided sign test uses independent seed units rather than treating multiple costs from one seed as independent. The t intervals are exploratory, unadjusted, and require approximate normality of seed-level differences; no significance assertion is based on them.
- `tables/factorial_per_seed.csv`, `factorial_contrasts.csv`: matched 2×2 WW-prior/clamp contrasts. Positive effect = increased price spread (worse). Interaction = difference of prior effects between tanh and hard clamps, on raw spread scale.
- `tables/degenerate_band_cases.csv`: nonzero degeneracy diagnostics at the available settings.
- `tables/audit.json`: passed checks and limitations.
- `figures/`: six new charts in PNG and vector SVG.
- `data/earlier_evidence/`: selected historical CSVs, configs, histories, figures and teammate notes from prior archives; separated from full-scale summaries.
- Source code is in the parent project folders (reproduction/, modern/, experiments/); the final local export matched the reference SHA-256 values.
- `notes/AUDIT.md`: consolidated findings, limitations and report checklist.
- `../audit/collect_project_evidence.py`: export the current local project evidence without modifying local files. It includes source, CSV/JSON logs, figures, selected final model weights, and a manifest; it excludes optimizer checkpoints and the virtual environment. Use --no-weights if upload size is excessive.
- `../SUBMISSION_SHA256.txt`: integrity hashes of the packaged files. If regenerating outputs, their hashes may change.

## Next step
From your original Windows project root, run the collector script using the actual path where you extracted it:
```cmd
cd /d "%USERPROFILE%\Documents\Deep-Hedging"
python "%USERPROFILE%\Downloads\DeepHedging_Analysis\collect_project_evidence.py" --root .
```
The command assumes the bundle was extracted into Downloads\DeepHedging_Analysis. If you used another folder, adjust that path. It prints the path of a timestamped evidence ZIP. Review it and upload it here. No further model training is needed for this step.

## Definitions and context
- Price spread = mean(log exponential loss per evaluation repetition) minus matching seed's zero-cost delta premium. It is not the 2026 paper's bid–ask spread.
- Cost is a proportional decimal, not a percentage; plots multiply by 100 for percent.
- Turnover is total absolute position change averaged over test paths. Trade frequency is the fraction of hedge steps with absolute position change >1e-8, averaged over paths and repetitions. It is not directional prediction accuracy.
- Near-zero-gradient epochs count training epochs at global parameter-gradient norm <1e-8. Missing diagnostics are not inferred.
- Band degeneracy means signed halfwidth (upper-lower)/2 <=1e-7 before the midpoint fallback; negative signed halfwidth indicates crossed predicted boundaries.
- The published 2021 research and the 2026 follow-up were compared in the repository-informed legacy_28 market grid, not by claiming an exact reproduction of the 2026 native setup.
