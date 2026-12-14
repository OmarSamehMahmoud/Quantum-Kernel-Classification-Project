# Expanded robustness experiment protocol

The manually triggered `full-experiment` workflow now runs three independent experiments by default, using split seeds **42, 123, and 2026**. Each job uses `--max-train 426`, which retains the complete 75% stratified training partition of the 569-sample Wisconsin Diagnostic Breast Cancer dataset (426 training / 143 test samples per split).

## Why this is stronger

- Removes the earlier 140-sample quantum-training cap for the default workflow.
- Repeats the full comparison across three independently stratified train/test splits.
- Keeps the same quantum and classical model families and four-fold stratified CV.
- Passes the same split seed into train/test splitting, subset selection (when applicable), fold shuffling, and PCA reproducibility.
- Produces a separate artifact per seed, so no run overwrites another.

## Launch

Open the [full-experiment workflow](../.github/workflows/full-experiment.yml) in GitHub Actions and select **Run workflow**. Defaults are:

- `max_train = 426`
- `seeds = [42,123,2026]`

The workflow currently fixes the three seeds to `[42, 123, 2026]` so the consolidation job can collect every corresponding artifact. Use `426` for the complete training partition. Lower values are available for a quicker diagnostic run, but should not replace the full-data run in the final report.

## Interpreting the repeated runs

For each model, the workflow's final `summarize` job downloads all three artifacts and automatically produces `repeated_seed_summary.csv` and `repeated_seed_summary.md`, reporting mean and sample standard deviation for CV accuracy, held-out accuracy, balanced accuracy, macro-F1, and weighted-F1. The three individual artifacts retain per-seed confusion matrices and detailed results. Do not pool predictions from different test partitions into one confusion matrix. Keep each confusion matrix attached to its corresponding split.

These three runs are a small robustness check, not a formal external validation. The dataset is a built-in benchmark, and the results do not establish clinical readiness or quantum advantage.
