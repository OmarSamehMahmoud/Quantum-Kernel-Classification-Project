# Experiment Protocol

1. Load the Wisconsin Diagnostic Breast Cancer binary classification dataset from scikit-learn.
2. Make a stratified 75/25 train/test split with random seed 42.
3. Select one deterministic stratified subset of at most 140 observations from the training partition for all model comparisons.
4. Retain four PCA coordinates for four-qubit feature maps. The four coordinates keep exact statevector simulation tractable; report explained-variance ratios for each final quantum model.
5. For every quantum cross-validation fold, fit standardization and PCA on that fold's training rows only, then transform its validation rows without refitting. For the angle-embedding model, fit the [-pi, pi] angle scaler on the fold's training PCA coordinates only.
6. Construct each fold's quantum train/train and validation/train fidelity-kernel blocks independently after fold-local preprocessing. Tune C using four-fold stratified CV.
7. After selecting C, refit quantum preprocessing on the complete selected training subset, compute the final train/train and held-out-test/train kernels, and fit the final QSVM.
8. Tune classical linear, RBF, and polynomial SVMs with four-fold stratified CV on the same selected training observations; standardization is inside each sklearn Pipeline fold.
9. Evaluate final models once on the held-out test set. The test partition is never used for preprocessing, model selection, or threshold selection.
10. Save kernel heatmaps for the first 15 training observations, circuit diagrams, metrics, and dataset/PCA metadata.

The sample cap is a computational trade-off, not a change to the assignment requirement. Increase `--max-train` for a more expensive experiment. Exact statevector simulation has exponential state storage in qubit count and quadratic pairwise kernel construction in sample count.
