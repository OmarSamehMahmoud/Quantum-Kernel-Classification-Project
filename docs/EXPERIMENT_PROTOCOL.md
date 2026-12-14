# Experiment Protocol

1. Load the Wisconsin Diagnostic Breast Cancer binary classification dataset from scikit-learn.
2. Make a stratified 75/25 train/test split with random seed 42.
3. Fit standardization and PCA using training data only.
4. Retain four PCA coordinates for four-qubit feature maps. The four coordinates are used to keep exact statevector simulation tractable; report the explained-variance ratio in the generated JSON.
5. Scale the PCA coordinates to [-pi, pi] for the Part 5 angle-embedding experiment.
6. Use one stratified, deterministic cap of at most 140 training observations for quantum kernel computation. The test set is never subsampled.
7. Tune each precomputed-kernel QSVM's C with four-fold stratified CV. Each fold constructs the correct train/train and validation/train kernel blocks.
8. Tune classical linear, RBF, and polynomial SVMs with four-fold stratified CV on the same selected training observations.
9. Evaluate final models once on the held-out test set.
10. Save kernel heatmaps for the first 15 training observations, circuit diagrams, metrics, and dataset/PCA metadata.

The sample cap is a computational trade-off, not a change to the assignment requirement. Increase `--max-train` for a more expensive experiment. Exact statevector simulation has exponential state storage in qubit count and quadratic pairwise kernel construction in sample count.
