# Gas identification as sensors age

**SMVDU · Machine Learning · CSL DC 305 · Group 02**

| Group member | Enrolment number |
|---|---|
| Kavya Nandan | 24BCS035 |
| Harsh Kumar Singh | 24BCS027 |
| Akshit Raj | 24BCS007 |

> **AI-generated practice repository.** Codex wrote and ran this code, produced the tables and figures, and wrote the paper and this README. The course restricts AI use to language correction and debugging. This material exceeds that allowance. It cannot be represented as independent student work or a completed submission.

A sensor that recognised a gas correctly when it was new may misidentify it months later. Can we use a fresh batch of unlabelled readings to improve an older classifier? This experiment tests that question on six gases over 36 months.

**At C = 1, the result depends on which batches you measure.** Adjusting the inputs raised the RBF SVM’s mean accuracy across eight batches from **83.20% to 83.67%**. Across the last three, it fell from **78.21% to 78.04%**. The difference is easiest to see in two batches. Batch 9 lost 12 correct predictions out of 470. Batch 10 gained 86 out of 3,600. The smaller batch lost a larger share of its readings than the larger batch gained.

[Nested comparison](#supplementary-nested-walk-forward-validation) · [Practice paper](paper/Gas-Drift-Practice.pdf) · [Performance table](results/metrics.csv) · [Batch 9 errors](results/changes9.csv) · [Full confusion matrices](results/matrix_all.png) · [Data instructions](data/README.md)

![Accuracy and macro F1 for each model and test batch](results/overview.png)

## Reproduce the experiment

The local runs used macOS and Python 3.13.2. Run commands from the repository root. Python 3.13, a terminal and internet access for setup are required. The six direct dependencies are pinned in [requirements.txt](requirements.txt).

```sh
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python src/verify.py
```

To check the published numbers without retraining, run the last command after installation. It reconstructs accuracy and macro F1 from 48 confusion matrices and checks the batch means, paired changes and six validation scores against the README. Run Python with assertions enabled.

For a full run, download [UCI 224](https://archive.ics.uci.edu/dataset/224/gas+sensor+array+drift+dataset) and extract the archive into `data/` as described in [data/README.md](data/README.md). The first file must be `data/Dataset/batch1.dat`. Then run these commands in order.

```sh
python src/check_protocol.py
python src/preprocess.py
python src/pca_drift.py
python src/evaluate.py
python src/errors.py
python src/charts.py
python src/verify.py
```

Allow roughly 10–20 minutes on a similar Mac, excluding setup. The earlier solver took about nine minutes. The updated solver usually finishes sooner. Plotting can take longer on the first run while Matplotlib indexes fonts. Runtime varies by computer. Each evaluation prints the batch number. Rerunning replaces local predictions and derived outputs.

| Command | What it does | Typical time budget |
|---|---|---|
| `python src/check_protocol.py` | Tests the eight split boundaries on synthetic data without reading UCI labels | 2–15 s |
| `python src/preprocess.py` | Checks gas IDs, feature counts and finite values, prints all split sizes | 5–30 s |
| `python src/pca_drift.py` | Creates the full and zoomed PCA figures | 10–90 s |
| `python src/evaluate.py` | Fits the models, calls `drift.py`, saves private predictions and batch 9 diagnostics | 1–10 min |
| `python src/errors.py` | Computes the six aggregate CSV tables below | 5–30 s |
| `python src/charts.py` | Draws the comparison, class counts and confusion matrices | 15–90 s |
| `python src/verify.py` | Checks the aggregate results independently | 2–15 s |

## What a fair comparison requires

The [UCI dataset](https://doi.org/10.24432/C5RP6W) contains 13,910 readings, 128 features and ten chronological batches over 36 months. Each row starts with the true gas ID followed by 128 indexed measurements. The loader rejects incomplete or non-finite readings. All ten files passed. Gas IDs 1–6 are ethanol, ethylene, ammonia, acetaldehyde, acetone and toluene, in that order. We use the [explicit UCI file coding](https://archive.ics.uci.edu/dataset/270/gas%2Bsensor%2Barray%2Bdrift%2Bdataset%2Bat%2Bdifferent%2Bconcentrations) for the names. The concentration extension supplies documentation only. The experiments use UCI 224 exclusively.

For each test batch T from 3 through 10, train on batches 1 through T−1. The scaler learns its mean and standard deviation from those earlier readings. A previously tested batch enters training only when it is in the past. A random split would mix sensor ages.

![Common PCA projection of all batches](results/sensor_drift_detail.png)

The PCA plots use one pooled projection to make the panels comparable. The first two components explain 68.56% of variance. The closer view leaves 140 points outside the frame. The [full plot](results/sensor_drift.png) includes them. No classifier uses this pooled transform. Differences in gas mix and concentration can also change these distributions, so the plots alone cannot establish physical aging.

### Models and the adjustment

| Model | Fixed settings |
|---|---|
| Majority baseline | Predict the most common historical label for every reading |
| LDA | Singular value decomposition solver, empirical priors |
| Linear SVM | One-vs-rest primal squared hinge, C = 1, damped Newton solver in src/linear.py |
| RBF SVM | SVC, C = 1, gamma = scale |
| Bagged trees | 50 decision trees, full-size bootstrap samples, all features, seed 42, four workers |
| Corrected RBF | Reuse the same fitted RBF SVM after adjusting the incoming features |

The same fitted RBF classifier makes both predictions for each reading. Only its input changes. The [alignment code](src/drift.py) uses a variant of [CORAL](https://arxiv.org/abs/1612.01939). It maps the target toward the historical data. For each covariance matrix, decompose it as Q diag(d) Qᵀ and replace each eigenvalue by (max(d, 0) + 0.1) raised to the required power. The ridge term keeps near-zero eigenvalues from dominating the inverse.

1. Subtract the target mean and multiply by the regularized inverse square root of the target covariance.
2. Multiply by the regularized square root of the training covariance and add the training mean.
3. Move each target reading 25% of the way toward that aligned position. The partial step limits the shift when gas proportions differ.

This requires the whole incoming batch before prediction. It uses no target labels for alignment. The main comparison used fixed settings. The ridge and blend are fixed exploratory choices. The earlier uncorrected scores were already known before the correction was implemented. This makes the comparison exploratory.

### When were the labels available?

The UCI files contain labels. The loader checks that they are valid gas IDs. For each batch, `predict_batch` receives only the earlier labelled history and current features. It rejects missing or extra training batches. The caller attaches the current labels after all six methods and any diagnostic variants have returned. The scoring script reads the saved predictions. Each batch contributes one score per method to the reported mean.

A single pass through a script cannot restore a blind test. We had seen the uncorrected scores before developing alignment. We examined batch 9 errors before choosing that diagnostic and checked regularization afterwards. Reproduction runs check that the code produces the same answers. They provide no new test evidence.

For a prospective check, freeze the code and settings before receiving a new batch. Save predictions before obtaining its labels, then score once and report the result separately. All eight assigned batches have already been examined. A new batch would require instructor approval as supplementary evidence.

## Fixed-setting results and trade-offs

Each of the eight batches has equal weight. Macro F1 averages six class F1 scores, with zero assigned to an undefined score. Toluene is absent from batches 3–5. This convention can lower macro F1 even with high accuracy. The pooled matrices instead weight individual readings equally.

| Model | Mean accuracy | Mean macro F1 | Accuracy, batches 8–10 | Macro F1, batches 8–10 |
|---|---:|---:|---:|---:|
| Majority | 18.89% | 0.0525 | 14.49% | 0.0420 |
| LDA | 82.57% | 0.7678 | **80.03%** | **0.7999** |
| Linear SVM | 83.35% | **0.7688** | 79.15% | 0.7702 |
| RBF SVM | 83.20% | 0.7604 | 78.21% | 0.7661 |
| Bagged trees | 70.82% | 0.6246 | 65.00% | 0.6073 |
| Corrected RBF | **83.67%** | 0.7631 | 78.04% | 0.7681 |

Among fixed models, the corrected RBF had the highest mean accuracy. Linear SVM had the highest mean macro F1. LDA led both metrics over the final three batches. The small gaps do not establish a statistically reliable ranking. Published results that omit toluene are not directly comparable to this six-gas task.

### What changed on the final three batches?

| Batch | RBF accuracy | Corrected accuracy | Fixed | Newly wrong | Net correct |
|---|---:|---:|---:|---:|---:|
| [8](results/matrix_8.png) | 90.82% | 90.48% | 8 | 9 | −1 |
| [9](results/matrix_9.png) | 77.02% | 74.47% | 4 | 16 | −12 |
| [10](results/matrix_10.png) | 66.78% | 69.17% | 161 | 75 | +86 |

Batch 10 has 3,600 readings, compared with 294 and 470 in batches 8 and 9. This explains how the adjustment can add 73 correct predictions across those three batches while lowering their equally weighted mean accuracy.

![Batch 9 correct predictions by gas](results/batch9.png)

**Batch 9 explains the main failure.** Acetaldehyde fell from 74 to 58 correct out of 75. Eight readings shifted to ethylene and eight to toluene. Four fixes elsewhere left 12 fewer correct predictions. The original RBF also struggled with toluene, identifying zero of 101 readings. Alignment recovered just one.

A retrospective check separated the two adjustments. Out of 470 readings, the original classifier got 362 right, the mean shift alone 361, the covariance adjustment alone 342 and both together 350. For acetaldehyde those counts were 74, 74, 55 and 58. The covariance adjustment accounts for most of this loss. One possible explanation is that matching the overall distribution moved a particular gas across a decision boundary. The experiment does not identify a physical cause. This check was performed after inspecting errors and was not used to select settings.

## Checking the SVM settings on historical data

After the main experiment, a separate check used batch 1 for fitting and batch 2 for validation. Run `python src/validation.py` after extracting the dataset to regenerate [validation.csv](results/validation.csv). The script reads only those two batches. It compares C values of 0.1, 1 and 10 using six-class macro F1.

| Model | C = 0.1 | C = 1 | C = 10 |
|---|---:|---:|---:|
| Linear SVM | **0.7413** | 0.7255 | 0.6952 |
| RBF SVM | 0.5200 | **0.6358** | 0.5700 |

On this split, the linear model favoured stronger regularization while the RBF model favoured its original setting. Both SVMs in the original comparison used C = 1. This later check did not select the settings for that experiment or change its scores.

## Reproducing the run on Linux

The [manual workflow](.github/workflows/reproduce.yml) installs the pinned dependencies on a GitHub-hosted Ubuntu runner, checks the downloaded UCI archive against its SHA-256 digest and runs the Python scripts. It compares the regenerated metric tables with the Mac results to an absolute tolerance of 1e-10. It also regenerates all 48 inner validation trials, 24 outer scores and their confusion counts, then compares all four walk-forward tables with the archived Mac results. The runner keeps the raw data and row-level predictions out of Git.

### Replication evidence

The [full Ubuntu run](https://github.com/nandankavya/SMVDU_ML_2026_G02/actions/runs/53149878704) reproduced both experiments, including all four nested validation tables. The [workflow history](https://github.com/nandankavya/SMVDU_ML_2026_G02/actions/workflows/reproduce.yml) shows the commit and status of each run. Open the step **Reproduce nested tuning and compare historical and outer scores** to check the supplementary experiment. The older run below covers the original comparison only.

The [updated Ubuntu run](https://github.com/nandankavya/SMVDU_ML_2026_G02/actions/runs/53087777400) passed the score comparison for all six models and exactly matched the Linear SVM prediction sequences for all eight batches. The paper, figures and tables use these verified results.

The linear solver keeps the same one-vs-rest squared-hinge objective, unit intercept penalty and C. It uses a damped Newton step and stops only when the gradient norm is below 1e-7. It rejects predictions whose top-two score gap is too small relative to the residual bound. This checks optimization accuracy, not generalization. The workflow retains the 1e-10 score comparison and also checks all eight predicted label sequences against Mac SHA-256 digests in batch order in `results/linear.sha256`.

## Supplementary nested walk-forward validation

For each batch T, train on 1 through T−2 and validate on T−1. Choose C separately for each SVM from 0.1, 1 and 10 by six-class macro F1, breaking ties toward the smaller C. Fit the scaler again and retrain on 1 through T−1. The corrected RBF uses the same fitted RBF and changes only the input. All earlier fixed-setting results remain available. This retrospective experiment cannot create an unseen test set.

Run these commands from the repository root after data setup. The first took about 39 seconds on the Mac with single-threaded BLAS. The second takes a few seconds and also works with the published CSVs alone.

```sh
VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python src/walk_forward.py
python src/check_walk.py
```

Each cell shows accuracy (%) / macro F1. All averages batches 3–10 equally. Late averages batches 8–10.

| Batch | Linear C | RBF C | Linear | RBF | Aligned RBF |
|---|---:|---:|---:|---:|---:|
| 3 | 0.1 | 1 | 86.38/0.7163 | 88.27/0.7316 | 88.21/0.7309 |
| 4 | 1 | 10 | 72.67/0.6265 | 87.58/0.7515 | 85.71/0.7270 |
| 5 | 0.1 | 1 | 99.49/0.8277 | 96.95/0.8088 | 97.46/0.8120 |
| 6 | 0.1 | 1 | 78.22/0.6670 | 72.39/0.6315 | 74.61/0.6418 |
| 7 | 1 | 10 | 85.77/0.8674 | 87.71/0.8780 | 87.19/0.8742 |
| 8 | 1 | 10 | 90.82/0.8692 | 91.50/0.8999 | 88.44/0.8565 |
| 9 | 0.1 | 10 | 76.60/0.7553 | 77.23/0.7509 | 72.77/0.7067 |
| 10 | 0.1 | 10 | 75.97/0.7525 | 73.00/0.7283 | 73.36/0.7339 |
| All | -- | -- | 83.24/0.7602 | 84.33/0.7726 | 83.47/0.7604 |
| Late | -- | -- | 81.13/0.7924 | 80.58/0.7930 | 78.19/0.7657 |

Tuning raised raw RBF accuracy from 83.20% to 84.33% and macro F1 from 0.7604 to 0.7726. On batch 10, tuning alone added 224 correct predictions. Alignment added another 12. Across all eight batches, alignment lowered tuned RBF accuracy by 0.86 percentage points. The fixed-C gain therefore does not generalize to this tuning rule.

The first command writes [48 validation trials](results/walk_grid.csv), [24 outer scores](results/walk_scores.csv), [confusion counts](results/walk_counts.csv) and ignored local predictions. The second checks the splits, choices, counts and fixed-C matches, then builds the [per-batch comparison](results/walk_comparison.csv). Positive deltas favour tuning within each method.

### How to check a result by hand

For batch 10 there are 3,600 readings. The fixed RBF gets 2,404 right. After historical tuning the unadjusted RBF gets 2,628 right and the adjusted model gets 2,640 right. The first difference (224) measures the effect of changing C. The second (12) compares alignment at the same C. Sum the diagonal of the respective confusion matrices in [counts.csv](results/counts.csv) and [walk_counts.csv](results/walk_counts.csv) to reproduce these counts.

## File guide

- `src/` contains the seven commands above and `drift.py`, the shared transformation. Model definitions live together in `evaluate.py` so they use the same split.
- `data/` contains setup instructions. Git excludes the dataset. `notebooks/` is reserved for optional exploration. No notebook is required.
- `results/local/` holds the eight prediction files and the diagnostic predictions for batch 9. Git excludes these row-level files.
- [metrics.csv](results/metrics.csv) contains both metrics per batch and their means. [counts.csv](results/counts.csv) contains the confusion counts. [classes.csv](results/classes.csv) reports support, recall and the most common wrong label. Missing recall means no observations of that gas.
- [paired.csv](results/paired.csv) counts fixes, newly introduced errors and changes from one wrong answer to another. [ablation9.csv](results/ablation9.csv) gives correct counts for the four diagnostic variants. [changes9.csv](results/changes9.csv) lists transitions by gas ID.
- `results/matrix_3.png` through `matrix_10.png` show six classifiers per batch. Rows are actual gases, columns are predictions, and shading indicates the share within each row. [All batches](results/matrix_all.png) and [late batches](results/matrix_late.png) pool the counts. The remaining figures appear above.
- [Gas identification across ten sensor batches](paper/Gas-Drift-Practice.pdf) is the six-page AI-authored IEEE practice paper. It includes the PCA projection, model comparison, batch 9 confusion matrices and batch 10 error breakdown. Table IV reports the supplementary historical tuning results.

## Group record and disclosure

The roster identifies the three students assigned to Group 02. Kavya Nandan coordinated requests for model comparisons, reproducibility checks and the final review. The following responsibilities are proposed for independent review. Completion has not been confirmed.

| Member | Proposed review |
|---|---|
| Kavya Nandan | Coordinate the review, reproduce the run and reconcile the paper with the release |
| Harsh Kumar Singh | Check gas labels, missing values, historical splits and training-only scaling |
| Akshit Raj | Recompute late-batch errors and compare the matrices with the figures |

Codex generated the software, ran the experiments, interpreted the errors and wrote the documentation and paper. The roster does not establish authorship of the implementation or paper. The release named `final` archives this practice version.

## Sources and licensing

- Alexander Vergara (2012), [Gas Sensor Array Drift Dataset](https://doi.org/10.24432/C5RP6W), UCI Machine Learning Repository. The source data are licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The aggregate tables and plots derive from standardized measurements and model predictions.
- Baochen Sun, Jiashi Feng and Kate Saenko (2016), [Correlation Alignment for Unsupervised Domain Adaptation](https://arxiv.org/abs/1612.01939). This is the background for the alignment method.
- No separate software licence has been granted for the code. The dataset licence applies to the data only.

### Paper references

- [Gas Sensor Array Drift Dataset](https://doi.org/10.24432/C5RP6W)
- [Chemical gas sensor drift compensation using classifier ensembles](https://doi.org/10.1016/j.snb.2012.01.074)
- [Using context to adapt to sensor drift](https://arxiv.org/abs/2003.07292v3)
- [Correlation alignment for unsupervised domain adaptation](https://arxiv.org/abs/1612.01939)
- [Deep CORAL: Correlation alignment for deep domain adaptation](https://arxiv.org/abs/1607.01719)
- [Principal component analysis: A review and recent developments](https://doi.org/10.1098/rsta.2015.0202)
- [The use of multiple measurements in taxonomic problems](https://doi.org/10.1111/j.1469-1809.1936.tb02137.x)
- [Support-vector networks](https://doi.org/10.1007/BF00994018)
- [Bagging predictors](https://doi.org/10.1007/BF00058655)
- [Scikit-learn: Machine learning in Python](https://jmlr.org/papers/v12/pedregosa11a.html)
