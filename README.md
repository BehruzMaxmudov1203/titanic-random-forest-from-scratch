# Titanic Survival Prediction: Random Forest From Scratch

A decision tree and a random forest implemented from scratch with NumPy, trained to predict
passenger survival on a 1,309-row Titanic dataset without post-outcome leakage.
On a held-out test split of 262 passengers the forest reaches **0.7595 accuracy**
(majority-class baseline: 0.5916); 5-fold cross-validation on the training split gives
**0.8185 ± 0.0173**.

[![tests](https://github.com/BehruzMaxmudov1203/titanic-random-forest-from-scratch/actions/workflows/tests.yml/badge.svg)](https://github.com/BehruzMaxmudov1203/titanic-random-forest-from-scratch/actions/workflows/tests.yml)

---

## Results

Every number below is written by `python main.py` to
[`outputs/metrics.json`](outputs/metrics.json); the third column names the key.
A test (`tests/test_reported_metrics.py`) fails if this table and the file disagree.

| Metric | Value | Key in `outputs/metrics.json` |
|---|---|---|
| Test accuracy (262 rows) | 0.7595 | `test.accuracy` |
| Test precision (survived = 1) | 0.7245 | `test.precision` |
| Test recall (survived = 1) | 0.6636 | `test.recall` |
| Test F1 (survived = 1) | 0.6927 | `test.f1` |
| Out-of-bag accuracy (training split) | 0.8300 | `oob_accuracy` |
| 5-fold CV accuracy, mean (training split) | 0.8185 | `cross_validation.accuracy_mean` |
| 5-fold CV accuracy, standard deviation | 0.0173 | `cross_validation.accuracy_std` |
| Majority-class baseline, test accuracy | 0.5916 | `baseline.test_accuracy` |

Confusion matrix on the test split (`test.confusion_matrix`; rows = actual, columns = predicted):

```text
               Predicted 0   Predicted 1
Actual 0           128            27
Actual 1            36            71
```

The test accuracy is lower than the cross-validation mean and the out-of-bag accuracy.
With 262 test rows a single split is a noisy estimate: the binomial standard error of an
accuracy near 0.76 on 262 rows is about 0.026. The cross-validation and out-of-bag
estimates use the 1,047 training rows and complement the single test score.

![Feature Importance](outputs/plots/feature_importance.png)

---

## Leakage note

The first version of this project produced a test accuracy of **0.9237** (printed by
`python main.py`). That number was inflated by target leakage:

- **Post-outcome columns.** `boat` (lifeboat number) and `body` (body identification number)
  were recorded *after* survival was known, yet both were used as model features. `boat` was
  the most important feature (importance 0.4737). The previous README stated that these
  columns were excluded; the code did not exclude them.
- **Preprocessing before the split.** Imputation, categorical encoding and scaling were fitted
  on all 1,309 rows before the train/test split, so test-set statistics reached training.

What was changed:

1. `boat` and `body` are listed in `LEAKAGE_COLUMNS` (`src/preprocessing/preprocessor.py`) and
   can never become features; a test asserts that neither appears in the feature list.
2. The raw rows are split first. `DataPreprocessor.fit()` learns imputation values, category
   codes and scaler parameters from the training rows only, and `transform()` applies them to
   the test rows and to new passengers.
3. The split keeps exactly the same 262 test rows as the original code, so the numbers below
   are directly comparable.

| | Original code (commit `671a3f4`) | After removing `boat`/`body` (commit `547d163`) | This revision |
|---|---|---|---|
| `boat`, `body` used as features | yes | no | no |
| Preprocessing fitted on | all 1,309 rows | all 1,309 rows | 1,047 training rows |
| Test accuracy (same 262 rows) | 0.9237 | 0.7634 | 0.7595 |
| Out-of-bag accuracy | 0.9370 | 0.8309 | 0.8300 |
| Most important feature | `boat` (0.4737) | `sex` (0.2374) | `Title` (0.2659) |

The first two columns are the output of `python main.py` at the named commits. Fitting the
preprocessing on the training rows alone left the results unchanged (commit `20789a1` prints
the same 0.7634 and 0.8309): the training rows give the same fill values as all rows (age
28.0, fare 14.4542, port S) and the same category codes, and tree splits depend only on the
order of feature values, so scaling has no effect. The small
change in the last column comes from the corrected random-number handling (every tree now has
its own generator), which builds a different, equally valid forest.

---

## Quick start

```bash
git clone https://github.com/BehruzMaxmudov1203/titanic-random-forest-from-scratch.git
cd titanic-random-forest-from-scratch
python -m venv venv                 # Python 3.11 or 3.12, the versions in the CI workflow
source venv/bin/activate
pip install -r requirements.txt

python main.py                      # train, evaluate, write outputs/
python main.py --help               # --csv, --output-dir, --n-estimators, --cv-folds, --log-level
```

Run the tests (the `slow` marker covers the forest-level comparison with scikit-learn and the
reproduction of `outputs/metrics.json`):

```bash
pip install -r requirements-dev.txt
ruff check .
pytest                              # everything, as the CI workflow runs it
pytest -m "not slow"                # quick local run
```

---

## Evaluation protocol

1. **Data:** `data/titanic.csv`, 1,309 passengers (`dataset.n_rows`); 809 did not survive and
   500 survived. A trailing row of empty fields is skipped; no row has a missing target.
2. **Split:** random 80/20 split with seed 42, made **before** any preprocessing: 1,047
   training and 262 test rows. It reproduces the rows of the original code and is not
   stratified (test split: 155 / 107, `split.test_class_counts`).
3. **Preprocessing:** fitted on the training rows only and applied unchanged to the test rows.
4. **Model:** fixed hyperparameters (see *Configuration*). They are not tuned against the
   test set.
5. **Validation:** 5-fold stratified cross-validation on the training split. The preprocessor
   is refitted inside every fold. The forest also reports its out-of-bag accuracy.
6. **Baseline:** always predict the majority class of the training split (did not survive).
7. **Reporting:** the test split is not used for tuning or model selection. An intermediate
   version of this revision used a different split; the original test rows were restored so
   that the before/after numbers are comparable. All numbers are stored in
   `outputs/metrics.json`.

---

## Data and features

| Column | Description | Used as feature |
|---|---|---|
| `pclass` | Passenger class | yes |
| `survived` | Target (0 = did not survive, 1 = survived) | target |
| `name` | Passenger name | no (only to derive `Title`) |
| `sex` | Passenger sex | yes |
| `age` | Age in years | yes |
| `sibsp` | Siblings/spouses aboard | yes |
| `parch` | Parents/children aboard | yes |
| `ticket` | Ticket number | no (identifier) |
| `fare` | Ticket fare | yes |
| `cabin` | Cabin | no (identifier, 77% missing) |
| `embarked` | Port of embarkation | yes |
| `boat` | Lifeboat number | **no: recorded after the outcome (leakage)** |
| `body` | Body identification number | **no: recorded after the outcome (leakage)** |
| `home.dest` | Home/destination | no (identifier) |

Engineered features (`DataPreprocessor.feature_engineering`):

| Feature | Definition |
|---|---|
| `FamilySize` | `sibsp + parch + 1` |
| `IsAlone` | 1 if `sibsp == 0` and `parch == 0`, else 0 |
| `FarePerPerson` | `fare / FamilySize` |
| `Title` | `Mr`, `Mrs`, `Miss`, `Master` or `Other`, parsed from `name` |
| `AgeGroup` | 0 = child (< 12), 1 = teen (12–17), 2 = adult (18–59), 3 = senior (60+) |

Preprocessing (all statistics come from the training rows):

- **Missing values:** median for numeric columns (`age`, `fare`), most frequent value for
  categorical columns (`embarked`).
- **Categorical encoding:** integer codes in sorted category order (`sex`, `embarked`);
  categories not seen during fitting become -1. No one-hot encoding is used.
- **Scaling:** standardisation (mean 0, standard deviation 1). Tree splits do not depend on
  scaling; it is kept so that the exported `outputs/titanic_*_processed.csv` files are
  standardised.

---

## How the models work

### Decision tree (`src/models/decision_tree.py`)

- Classification uses Gini impurity `1 - Σ p_i²` (or entropy with `criterion="entropy"`);
  regression uses variance.
- Every observed feature value is a candidate threshold; a sample goes left when
  `x[feature] <= threshold`. The split with the largest impurity decrease is chosen.
- For each feature the samples are sorted once and the impurities of all thresholds come from
  cumulative class counts. Tests check that this gives exactly the same trees as scoring each
  threshold separately.
- Growth stops at `max_depth`, below `min_samples_split`, when a child would have fewer than
  `min_samples_leaf` samples, or when the node is pure.

### Random forest (`src/models/random_forest.py`)

```text
                Training Data
                      │
        ┌─────────────┼─────────────┐
        ↓             ↓             ↓
    Bootstrap 1   Bootstrap 2   Bootstrap N
        │             │             │
        ↓             ↓             ↓
      Tree 1        Tree 2       Tree N
        │             │             │
        └─────────────┼─────────────┘
                      ↓
              Majority Voting
                      ↓
                 Final Class
```

- **Bootstrap sampling:** each tree is trained on rows drawn with replacement.
- **Random feature selection:** each split considers `max_features` randomly chosen features.
- **Majority vote:** the predicted class is the one most trees vote for (ties go to the
  smaller label); `predict_proba` averages the trees' leaf class frequencies.
- **Out-of-bag accuracy:** every training row is scored only by the trees that did not see it.
- **Reproducibility:** `fit()` creates `numpy.random.default_rng(random_state)` and gives each
  tree its own child generator, so the same seed gives the same forest and the global numpy
  random state is never touched.

### Configuration

Defined in `RANDOM_FOREST_PARAMS` (`src/pipeline.py`) and recorded under `model.params` in
`outputs/metrics.json`:

```text
n_estimators      = 100       # CLI: --n-estimators
max_depth         = 8
min_samples_split = 5
min_samples_leaf  = 2
max_features      = "sqrt"
criterion         = "gini"
random_state      = 42
```

### Feature importance

The plot shows **mean decrease in Gini impurity** (impurity decrease of every split, weighted
by the samples reaching it, normalised per tree and averaged over the trees). It is computed
on the training data and tends to favour features with many distinct values (such as `fare`
and `age`); it is not a permutation importance.

---

## Verification

The test suite (`tests/`) checks the points below. The GitHub Actions workflow
(`.github/workflows/tests.yml`) is configured to run it on Python 3.11 and 3.12.

- **Leakage:** `boat` and `body` never reach the model; preprocessing statistics equal those of
  the training rows; corrupting test rows does not change the fitted preprocessor.
- **Parity with scikit-learn:** a single tree (no bootstrap, all features) chooses the same
  root feature and impurity decrease as `DecisionTreeClassifier` and reproduces its training
  predictions; the forest's 5-fold accuracy on breast cancer and wine is within 0.03 of
  `RandomForestClassifier`.
- **Reproducibility:** two forests with the same seed are identical; the pipeline is
  deterministic.
- **Contracts:** invalid parameters, NaN inputs, wrong shapes and `predict` before `fit` raise
  clear errors; `predict_proba` has one column per class even when a bootstrap sample misses a
  class.
- **Smoke tests:** the pipeline and the CLI run end to end on the real and on a synthetic CSV.

---

## Project structure

```text
titanic-random-forest-from-scratch/
├── .github/
│   ├── dependabot.yml
│   └── workflows/tests.yml
├── data/
│   └── titanic.csv
├── outputs/
│   ├── metrics.json                      # every reported number
│   └── plots/
│       ├── class_distribution.png
│       ├── confusion_matrix.png
│       ├── feature_importance.png
│       └── prediction_distribution.png
├── src/
│   ├── evaluation.py                     # accuracy, precision/recall/F1, stratified K-fold
│   ├── pipeline.py                       # split → preprocess → train → evaluate → save
│   ├── io/csv_io.py
│   ├── models/
│   │   ├── _validation.py
│   │   ├── decision_tree.py
│   │   └── random_forest.py
│   ├── preprocessing/preprocessor.py     # DataPreprocessor (fit/transform)
│   └── visualization/plots.py
├── tests/
├── main.py                               # command-line entry point
├── pyproject.toml                        # ruff and pytest configuration
├── requirements.txt
├── requirements-dev.txt
├── .pre-commit-config.yaml
└── README.md
```

`python main.py` also writes `outputs/titanic_train_processed.csv` and
`outputs/titanic_test_processed.csv`; they are not tracked in Git.

---

## Limitations

- The implementation is educational. It runs on NumPy with Python loops over tree nodes and is
  much slower than scikit-learn; it is not meant to replace optimised libraries.
- The test score comes from a single 262-row split; see the cross-validation estimate for its
  variability.
- The split is not grouped by ticket: 116 of the 262 test passengers share a ticket number with
  a training passenger (families and travel groups), so the test score may be somewhat
  optimistic.
- Hyperparameters are fixed and were not tuned; no hyperparameter search is part of the
  pipeline.
- Feature engineering and the identifier/leakage column lists are specific to this dataset.
- Integer encoding gives `embarked` an arbitrary order. Trees can still separate the ports,
  but this encoding is not suitable for linear models.
- Impurity-based feature importance is biased towards features with many distinct values.

---

## Data and licence

The source and licence of `data/titanic.csv` are not recorded in this repository. Its columns
and row count match the widely distributed `titanic3` passenger list.

---

## Authorship and AI assistance

The December 2026 revision (leakage fix, train-only preprocessing, reproducible random forest, metrics file, tests and CI) was implemented with an AI coding assistant (Claude); the commits carry a `Co-Authored-By` trailer.
