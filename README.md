# Early Sepsis Prediction from ICU Data

This project was developed as part of the Coreway master's thesis
take-home challenge. It investigates whether routinely collected ICU
measurements from the first 12 hours can predict a positive sepsis
label during the following 12 hours.

The main focus is temporal leakage prevention, reproducible patient-level
evaluation, class imbalance, missing clinical measurements, and
generalization across hospitals.

**Full report:** [Markdown](REPORT.md) | [PDF](REPORT.pdf)

Repository: https://github.com/sadasivannairveena-maker/early-sepsis-prediction

## 1. Dataset

The experiments use the publicly available PhysioNet/Computing in
Cardiology Challenge 2019 dataset.

- Set A: 20,336 patient records
- Set B: 20,000 patient records
- Set A is used for model development and internal testing.
- Set B is reserved for independent external validation.

Dataset source:
https://physionet.org/content/challenge-2019/1.0.0/

Raw data and patient-level derived datasets are not included in
this repository.

## 2. Prediction task

| Component | Definition |
|---|---|
| Observation window | ICU hours 1–12 |
| Prediction time | End of ICU hour 12 |
| Outcome window | ICU hours 13–24 |
| Positive outcome | At least one positive SepsisLabel in hours 13–24 |
| Minimum record count | 24 hourly records |
| Early positive exclusion | Any observed positive label in hours 1–12 |

Windows are defined using the actual ICULOS values rather than
row positions.

Patients must have at least one recorded observation-window hour
and complete outcome-window coverage. Patients with partially
observed input windows are retained, with coverage represented
explicitly in the feature vector.

The supplied SepsisLabel already incorporates an early-warning
shift relative to clinical sepsis onset. No additional label shift
is applied.

## 3. Cohort characteristics

| Characteristic | Set A | Set B |
|---|---:|---:|
| Original patients | 20,336 | 20,000 |
| Eligible patients | 15,811 | 14,818 |
| Positive outcomes | 175 | 88 |
| Outcome prevalence | 1.11% | 0.59% |

Set A is divided into a stratified development set of 12,648
patients and an independent internal test set of 3,163 patients.

Five-fold stratified cross-validation is performed exclusively
within the development set (140 positives). The internal test set
contains 35 positives. Set B is kept separate to evaluate transportability
rather than increase the development sample.

## 4. Feature engineering

Each patient is represented by 313 candidate features derived
exclusively from ICU hours 1–12.

For each of the 34 time-varying measurements, the following
summaries are calculated:

- Last observed value
- Mean, minimum and maximum
- Standard deviation
- Temporal slope
- Measurement count
- Missing fraction relative to the expected 12-hour window
- Time since the last measurement

Static patient characteristics and observation-window coverage
features are also included.

Missing measurements are retained as missing values during
feature extraction. Model-specific preprocessing is fitted
within the training data.

Measurement frequency and missingness may contain information
about clinical monitoring and test-ordering behavior. However,
these patterns may differ substantially across hospitals.

## 5. Temporal leakage prevention

The feature extraction function explicitly restricts input data
to the observation window and does not use SepsisLabel.

Automated tests verify that:

- Modifying future measurements does not change features.
- Deleting future rows does not change features.
- SepsisLabel is not used during feature extraction.
- Actual ICULOS values determine the observation window.
- Missing measurements are handled correctly.

Additional leakage checks are performed using real patient records
from both hospitals.

Preprocessing, feature filtering and model fitting are performed
within the relevant training folds.

## 6. Models and model selection

The following approaches are investigated:

- Dummy classifier using the training outcome prevalence
- Logistic regression using a small clinical feature set
- Logistic regression using the full engineered feature set
- Histogram-based gradient boosting
- Class-weighted and unweighted variants
- More strongly regularized model configurations

The primary model is an unweighted, strongly regularized logistic
regression with median imputation, missingness indicators,
standardization and L2 regularization.

The regularization parameter is C = 0.001.

Model selection is based on development cross-validation,
prioritizing average precision and considering overfitting. The selected
logistic model and regularized boosting had similar mean validation ROC-AUC
(0.7092 and 0.7091), but logistic regression had higher mean AP
(0.0433 versus 0.0406), lower AP variability (SD 0.0105 versus 0.0222),
and a smaller train–validation ROC-AUC gap (0.0846 versus 0.1814).
These descriptive comparisons do not establish statistical superiority.

Probability calibration and operating-threshold selection are
performed using development data. The original probabilities
are retained because sigmoid calibration does not improve the
development log loss.

## 7. Results

### Internal and external discrimination

PR-AUC is reported using average precision.

| Model | Set A ROC-AUC | Set A PR-AUC | Set B ROC-AUC | Set B PR-AUC |
|---|---:|---:|---:|---:|
| Dummy classifier | 0.5000 | 0.0111 | 0.5000 | 0.0059 |
| Clinical logistic regression | 0.6389 | 0.0273 | 0.5650 | 0.0101 |
| Regularized logistic regression | 0.7371 | 0.0612 | 0.5794 | 0.0079 |
| Regularized gradient boosting | 0.6919 | 0.0256 | 0.6545 | 0.0114 |

The primary model achieves an internal ROC-AUC of 0.7371
and an average precision of 0.0612, approximately 5.5 times
the internal outcome prevalence.

Its internal ROC-AUC has a stratified bootstrap 95% confidence
interval of approximately 0.650–0.818.

The paired stratified bootstrap comparison against clinical logistic
regression gives an internal ROC-AUC difference of 0.0982 (95% CI
−0.0229 to 0.2137) and an AP difference of 0.0339 (95% CI −0.0050
to 0.1141). Both intervals include zero; the higher point estimates
do not establish superiority.

External validation reveals a substantial reduction in discrimination
and weaker calibration. Primary-model AP lift falls from 5.53× to
1.34× relative to each cohort’s prevalence; this normalization does not
make AP prevalence-invariant. On Set B, regularized boosting has higher
ROC-AUC and AP than the primary model, and clinical logistic regression
also has higher AP. The original model selection is retained.

![Internal and external performance](results/figures/internal_external_roc_pr.png)

### Operating-point evaluation

The classification threshold is selected using development
out-of-fold predictions, targeting at least 80% sensitivity.

The same threshold is subsequently applied to both test datasets.

| Metric | Set A test | Set B external |
|---|---:|---:|
| Sensitivity | 82.86% | 35.23% |
| Specificity | 49.65% | 72.19% |
| Precision | 1.81% | 0.75% |
| Alert rate | 50.71% | 27.85% |
| True positives | 29 | 31 |
| False positives | 1,575 | 4,096 |

Despite useful internal discrimination, the low precision and
high alert burden limit practical clinical usefulness.

### External validation

Set B is evaluated using frozen models trained on Set A.

No external refitting, recalibration, threshold adjustment or
model reselection is performed.

The results demonstrate that internal discrimination alone
does not establish cross-hospital generalizability.

![Cross-hospital missingness](results/figures/hospital_missingness_comparison.png)

### Exploratory measurement-process ablation

After examining external results, a sensitivity analysis removed 104
explicit measurement-process features and disabled imputation missingness
indicators, retaining 209 candidate features and the same C = 0.001.

| Metric | Set A full | Set A reduced | Set B full | Set B reduced |
|---|---:|---:|---:|---:|
| ROC-AUC | 0.7371 | 0.6939 | 0.5794 | 0.6441 |
| AP lift | 5.53× | 5.37× | 1.34× | 1.52× |

The reduced representation improves external ranking point estimates
but worsens Brier score and log loss in both cohorts. This is consistent
with hospital-specific measurement patterns, not proof of causation.
Remaining features can still indirectly encode measurement patterns.
The analysis is post-hoc, has no paired uncertainty intervals for the
ablation differences, and does not change the primary model.

![Measurement-process ablation](results/figures/measurement_process_ablation.png)

## 8. Limitations

- The requirement for at least 24 hourly records introduces
  selection based on future record availability.
- All observed early-positive patients in both raw datasets
  have fewer than 24 records and are excluded by this requirement.
- Partially observed input windows may conceal earlier positive
  labels.
- Patients developing sepsis after the outcome window are treated
  as negative for this specific prediction task.
- The number of positive outcomes is small, resulting in
  considerable statistical uncertainty.
- Missingness and measurement frequency may reflect
  hospital-specific clinical workflows.
- Correlated engineered features limit interpretation of
  individual logistic regression coefficients.
- Retrospective performance does not establish prospective
  clinical effectiveness.

This project is a research exercise and is not intended for
clinical deployment.

## 9. Repository structure

    early-sepsis-prediction/
    ├── README.md
    ├── REPORT.md
    ├── REPORT.pdf
    ├── requirements.txt
    ├── .gitignore
    ├── notebooks/
    │   └── 01_early_sepsis_prediction.ipynb
    ├── src/
    │   ├── features.py
    │   └── preprocessing.py
    ├── tests/
    │   └── test_features.py
    └── results/
    │   ├── figures/
    │   ├── tables/
    │   ├── experiment_metadata.json
    │   ├── final_configuration.json
        └── headline_results.json

Raw datasets, patient-level predictions, processed feature
matrices and fitted model files are excluded from version control.

## 10. Reproducing the experiments

The original experiments were conducted using Python 3.13.18
on Linux. Package versions are recorded in requirements.txt.

### Clone the repository

```bash
git clone https://github.com/sadasivannairveena-maker/early-sepsis-prediction.git
cd early-sepsis-prediction
```

### Create a virtual environment

```bash
python -m venv .venv
source .venv/bin/activate
```

On Windows PowerShell, activate the environment using:

```powershell
.venv\Scripts\Activate.ps1
```

### Install dependencies

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install jupyter awscli
```

### Run automated tests

From the repository root:

```bash
python -m pytest tests -v
```

### Run the complete analysis

```bash
python -m jupyter notebook notebooks/01_early_sepsis_prediction.ipynb
```

Execute the notebook cells sequentially.

The notebook downloads the public datasets using unsigned
AWS S3 requests, constructs the cohorts, generates features,
trains the models and evaluates internal and external performance.

Internet access and sufficient local disk space are required.

The random seed is fixed at 42. Minor numerical differences may
occur across operating systems and numerical library versions.

### Reproducibility verification

The original analysis notebook (before the additional sensitivity
analyses) was executed from an isolated project
directory without previously generated datasets, features,
models or experimental results.

- Full execution completed in approximately 41 minutes.
- All 14 headline metrics were reproduced exactly.
- Patient counts, classification threshold and confusion
  matrix counts matched the original experiment.
- All five automated feature extraction tests passed.
- Dependency installation and automated tests were also
  verified in a fresh virtual environment.

The additional paired bootstrap and ablation analyses were executed
separately in the working environment, including verification against
saved original predictions. They have been integrated into the portable
notebook, but a full clean execution of this revised version has not
yet been verified.

Execution times may vary depending on hardware and network
conditions.

## 11. Report

The complete methodological discussion, experimental findings,
uncertainty analysis and interpretation are provided in
[REPORT.md](REPORT.md) and [REPORT.pdf](REPORT.pdf).

Aggregate experimental results are available in
[results/tables](results/tables), with visualizations in
[results/figures](results/figures).

## 12. References

Reyna MA et al. Early Prediction of Sepsis From Clinical Data:
The PhysioNet/Computing in Cardiology Challenge 2019.
Critical Care Medicine, 2020; 48(2): 210–217.

https://doi.org/10.1097/CCM.0000000000004145

## 13. AI assistance

ChatGPT was used to assist with debugging,
methodological discussion and documentation during the project.
Examples include using actual ICULOS rather than row positions to
define windows, and evaluating class weighting rather than assuming
it improves performance. The final unweighted model was selected
using development results.
