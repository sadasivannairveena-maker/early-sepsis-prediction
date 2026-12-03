# Early Sepsis Prediction from ICU Data

Repository: https://github.com/sadasivannairveena-maker/early-sepsis-prediction

# Prediction task

The aim is to predict an upcoming sepsis warning at ICU hour 12, using
only information from hours 1–12. I used the PhysioNet/Computing in
Cardiology Challenge 2019 dataset [1, 2]. The target is
$$y_i=\mathbb{1}\{\exists\,t\in\{13,\ldots,24\}:\mathrm{SepsisLabel}_{i,t}=1\}.$$
The label has already been shifted six hours before clinical onset, so
no additional shift is needed. If the label first becomes positive
during the outcome window, clinical onset is approximately 7–18 hours
after the prediction. Negative patients may still develop sepsis later.
This is a fixed-horizon warning task, not a prediction of whether a
patient will ever develop sepsis.

# Part 1: Understanding and representing EHR histories

## Cohort construction

Set A contains 20,336 patient files with hourly measurements. I first
checked record counts, ICU hour alignment, duplicate hours, label
validity and window coverage. In 7,497 files, the recorded hours started
after ICU hour 1. I used the actual `ICULOS` values rather than row
positions, since taking the first 12 rows could include information
after hour 12.

I required at least 24 records, valid binary labels, unique ICU hours,
at least one observation hour, complete coverage of hours 13–24 and no
observed positive label during hours 1–12. The additional coverage
checks ensure that the target can be determined and some predictors are
available.

| Eligibility step              | Patients | Positives |
|:------------------------------|---------:|----------:|
| Original dataset              |   20,336 |       541 |
| At least 24 records           |   15,837 |       175 |
| Valid labels and unique hours |   15,837 |       175 |
| At least one observation hour |   15,811 |       175 |
| Complete outcome window       |   15,811 |       175 |
| No observed early positive    |   15,811 |       175 |

Set A cohort flow. Positives before final eligibility are observed
outcome-window positives, not necessarily fully ascertained targets.

All 574 patients with an observed early positive label had fewer than 24
records. Consequently, the early-positive exclusion removed no
additional patients after the minimum-record filter. I reconstructed the
cohort independently from the raw files and obtained identical
identifiers and targets. The reason for this recording pattern remains
unknown. The 541 patients had an observed positive label in hours 13–24,
whereas the 574 had an observed positive label in hours 1–12; these are
different window definitions and need not be mutually exclusive.

I retained 5,637 patients with incomplete observation windows. Requiring
all 12 observation hours would leave 10,174 patients and 136 positives.
Retaining incomplete histories reflects a common problem in EHR data,
but assumes that no observed early positive is sufficient for
eligibility; the label during unrecorded hours remains unknown. I
examined this decision in a later subgroup analysis.

These data are difficult because measurements are irregularly available
even on an hourly grid. Missingness is extensive and potentially
informative because clinicians decide which tests to order. The selected
cohort has only about 1% positive patients, making performance estimates
uncertain. Eligibility also depends on future record availability, which
is not known at prediction time.

## Exploratory analysis

The final cohort contains 175 positives and 15,636 negatives (1.11%
prevalence). Accuracy would be misleading: predicting everyone as
negative would achieve approximately 98.9% accuracy. Measurement
availability also varies considerably. Heart rate is missing in 9.75% of
recorded observation rows, whereas lactate is missing in 94.21%.
Nevertheless, around 30% of patients have at least one lactate
measurement. End-tidal CO$_2$ is entirely missing in Set A.

![Mean measurement counts per patient during hours 1–12 and percentage of patients never measured, for each dynamic variable in Set A.](results/figures/measurement_frequency.png)

*Mean measurement counts per patient during hours 1–12 and percentage of patients never measured, for each dynamic variable in Set A.*

Laboratory tests are often ordered in response to clinical concerns.
Whether a test was ordered may therefore carry information beyond its
measured value. However, the same pattern may reflect local clinical
workflows rather than physiology, which could affect transfer to other
hospitals.

## Patient representation

I used a fixed-length representation because the histories are short and
irregularly measured. For each of 34 physiological and laboratory
variables, I calculated nine features:

| Feature              | Definition                                                       |
|:---------------------|:-----------------------------------------------------------------|
| Last, mean, min, max | Summary of available values                                      |
| Standard deviation   | Sample variability; undefined with fewer than two values         |
| Slope                | Linear trend against actual ICU hours; requires two measurements |
| Count                | Number of available measurements                                 |
| Missing fraction     | $1-\mathrm{count}/12$                                            |
| Recency              | $12-$ hour of last available measurement                         |

Features calculated within hours 1–12.

I also included the last available values of Age, Gender, Unit1, Unit2
and HospAdmTime, and two coverage features (number of observation rows
and first observed hour). This gives $34\times9+5+2=313$ candidate
features. Undefined statistics remain missing until model preprocessing.
No interpolation or arbitrary replacement is performed during feature
extraction.

## Temporal leakage checks

The feature extraction function restricts records to ICU hours 1–12
before computing features and does not use SepsisLabel. Five automated
unit tests passed, covering future-value modification, future-record
deletion, label removal, ICU hour alignment and missing measurements.
Additional checks on 100 real patients from each hospital passed; the
Set B sample included all 88 positive patients. These checks support the
temporal validity of feature extraction, but do not remove the
future-dependent cohort selection discussed in Part 3.

# Part 2: Clinical outcome prediction

## Validation and models

I split Set A at the patient level into a stratified 80% development set
(12,648 patients, 140 positives) and 20% held-out test set (3,163
patients, 35 positives), using random seed 42. Stratified five-fold
cross-validation within development data provided 28 positives per
validation fold. Preprocessing was fitted within each training fold, and
the test set was reserved for final evaluation.

The dummy classifier predicts the training prevalence. The clinical
baseline is logistic regression using age and the last available heart
rate, respiratory rate, temperature, mean arterial pressure, oxygen
saturation and white blood cell count. These provide a simple
physiological reference rather than a validated clinical score. Median
imputation and standardization are fitted on training data.

I compared full-feature logistic regression and histogram-based gradient
boosting. The final logistic model uses a training-fitted
non-informative feature filter, median imputation with missingness
indicators, standardization and L2 regularization ($C=0.001$). The
fitted filter retained 304 features; adding 233 indicators produced 537
inputs. Gradient boosting handles missing values natively. The final
constrained boosting model uses 100 iterations, learning rate 0.05,
maximum depth 2, four maximum leaf nodes, minimum leaf size 200 and L2
regularization 20.

## Class imbalance and model selection

I initially compared balanced and unweighted models. Class weighting did
not consistently improve validation discrimination and substantially
worsened probability error. Initial boosting models also showed large
training–validation gaps. I therefore tested stronger regularization and
shallower trees rather than conducting a large hyperparameter search. I
did not use synthetic oversampling.

| Model                         |    ROC-AUC |         AP |
|:------------------------------|-----------:|-----------:|
| Dummy                         |     0.5000 |     0.0111 |
| Clinical logistic, balanced   |     0.5986 |     0.0214 |
| Clinical logistic, unweighted |     0.5970 |     0.0211 |
| Boosting, balanced            |     0.6605 |     0.0222 |
| Boosting, unweighted          |     0.7020 |     0.0332 |
| Shallow boosting              |     0.7027 |     0.0369 |
| Regularized boosting          |     0.7091 |     0.0406 |
| Regularized logistic          | **0.7092** | **0.0433** |

Mean five-fold development cross-validation results. AP denotes average
precision.

I selected regularized logistic regression based primarily on mean
validation AP and its smaller training–validation gap. The difference
from regularized boosting is small and does not establish statistical
superiority. The logistic model also had lower fold-to-fold AP
variability (0.0105 versus 0.0222) and a smaller ROC-AUC
training–validation gap (0.0846 versus 0.1814). With few positives, I
preferred the simpler, strongly regularized model and retained boosting
as a secondary comparison.

## Calibration and threshold selection

Using development out-of-fold predictions, I compared raw probabilities
with sigmoid calibration fitted inside the training folds. Log loss was
0.057781 without calibration and 0.057836 with calibration, so I
retained the raw probabilities. I selected a threshold of 0.008453 by
maximizing precision among thresholds achieving at least 80% development
sensitivity. This is an illustrative operating point, not a clinically
validated threshold.

## Internal test results

| Model                |    ROC-AUC |         AP | Brier score |
|:---------------------|-----------:|-----------:|------------:|
| Dummy                |     0.5000 |     0.0111 |    0.010943 |
| Clinical logistic    |     0.6389 |     0.0273 |    0.010909 |
| Regularized logistic | **0.7371** | **0.0612** |    0.010767 |
| Regularized boosting |     0.6919 |     0.0256 |    0.010888 |

Held-out Set A performance. PR-AUC is reported as average precision.

![ROC and precision–recall curves on the internal test set (Set A). The dummy is represented by reference lines; the precision axis is restricted to 0–0.15 for readability.](results/figures/test_roc_pr_curves.png)

*ROC and precision–recall curves on the internal test set (Set A). The dummy is represented by reference lines; the precision axis is restricted to 0–0.15 for readability.*

The primary model has higher point estimates than the clinical baseline
in this test sample, but superiority is uncertain. Its AP is about 5.5
times the test prevalence, but absolute precision remains low. Using
2,000 stratified patient-level bootstrap samples, the 95% intervals are
0.650–0.818 for ROC-AUC and 0.030–0.144 for AP. These intervals are
conditional on the fitted model and fixed class counts; they do not
capture training or hospital-level variability. A paired stratified
bootstrap (2,000 resamples of the same patients for both models) gave a
ROC-AUC difference of 0.0982 (95% CI: $-0.0229$ to 0.2137) and an AP
difference of 0.0339 (95% CI: $-0.0050$ to 0.1141). Both intervals
include zero.

The average predicted risk (1.105%) is close to observed prevalence
(1.107%), but this does not establish individual calibration. Brier
skill relative to a constant predictor using observed test prevalence is
only 0.0161. At the selected threshold, 29 of 35 positive patients are
detected, with 1,575 false alerts. This is about 54 false alerts per
true positive. The predictions are therefore not sufficiently reliable
for clinical use.

The larger standardized logistic coefficients include respiratory rate,
temperature, AST trends, ICU unit indicators and missingness-related
features. These are associations, not causal effects; correlated
features and regularization complicate interpretation.

# Additional analysis: External validation

## Protocol and cohort differences

I kept Set B independent rather than pooling it with Set A. Although
pooling would increase the number of positive training examples, an
independent hospital provides a more informative assessment of
transferability. I applied the same eligibility criteria and feature
extraction, without refitting preprocessing, models, calibration or the
threshold.

| Characteristic                 |  Set A |  Set B |
|:-------------------------------|-------:|-------:|
| Original patients              | 20,336 | 20,000 |
| At least 24 records            | 15,837 | 14,824 |
| Final eligible patients        | 15,811 | 14,818 |
| Positive patients              |    175 |     88 |
| Prevalence                     |  1.11% |  0.59% |
| Incomplete observation windows | 35.65% |  6.05% |

Hospital cohort comparison.

Measurement availability differs substantially. For example, diastolic
blood pressure is missing in 54.33% of expected observation hours in Set
A versus 17.26% in Set B, while BaseExcess is missing in 84.78% versus
99.65%. These differences are relevant because the models use
measurement frequency and missingness as predictors.

![Missingness across expected observation hours by hospital.](results/figures/hospital_missingness_comparison.png)

*Missingness across expected observation hours by hospital.*

## External discrimination

| Model | Set A ROC-AUC | Set B ROC-AUC | Set A AP | Set B AP |
|---|---:|---:|---:|---:|
| Dummy | 0.5000 | 0.5000 | 0.0111 | 0.0059 |
| Clinical logistic | 0.6389 | 0.5650 | 0.0273 | 0.0101 |
| Regularized logistic | 0.7371 | 0.5794 | 0.0612 | 0.0079 |
| Regularized boosting | 0.6919 | 0.6545 | 0.0256 | 0.0114 |

Internal and external performance of frozen models.

![Internal and external discrimination with 95% bootstrap intervals.](results/figures/internal_external_confidence_intervals.png)

*Internal and external discrimination with 95% bootstrap intervals.*

The primary model’s ROC-AUC difference (B minus A) is $-0.1577$ (95% CI:
$-0.2533$ to $-0.0569$), and its AP difference is $-0.05326$ (95% CI:
$-0.13364$ to $-0.02159$), estimated using independent stratified
bootstrap samples. Lower prevalence partly affects AP, but the ROC-AUC
decrease also indicates poorer ranking. Boosting showed a smaller
observed decline and outperformed the primary model on both external
discrimination metrics. The simple clinical baseline also had higher
external AP (0.0101 versus 0.0079). Primary-model AP lift over
prevalence fell from 5.53 in A to 1.34 in B; this is a useful relative
reference, though not prevalence-independent. I did not change the
primary model after seeing Set B results, since that would compromise
independent external evaluation. These differences are not causal
estimates of a hospital effect.

## Calibration and threshold transfer

The primary model’s mean predicted risk in Set B is 0.794%, compared
with observed prevalence of 0.594%, an overestimation of about 34%. The
calibration slope (from logistic regression of outcome on predicted log
odds) decreased from 1.396 to 0.384. The internal slope above one
indicates under-dispersed predicted log odds, consistent with strong
regularization; the external slope below one indicates overly dispersed
log odds. The external Brier skill score is negative ($-0.0054$),
relative to a retrospective constant predictor using the external
prevalence. This reference is distinct from the frozen dummy model
trained on Set A.

![Quantile-binned reliability diagrams for both hospitals. Estimates are uncertain given the small positive counts.](results/figures/internal_external_calibration.png)

*Quantile-binned reliability diagrams for both hospitals. Estimates are uncertain given the small positive counts.*

| Metric          | Set A test |  Set B |
|:----------------|-----------:|-------:|
| True positives  |         29 |     31 |
| False positives |      1,575 |  4,096 |
| True negatives  |      1,553 | 10,634 |
| False negatives |          6 |     57 |
| Sensitivity     |     82.86% | 35.23% |
| Specificity     |     49.65% | 72.19% |
| Precision       |      1.81% |  0.75% |
| Alert rate      |     50.71% | 27.85% |

Operating point at the fixed development-selected threshold.

The original threshold misses 57 of 88 external positives. This
illustrates why an operating point selected at one hospital cannot be
assumed to provide the same performance elsewhere.

## Sensitivity analysis

| Hospital | Coverage   | Patients | Positives | ROC-AUC |     AP |
|:---------|:-----------|---------:|----------:|--------:|-------:|
| A        | Complete   |    2,040 |        30 |  0.7240 | 0.0787 |
| A        | Incomplete |    1,123 |         5 |  0.7115 | 0.0316 |
| B        | Complete   |   13,921 |        78 |  0.5643 | 0.0075 |
| B        | Incomplete |      897 |        10 |  0.6120 | 0.0148 |

Frozen primary model by observation-window completeness.

The performance gap remains among patients with complete observation
windows. Differences in coverage alone therefore do not appear
sufficient to explain it. The incomplete subgroups contain very few
positives, so their estimates are uncertain. This is a subgroup
evaluation, not retraining under a stricter eligibility definition.

## Exploratory measurement-process ablation

I removed 104 explicit measurement-process features (counts, missing
fractions, recency and coverage) and disabled missingness indicators,
retaining 209 candidate physiological summary and static features. I
cloned the original logistic pipeline with $C=0.001$, fitted it on the
same development patients, and evaluated both unchanged test cohorts.
The original full-model predictions were verified against saved
predictions.

| Hospital | Representation | ROC-AUC |     AP | AP lift |    Brier |
|:---------|:---------------|--------:|-------:|--------:|---------:|
| A        | Full           |  0.7371 | 0.0612 |    5.53 | 0.010767 |
| A        | Values-only    |  0.6939 | 0.0594 |    5.37 | 0.010879 |
| B        | Full           |  0.5794 | 0.0079 |    1.34 | 0.005935 |
| B        | Values-only    |  0.6441 | 0.0090 |    1.52 | 0.005983 |

Post-hoc ablation: full versus values-only representation.

![Exploratory comparison of full and values-only representations.](results/figures/measurement_process_ablation.png)

*Exploratory comparison of full and values-only representations.*

Removing explicit measurement-process features reduced internal
discrimination but improved external discrimination; the ROC-AUC gap
decreased from 0.1577 to 0.0498. Brier score and log loss worsened in
both hospitals. This pattern is consistent with the hypothesis that
measurement practices contribute to poor transfer, but does not
establish causality. Median imputation and availability of summary
statistics can still encode missingness, and fixed $C$ does not imply
identical effective regularization. This post-hoc analysis uses already
examined test sets and has no paired uncertainty intervals for the
ablation differences. I retained the original primary model.

# Part 3: Evaluation and limitations

## Why is a patient-level split necessary?

Measurements from the same patient share physiological patterns and
clinical history. If records from one patient appear in both training
and testing, the model may learn patient-specific information and
overestimate generalization. A patient-level split prevents this
overlap. Here each patient contributes one feature vector and the
development and test identifiers are disjoint. The 35 held-out positives
provide only a small test sample, so I emphasized development
cross-validation and uncertainty intervals. I kept Set B separate
despite the limited positive count to preserve an independent hospital
evaluation rather than increase internal sample size by pooling.

## How does requiring 24 hours of records change the population?

The requirement helps establish the outcome window but excludes patients
with shorter recorded histories, potentially including early discharge,
transfer, death or incomplete recording. In Set A it excludes all 574
observed early-positive patients before the explicit early-label filter.
The minimum-record filter also removes 366 of 541 observed
outcome-window positives (67.7%). Thus the final 1.11% prevalence is
conditional on cohort construction and is not an estimate of sepsis
incidence. Future record availability is unknown at hour 12, so this
retrospective selection is not representative of all patients eligible
for real-time prediction.

## What are the weaknesses of the outcome definition?

The target uses a shifted warning label rather than exact onset, and
patients developing sepsis after the window count as negative. It does
not distinguish severity or timing within the window. Labels may also
depend on diagnostic practices and care received. The model predicts
observed outcomes under existing care, not the effect of an
intervention.

## What would change at another hospital?

Patient characteristics, prevalence, measurement practices and
documentation can differ, affecting discrimination and calibration. This
was evident in Set B, where ROC-AUC and sensitivity decreased.
Missingness features may be especially sensitive to local workflows,
although this analysis cannot establish that they caused the decline.
Local validation is needed, and any adaptation or recalibration should
be evaluated on separate local test data.

## What is needed before prospective clinical deployment?

Eligibility must use only information available at prediction time.
Prospective evaluation should account for real-time measurement delays,
changing workflows, subgroup performance and alert burden. A clinically
meaningful threshold should be selected with healthcare professionals.
Silent prospective validation could assess performance without
influencing care, followed by a clinical impact study to establish
whether alerts actually improve outcomes.

# Conclusion

The detailed patient representation achieved higher internal
discrimination point estimates than a simple clinical baseline, but the
paired intervals include zero and external results were considerably
weaker. The exploratory ablation is consistent with the hypothesis that
measurement-process features can contribute to hospital-specific
prediction and poorer transfer; it does not prove that mechanism. The
small number of positive patients, future-dependent cohort selection and
high false-alert burden limit clinical interpretation. Evaluating a
clinical prediction model requires attention to calibration, uncertainty
and transferability as well as discrimination.

# Reproducibility and AI use

The accompanying code and aggregate results document the experimental
workflow. AI assistance was used for implementation, debugging,
experimental planning and drafting. Suggestions were checked through
execution, automated tests, independent cohort reconstruction and
examination of results. For example, I evaluated class weighting rather
than assuming it would solve imbalance, and rejected it for the final
model after observing poorer probability error and inconsistent
discrimination gains. I also checked actual ICULOS alignment rather than
treating row position as ICU time, and tested that changing future rows
did not alter features. The original pipeline was reproduced from an
isolated project directory with identical headline metrics; fresh
dependency installation and unit tests were checked separately. The
later exploratory analyses were executed separately. The dataset is
available under CC BY 4.0 [1].

## References

1. PhysioNet. *Early Prediction of Sepsis from Clinical Data*, version 1.0.0. https://physionet.org/content/challenge-2019/1.0.0/
2. Reyna MA et al. Early Prediction of Sepsis From Clinical Data: The PhysioNet/Computing in Cardiology Challenge 2019. *Critical Care Medicine*. 2020;48(2):210–217.
