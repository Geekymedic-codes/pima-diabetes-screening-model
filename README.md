# Diabetes Screening Model (Pima Indians Dataset)

A machine-learning classifier that flags patients who should be sent for confirmatory diabetes testing. The project is built around one clinical idea: **in screening, a missed diabetic patient costs more than an extra follow-up test**, so the model is tuned for high sensitivity and evaluated honestly on data it never saw.

> **Educational project. Not a medical device.** It must not be used to diagnose, treat, or rule out diabetes in any individual. See [Limitations](#limitations).

**Notebook:** [`Diabetes_prediction_model.ipynb`](Diabetes_prediction_model.ipynb)
[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/YOUR-USERNAME/diabetes-screening-pima/blob/main/Diabetes_prediction_model.ipynb)

---

## Headline result

On a held-out test set of 154 patients (never used for training, tuning, or threshold selection):

| Metric | Result |
|---|---|
| ROC-AUC | 0.824 |
| PR-AUC | 0.699 (random baseline is about 0.35) |
| Sensitivity (recall, diabetic) | 0.85 (46 of 54 diabetic patients caught) |
| Specificity | 0.67 (67 of 100 healthy patients correctly cleared) |
| Precision (PPV) | 0.58 |
| NPV | 0.89 |
| Accuracy | 0.73 |

**Confusion matrix (test set)**

| | Predicted non-diabetic | Predicted diabetic |
|---|---|---|
| **Actually non-diabetic** | 67 | 33 (false alarms) |
| **Actually diabetic** | 8 (missed) | 46 |

The decision threshold (0.398) was chosen on out-of-fold training predictions to reach 85% sensitivity, and the test set reproduced that target. Accuracy (0.73) is lower than a default-threshold model would give; that is a deliberate trade for fewer missed cases.

With only 54 diabetic patients in the test set, each patient shifts sensitivity by about 2 points, so these figures carry wide uncertainty (roughly ±10 points).

---

## Dataset

- **Pima Indians Diabetes Database** (originally from the National Institute of Diabetes and Digestive and Kidney Diseases); also available on [Kaggle](https://www.kaggle.com/datasets/uciml/pima-indians-diabetes-database). The notebook loads the same data from a public CSV mirror, so no Kaggle login is needed.
- 768 adult women, 8 predictors, binary outcome. About 35% are diabetic.
- Predictors: Pregnancies, Glucose, BloodPressure, SkinThickness, Insulin, BMI, DiabetesPedigreeFunction, Age.
- **Key data assumption:** zeros in Glucose, BloodPressure, SkinThickness, Insulin and BMI are biologically impossible, so they were treated as **missing values**. This is an assumption, not documented ground truth. After the conversion, about 48.7% of Insulin and about 30% of SkinThickness are missing.

---

## Methodology

| Stage | What was done |
|---|---|
| **Data quality** | Replaced impossible zeros with NaN; plausibility checks against clinical ranges; duplicate check; IQR outlier counts |
| **EDA** | Class balance, distributions by outcome, boxplots, correlation matrix, pairplot, missingness |
| **Split** | Stratified 80/20 train/test (`random_state=42`); test set held back until the final evaluation |
| **Preprocessing** | Median imputation and Yeo-Johnson power transform, fitted **inside** cross-validation folds using scikit-learn `Pipeline`s, so no information leaks from validation or test data |
| **Class imbalance** | `class_weight="balanced"` instead of resampling |
| **Model comparison** | Logistic Regression, SVM (RBF), KNN, Random Forest, Hist Gradient Boosting, compared with 5-fold stratified cross-validation on the training set |
| **Tuning** | `GridSearchCV` over the regularization strength `C`, scored by ROC-AUC (best `C = 0.3`) |
| **Threshold selection** | Highest threshold reaching 85% recall on **out-of-fold training predictions** (test set untouched) |
| **Evaluation** | Confusion matrix, ROC and precision-recall curves, classification report |
| **Interpretation** | Permutation importance on the test set |

### Model comparison (5-fold CV, training set)

| Model | ROC-AUC | PR-AUC | Recall @ 0.5 | AUC std |
|---|---|---|---|---|
| **Logistic Regression** | **0.848** | **0.741** | 0.757 | 0.013 |
| KNN | 0.832 | 0.716 | 0.571 | 0.030 |
| SVM (RBF) | 0.829 | 0.701 | 0.766 | 0.033 |
| Random Forest | 0.823 | 0.707 | 0.589 | 0.028 |
| Hist Gradient Boosting | 0.793 | 0.652 | 0.631 | 0.023 |

Logistic Regression had the highest ROC-AUC and PR-AUC and the most stable results across folds. Several models were within about one standard deviation of each other, so the simplest and most interpretable one was chosen.

### Choosing the sensitivity target

The notebook tabulates the trade-off on out-of-fold training predictions:

| Target recall | Threshold | Precision | Specificity | Missed cases | False alarms |
|---|---|---|---|---|---|
| 70% | 0.545 | 0.673 | 0.818 | 64 | 73 |
| 75% | 0.509 | 0.636 | 0.770 | 53 | 92 |
| 80% | 0.455 | 0.606 | 0.720 | 42 | 112 |
| **85%** | **0.398** | **0.581** | **0.672** | **32** | **131** |
| 90% | 0.308 | 0.519 | 0.552 | 21 | 179 |
| 95% | 0.225 | 0.485 | 0.458 | 10 | 217 |

(Counts are over the 614 training patients.) 85% was chosen as a balance: going higher cuts missed cases but sharply increases false alarms. The right value in practice depends on the cost and invasiveness of the follow-up test.

---

## Key findings

- **Glucose is the dominant predictor**, followed by BMI. This matches established clinical risk factors and the EDA, where Glucose showed the least overlap between diabetic and non-diabetic groups.
- **BloodPressure and SkinThickness are weak predictors** (heavy overlap between groups).
- **No single feature separates the classes.** Glucose combined with Age and BMI separates better than any feature alone, which is why a multivariable model is needed.
- **Heavy missingness in Insulin** (about 48.7%) means imputed values make up a large share of that column.

---

## Limitations

- **Single population.** All patients are adult women, collected decades ago. Performance in men, other ethnic groups, other age ranges, or other health systems is unknown.
- **Small data.** 768 patients overall and 154 in the test set, so metrics have wide uncertainty and the model may not generalize.
- **Missing data assumption.** Treating zeros as missing is a judgment; a large share of Insulin and SkinThickness is imputed.
- **High prevalence.** About 35% of this dataset is diabetic, far above most screening populations. PPV would be much lower in the general population, while sensitivity and specificity are the more transferable figures.
- **Not validated externally.** No second dataset or prospective validation was performed, and probability calibration, subgroup (fairness) analysis, and robustness testing were not part of this notebook.
- **Screening, not diagnosis.** About 1 in 5 diabetic patients were missed at this operating point and about a third of healthy patients were flagged. A negative result is never proof of health; a positive result needs confirmatory testing (fasting glucose or HbA1c).

## Future work

External validation on an independent dataset (for example NHANES), probability calibration and decision curve analysis, subgroup and robustness analysis, confidence intervals via bootstrapping, and comparison with established risk scores (for example the ADA risk score or FINDRISC).

---

## How to run

**Option 1: Google Colab (easiest).** Click the *Open in Colab* badge above and choose *Runtime, then Run all*.

**Option 2: locally**
```bash
git clone https://github.com/YOUR-USERNAME/diabetes-screening-pima.git
cd diabetes-screening-pima
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook Diabetes_prediction_model.ipynb
```

If you apply the model to new patients, first convert zeros in Glucose, BloodPressure, SkinThickness, Insulin and BMI to NaN, exactly as in training.

Random seeds are fixed (`random_state=42`), so results are reproducible with the same library versions.

---

## Repository contents

```
.
├── Diabetes_prediction_model.ipynb   # full analysis: EDA, modelling, evaluation
├── README.md
├── requirements.txt
└── .gitignore
```

## Tools

Python, pandas, NumPy, scikit-learn, matplotlib, seaborn.

## Reference

Smith, J.W., Everhart, J.E., Dickson, W.C., Knowler, W.C., Johannes, R.S. (1988). Using the ADAP learning algorithm to forecast the onset of diabetes mellitus. *Proceedings of the Annual Symposium on Computer Application in Medical Care*, 261-265.

## Author

**YOUR NAME** · your.email@example.com · [LinkedIn](https://linkedin.com/in/YOUR-PROFILE)
Prepared as a portfolio project for [PROGRAM NAME] application.

## License

MIT License (see `LICENSE`). The dataset is subject to its own terms on Kaggle.
