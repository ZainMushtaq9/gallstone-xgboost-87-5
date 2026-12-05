# Gallstone Prediction from Clinical and Body-Composition Features

## 1. Title

Gallstone Prediction from Clinical and Body-Composition Features: Calibrated XGBoost Selected by ROC-AUC on 319 Patients

## 2. Abstract

This project predicts gallstone status (present vs absent) from 38 clinical, laboratory and body-composition features for 319 patients, plus 5 engineered ratio features, using 7 models — XGBoost, XGBoost on 20 RFE-selected features, Random Forest, Logistic Regression, SVM (RBF), Calibrated XGBoost and Calibrated Logistic Regression — evaluated on 64 held-out test patients (32 present, 32 absent).

The honest headline is test accuracy **0.8281** (53/64), not the 87.5% the folder name suggests. The notebook selects its best model by ROC-AUC, not accuracy: **Calibrated XGBoost** reaches test accuracy 0.8281, precision 0.8889, recall 0.7500, F1 0.8136, ROC-AUC **0.9258** and 5-fold cross-validation accuracy 0.7843, with the best calibration of any model (Brier score 0.1200). Plain XGBoost and Calibrated Logistic Regression tie it on test accuracy (0.8281 each) but score lower on ROC-AUC (0.8857 and 0.9023). The final live demo is **2/3 CORRECT** — sample 2 is WRONG: a patient with gallstones is predicted absent, and that miss is stated exactly.

## 3. Gap

Gallstone diagnosis in practice is imaging — ultrasound is the clinical standard — but routine check-up data (lipids, liver enzymes, body-composition measures, vitamin D, CRP) is collected far more often than scans. The question this notebook asks is whether those routine numbers carry any signal about gallstone status at all, and how far that signal goes.

Three things limit every honest answer here. First, the data are small and single-centre: 319 patients, and the test set is 64 rows, so one test row is 1.6% of accuracy — the difference between 0.8281 and 0.8125 is a single patient. Second, the tree models memorise the training set (train accuracy 1.0000 for XGBoost, Calibrated XGBoost, XGBoost RFE-20 and Random Forest) while their cross-validation accuracy sits at 0.7451–0.8000, so a test accuracy quoted without the train/test gap overstates what the model has learned. Third, there is no imaging feature and no external validation cohort, so the model is a screening-signal study on routine numbers, not a diagnostic tool. The 87.5% in the folder name is wrong on its face — no executed model reaches it — and is not used anywhere in this report.

What was missing was a comparison that ranks models by ranking quality (ROC-AUC) and calibration (Brier score) rather than by a single accuracy number on 64 rows, with the overfitting gap shown next to every score.

## 4. Innovation

The comparison is built around three choices that the usual accuracy-only table does not make:

- **Model selection by ROC-AUC, not accuracy.** Three models tie at test accuracy 0.8281 (Calibrated XGBoost, Calibrated LogReg, plain XGBoost). Accuracy cannot separate them; ROC-AUC can — 0.9258 vs 0.9023 vs 0.8857 — so Calibrated XGBoost is the selected best, and the tie is reported rather than hidden.
- **Calibration as a first-class metric.** Both a plain and a calibrated version of XGBoost and Logistic Regression are trained, and every model is scored with the Brier score alongside ROC-AUC. Calibrated XGBoost has the lowest Brier score (0.1200) — its predicted probabilities are the most trustworthy, which is what matters if a score like this were ever used for triage.
- **Feature engineering plus RFE, fitted on training data only.** Five ratio features are engineered from the raw columns (LDL/HDL, total cholesterol/HDL, AST/ALT, total body water per kilogram, visceral fat area per BMI), and recursive feature elimination selects 20 features using a Random Forest fitted on the training split only — no selection step ever sees the test set. The RFE-20 XGBoost variant is then compared head-to-head with the full-feature model (test 0.8125 vs 0.8281), so the value of selection is measured, not assumed.

## 5. Methodology

1. **Load** the local file `gallstone_.csv` (319 rows, 39 columns: 38 features + `Gallstone Status`).
2. **Explore** the raw data: dtypes (all 39 numeric, 0 text columns), missing values (0), exact duplicates (0), descriptive statistics, and the target balance (161 present, 158 absent — almost perfectly balanced).
3. **Clean**: drop exact duplicate rows (0 removed, 319 kept); missing values after cleaning: 0.
4. **Explore relationships**: mean of each feature by gallstone status, correlation of every feature with the target (strongest: Vitamin D −0.355, CRP 0.282, Lean Mass −0.226, Total Body Fat Ratio 0.225, Bone Mass −0.217), correlation heatmap, top-10 correlation chart, boxplots of CRP / Vitamin D / Hemoglobin / Total Body Fat Ratio by status, histograms of Age / BMI / Glucose / Total Cholesterol, and crosstabs by Gender, Comorbidity and Diabetes.
5. **Engineer 5 ratio features**: LDL_HDL_ratio, TC_HDL_ratio, AST_ALT_ratio, TBW_per_weight, VFA_per_BMI — 43 features in total.
6. **Split** stratified 80/20 (`random_state=42`): train 255, test 64 (32 present, 32 absent). Feature selection and scaling are fitted on the training split only.
7. **Select features**: RFE with a 200-tree Random Forest picks 20 features on the training split (ECW, ECF/TBW, TBFR, Lean Mass, Protein, Bone Mass, Obesity, VFA, VMA, AST, Creatinine, GFR, CRP, Hemoglobin, Vitamin D, LDL_HDL_ratio, TC_HDL_ratio, AST_ALT_ratio, TBW_per_weight, VFA_per_BMI).
8. **Train** 7 models: XGBoost (300 trees, depth 3, lr 0.05), XGBoost on the RFE-20 features, Random Forest (300 trees), Logistic Regression (scaled), SVM RBF (scaled, probability=True), Calibrated XGBoost (3-fold calibration) and Calibrated LogReg (3-fold calibration).
9. **Validate** with 5-fold stratified cross-validation on the training set (accuracy and ROC-AUC), plus an XGBoost learning curve (5-fold, 6 training sizes) and a Brier-score calibration check.
10. **Evaluate** on the 64 held-out test patients: accuracy, precision, recall, F1, ROC-AUC, average precision and Brier score; classification report and confusion matrix for the selected best model; ROC curves for all models; XGBoost feature importance (top 15); train-vs-test gap table. All metrics are saved to `results_summary.csv`.

## 6. Dataset

The data are 319 patient records with clinical, laboratory and body-composition measurements — factual provenance only; no external notebook or author is referenced here.

| Item | Value |
|---|---|
| File | `gallstone_.csv` (local file) |
| Rows | 319 |
| Columns | 39 (38 features + target) |
| Target | `Gallstone Status` — 0 = gallstones present, 1 = gallstones absent |
| Target balance | 161 present (50.47%), 158 absent (49.53%) |
| Missing values | 0 |
| Exact duplicate rows | 0 |
| Engineered features | 5 ratios (43 features total) |
| Train rows | 255 |
| Test rows | 64 (32 present, 32 absent) |
| Age | mean 48.07, std 12.11 |

Feature groups: demographics and history (Age, Gender, Comorbidity, CAD, Hypothyroidism, Hyperlipidemia, Diabetes); anthropometry and body composition (Height, Weight, BMI, Total Body Water, ECW, ICW, ECF/TBW, Total Body Fat Ratio, Lean Mass, Protein, Visceral Fat Rating, Bone Mass, Muscle Mass, Obesity, Total Fat Content, Visceral Fat Area, Visceral Muscle Area, Hepatic Fat Accumulation); laboratory values (Glucose, Total Cholesterol, LDL, HDL, Triglyceride, AST, ALT, ALP, Creatinine, GFR, CRP, Hemoglobin, Vitamin D).

Mean values by gallstone status (present vs absent): Vitamin D 24.90 vs 17.83; CRP 0.46 vs 3.27; Obesity (%) 29.99 vs 41.82; Total Body Fat Ratio 26.39 vs 30.19; Lean Mass 73.52 vs 69.72; HDL 46.70 vs 52.31; AST 23.91 vs 19.41; Hemoglobin 14.76 vs 14.07; BMI 28.24 vs 29.53. By Gender (0 = female, 1 = male in this file): 58.0% of female patients have gallstones present vs 42.7% of male patients. By Diabetes: 37.2% of diabetic patients have gallstones present vs 52.5% of non-diabetic patients.

![Correlation heatmap, 38 features + target](figures/correlation-heatmap.png)

![Top 10 features by correlation with Gallstone Status](figures/top10-correlation.png)

![Boxplots of CRP, Vitamin D, Hemoglobin and Total Body Fat Ratio by status](figures/boxplots-key-features.png)

![Histograms of Age, BMI, Glucose and Total Cholesterol](figures/feature-histograms.png)

## 7. Results

All numbers below come from the executed notebook outputs and `results_summary.csv`. Nothing is estimated or rounded beyond the four decimals shown. Precision, recall and F1 in the model table are for class 1 (gallstones absent), as the notebook computes them; the per-class report below gives both classes.

### Model comparison (test set, n = 64)

| Model | CV accuracy (5-fold, train only) | CV ROC-AUC | Test accuracy | Precision | Recall | F1 | ROC-AUC | Avg precision | Brier |
|---|---|---|---|---|---|---|---|---|---|
| Calibrated XGBoost | 0.7843 | 0.8382 | 0.8281 | 0.8889 | 0.7500 | 0.8136 | 0.9258 | 0.9409 | 0.1200 |
| Calibrated LogReg | 0.7490 | 0.8425 | 0.8281 | 0.8387 | 0.8125 | 0.8254 | 0.9023 | 0.9309 | 0.1725 |
| SVM (RBF) | 0.7216 | 0.7985 | 0.7656 | 0.7742 | 0.7500 | 0.7619 | 0.8906 | 0.9149 | 0.1427 |
| Random Forest | 0.7451 | 0.8400 | 0.7812 | 0.8000 | 0.7500 | 0.7742 | 0.8887 | 0.9039 | 0.1543 |
| Logistic Regression | 0.7451 | 0.8225 | 0.8125 | 0.7941 | 0.8438 | 0.8182 | 0.8887 | 0.9155 | 0.1280 |
| XGBoost | 0.7765 | 0.8400 | 0.8281 | 0.9200 | 0.7188 | 0.8070 | 0.8857 | 0.9111 | 0.1370 |
| XGBoost (RFE-20) | 0.8000 | 0.8674 | 0.8125 | 0.8846 | 0.7188 | 0.7931 | 0.8828 | 0.8928 | 0.1389 |

Best model by test ROC-AUC (the notebook's selection rule): **Calibrated XGBoost**. Three models tie at test accuracy 0.8281; the tie is broken by ROC-AUC (0.9258 vs 0.9023 vs 0.8857). XGBoost (RFE-20) has the best cross-validation accuracy (0.8000) and CV ROC-AUC (0.8674) but a lower test ROC-AUC (0.8828) — selection by test ROC-AUC and by CV would disagree, and both are shown.

### Classification report — Calibrated XGBoost, test set (n = 64)

| Class | Precision | Recall | F1-score | Support |
|---|---|---|---|---|
| gallstones present | 0.7838 | 0.9062 | 0.8406 | 32 |
| gallstones absent | 0.8889 | 0.7500 | 0.8136 | 32 |
| **Accuracy** | | | **0.8281** | **64** |
| Macro avg | 0.8363 | 0.8281 | 0.8271 | 64 |
| Weighted avg | 0.8363 | 0.8281 | 0.8271 | 64 |

Confusion matrix (rows = actual, columns = predicted): present → present 29, present → absent 3; absent → present 8, absent → absent 24. The model misses 3 of 32 present cases and falsely flags 8 of 32 absent cases — it is better at catching gallstones (recall 0.9062 for present) than at confirming their absence (recall 0.7500 for absent).

![Confusion matrix, Calibrated XGBoost, test set](figures/confusion-matrix.png)

![ROC curves on the held-out test set, all models](figures/roc-curves.png)

### Calibration check (Brier score, lower is better)

| Model | Brier |
|---|---|
| Calibrated XGBoost | 0.1200 |
| Logistic Regression | 0.1280 |
| XGBoost | 0.1370 |
| XGBoost (RFE-20) | 0.1389 |
| SVM (RBF) | 0.1427 |
| Random Forest | 0.1543 |
| Calibrated LogReg | 0.1725 |

Calibration improves XGBoost's Brier score from 0.1370 to 0.1200; it makes Logistic Regression's worse (0.1280 → 0.1725) even though Calibrated LogReg ties on test accuracy — another reason accuracy alone cannot rank these models.

### Feature importance (XGBoost, top 15)

| Feature | Importance |
|---|---|
| C-Reactive Protein (CRP) | 0.0962 |
| Body Mass Index (BMI) | 0.0576 |
| Aspartat Aminotransferaz (AST) | 0.0484 |
| Extracellular Fluid/Total Body Water (ECF/TBW) | 0.0429 |
| Body Protein Content (Protein) (%) | 0.0428 |
| Comorbidity | 0.0421 |
| Vitamin D | 0.0371 |
| TBW_per_weight | 0.0361 |
| Obesity (%) | 0.0329 |
| Muscle Mass (MM) | 0.0317 |
| Hyperlipidemia | 0.0315 |
| LDL_HDL_ratio | 0.0302 |
| Intracellular Water (ICW) | 0.0296 |
| AST_ALT_ratio | 0.0296 |
| Extracellular Water (ECW) | 0.0290 |

CRP is the single most important feature, followed by BMI and AST; two of the five engineered ratios (LDL_HDL_ratio, AST_ALT_ratio, TBW_per_weight) appear in the top 15.

![XGBoost feature importance, top 15](figures/feature-importance.png)

## 8. Validation

- **Cross-validation:** 5-fold stratified CV on the 255 training rows only. CV accuracy: XGBoost (RFE-20) 0.8000, Calibrated XGBoost 0.7843, XGBoost 0.7765, Calibrated LogReg 0.7490, Random Forest 0.7451, Logistic Regression 0.7451, SVM (RBF) 0.7216. CV ROC-AUC: RFE-20 0.8674, Calibrated LogReg 0.8425, XGBoost 0.8400, Random Forest 0.8400, Calibrated XGBoost 0.8382, Logistic Regression 0.8225, SVM 0.7985. CV accuracy runs 0.01–0.08 below test accuracy for every model — the test set (n = 64) is a friendlier draw than the average CV fold, not evidence of a leak.
- **Train/test gap:** XGBoost train 1.0000, test 0.8281, gap 0.1719. Calibrated XGBoost train 1.0000, test 0.8281, gap 0.1719. XGBoost (RFE-20) train 1.0000, test 0.8125, gap 0.1875. Random Forest train 1.0000, test 0.7812, gap 0.2188. SVM (RBF) train 0.8941, test 0.7656, gap 0.1285. Logistic Regression train 0.8667, test 0.8125, gap 0.0542. Calibrated LogReg train 0.8745, test 0.8281, gap 0.0464. The notebook prints no quality-gate verdict string; the verdict below is the stager's reading of these gaps.
- **Overfit / underfit verdict:** the tree models **overfit** — all four reach train accuracy 1.0000 while their CV accuracy is 0.7451–0.8000, a gap of 0.20–0.25 between memorised training performance and cross-validated performance. The learning curve confirms it: XGBoost validation accuracy ends at 0.7451 while training accuracy stays near 1.0. Logistic Regression and Calibrated LogReg do not overfit (gaps 0.0542 and 0.0464) — their test accuracy is nearly as good (0.8125 and 0.8281) at a fraction of the gap, which is why the calibrated linear model is a serious contender despite the lower ROC-AUC. Nothing underfits: every model beats the 0.5047 majority-class baseline by a wide margin.
- **Honest reading of 0.8281:** the score is real under the stated protocol and its limits are the protocol's limits. The test set is 64 patients from the same single-centre file as training, one row is 1.6% of accuracy, and the tree models' 1.0000 training accuracy means the 0.8281 rests partly on memorisation. The gap between the best CV accuracy (0.8000) and the test accuracy (0.8281) is small, so the test result is not a fluke — but it is a screening signal on routine numbers, not a diagnosis, and it has no external validation.
- **Data quality:** 0 missing values, 0 duplicate rows, 0 rows removed by cleaning.

![Learning curve, XGBoost](figures/learning-curve.png)

## 9. Final prediction demo

The last notebook cell runs the best model (Calibrated XGBoost, test ROC-AUC 0.9258) live on 3 held-out test patients drawn at random with seed 42, with the true label next to each prediction:

| Sample | Predicted | True | Verdict |
|---|---|---|---|
| 1 | gallstones present | gallstones present | CORRECT |
| 2 | gallstones absent | gallstones present | WRONG |
| 3 | gallstones absent | gallstones absent | CORRECT |

**Correct: 2 / 3.** Sample 2 is a missed case — the model says absent for a patient who has gallstones. That is the error that matters most for a screening signal, and it is stated exactly as executed, never as 3/3.

## 10. Future plan

1. **More patients:** 319 rows is the binding constraint — collect a larger, multi-centre cohort so the test set stops being 64 rows and one patient stops being 1.6% of accuracy.
2. **External validation:** test the calibrated model on a held-out hospital's data before any claim about generalisation.
3. **Fix the tree overfitting:** constrain depth, add regularisation and early stopping so XGBoost's train accuracy stops being 1.0000, and re-check whether the ROC-AUC advantage over Logistic Regression survives.
4. **Add imaging:** ultrasound findings are the clinical standard for gallstones; adding even a single imaging feature would test whether the lab/body-composition signal adds anything beyond the scan.
5. **Threshold tuning:** pick the decision threshold for the recall of the present class (currently 0.9062) rather than the default 0.5, and report the false-alarm cost of that choice.
6. **Calibration repair:** investigate why calibrating Logistic Regression worsens its Brier score (0.1280 → 0.1725) while calibrating XGBoost improves it.

## 11. References

- Gallstone patient dataset — 319 records with clinical, laboratory and body-composition measurements and gallstone status. (Data provenance; the file used here is shipped locally as `gallstone_.csv`.)
- Scikit-learn — LogisticRegression, RandomForestClassifier, SVC, CalibratedClassifierCV, RFE feature selection, StratifiedKFold cross-validation, learning curves, Brier score, classification metrics.
- XGBoost — gradient-boosted trees (XGBClassifier).
- NumPy / pandas / Matplotlib / Seaborn — numerical work, data handling and figures.

## 12. Reproducibility

- **Notebook:** `27-gallstone-xgboost-87-5-github.ipynb` — 30 code cells, all executed with stored outputs (execution counts 1–30, 0 errors). Run top to bottom; it regenerates `results_summary.csv` from the local data file.
- **File needed in the same folder:** `gallstone_.csv` (319 rows, 39 columns). The notebook loads the local file only — no download step and no external data path.
- **Environment:** Python 3.12; NumPy, pandas, Matplotlib, Seaborn, scikit-learn, XGBoost. Random seeds are fixed (`random_state=42`) for the split, cross-validation folds, RFE, the models and the final demo draw, so a rerun gives the same numbers.
- **Split rule (exact):** stratified 80/20 split (`random_state=42`) on the 319 rows: train 255, test 64 (32 present, 32 absent). RFE and scaling are fitted on the training split only.
- **Expected outputs:** Calibrated XGBoost test accuracy 0.8281 with ROC-AUC 0.9258, CV accuracy 0.7843 and Brier 0.1200; plain XGBoost and Calibrated LogReg tie at test accuracy 0.8281; final demo 2/3 CORRECT with sample 2 WRONG.
- **Stored-output note:** the executed notebook's stored outputs contain a harmless scikit-learn FutureWarning about the SVC `probability` parameter (cells 19–20), kept exactly as executed.
- **Figures:** all figures in `figures/` are the notebook's own stored plot outputs, extracted unchanged.
