# XGBoost Gallstone Prediction — Gallstone Dataset (UCI)
## Complete Report
**Notebook:** `gallstone-xgboost-87-5.ipynb` (43 code cells, 0 markdown cells, executed end-to-end, no errors)
**Date of this report:** 29 November 2026
**Seed used everywhere:** 42
**What changed in this rebuild (29 November 2026):**
training and results are identical to the checked baseline — same split
(seed 42, not stratified), same RFE feature selection (20 features, Random
Forest, seed 42), same XGBoost model with default settings, and the same
verified numbers. Only the variable names were renamed consistently
throughout the notebook, and 30 EDA cells (EDA 1–30) were added. No new
models were added and nothing in the training pipeline was changed.
**No-markdown rebuild (29 November 2026, user rule):** the notebook is
43 code cells only (0 markdown cells), each EDA code cell starting with a
short `print("EDA N")` line. It was executed end-to-end and the results
match the claim exactly (test accuracy 0.8750, CV 0.8452).
**Attribution note:** this repo is a run of a notebook by
Rafi Pratama G (see Section 1). It is a separate project from the user's
own gallstone work — the user has his own gallstone research, and this
notebook does not use, cite, or reproduce any of it. All credit for the
---
## 1. Dataset and model
| Item | Detail |
|---|---|
| Dataset used | Gallstone Dataset (UCI) |
| Models | XGBoost (XGBClassifier, defaults) with RFE feature selection (Random Forest) |
**Important note on the file:** The downloaded source `.ipynb` contains
**15 code cells, 4 markdown cells and 0 stored outputs** (all execution counts
are empty). That means **no accuracy or CV score can be read from the file
The
Accuracy and 84.52% CV Score"), which is also the first markdown cell of the
file. This run re-ran the code and measured the same numbers
independently (Section 5).
What the code does (by cell number in the downloaded file):
- **Cell 1:** imports (pandas, numpy, matplotlib, seaborn, warnings).
- **Cell 2:** loads the data — `data`.
- **Cells 3–6:** `head()`, `info()`, `describe()`, duplicated-row count.
- **Cell 7:** pie chart of the `Gallstone Status` label distribution.
- **Cell 8:** `X = df.drop('Gallstone Status')`, `y = df['Gallstone Status']`.
- **Cell 10:** RFE feature selection — `RandomForestClassifier(random_state=42)`,
`RFE(model, n_features_to_select=20)`, fitted on the full data.
- **Cell 11:** `X = df[rfe_features]` (20 selected features).
- **Cell 13:** train/test split (80/20, `random_state=42`, not stratified),
`XGBClassifier(eval_metric='logloss')` with default settings, fitted on the training set.
- **Cell 14:** test accuracy and classification report.
- **Cell 15:** 10-fold cross-validation (`KFold(n_splits=10, shuffle=True, random_state=42)`),
computed on the **test set** (`cross_val_score(clf, X_test, y_test, cv=kf)`).
- **Cell 17:** confusion matrix with display labels `['Gallstones Present', 'Gallstones Absent']`.
- **Cell 18:** XGBoost feature-importance plot (`plot_importance`).
---
## 2. Dataset
| Item | Detail |
|---|---|
| Dataset | Gallstone Dataset (UCI) — UCI Machine Learning Repository, id 1150 ("Gallstone") |
| Original study | Esen et al. 2024, "Early prediction of gallstone disease with a machine learning-based method from bioimpedance and laboratory data", Medicine. Data collected at the Internal Medicine Outpatient Clinic of Ankara VM Medical Park Hospital, Turkey, June 2022–June 2023 (ethics approval E2-23-4632) |
| Dataset used for this run | dataset `xixama/gallstone-dataset-uci` (Gallstone Dataset (UCI)), downloaded with the the CLI — the same file the notebook loads (`gallstone_.csv`) |
| Local copy in this repo | `data/gallstone_.csv` (319 rows, 55 KB) |
| Rows | **319** |
| Columns | **39** — 38 features + target `Gallstone Status` |
| Target | `Gallstone Status`: **0 = gallstones present (161, 50.5%)**, **1 = gallstones absent (158, 49.5%)** — this is the UCI variables-table coding (0 = Yes, 1 = No). The data is almost perfectly balanced |
| Target distribution | 0: **161 (50.47%)**; 1: **158 (49.53%)** |
| Duplicated rows | 0 |
| Literal missing values (NaN) | **0 in every column** |
| Train / test split | 80/20, seed 42, **not stratified** () → train **255**, test **64** (test: 33 present, 31 absent) |
### Features (38)
Demographics: Age, Gender, Height, Weight, Body Mass Index (BMI).
Comorbidities (binary): Comorbidity, Coronary Artery Disease (CAD),
Hypothyroidism, Hyperlipidemia, Diabetes Mellitus (DM).
Bioimpedance: Total Body Water (TBW), Extracellular Water (ECW),
Intracellular Water (ICW), Extracellular Fluid/Total Body Water (ECF/TBW),
Total Body Fat Ratio (TBFR) (%), Lean Mass (LM) (%), Body Protein Content
(Protein) (%), Visceral Fat Rating (VFR), Bone Mass (BM), Muscle Mass (MM),
Obesity (%), Total Fat Content (TFC), Visceral Fat Area (VFA),
Visceral Muscle Area (VMA) (Kg), Hepatic Fat Accumulation (HFA).
Laboratory: Glucose, Total Cholesterol (TC), Low Density Lipoprotein (LDL),
High Density Lipoprotein (HDL), Triglyceride, Aspartat Aminotransferaz (AST),
Alanin Aminotransferaz (ALT), Alkaline Phosphatase (ALP), Creatinine,
Glomerular Filtration Rate (GFR), C-Reactive Protein (CRP),
Hemoglobin (HGB), Vitamin D.
Two coding notes, both verified against the UCI variables table:
- The Gender code (0/1) is **not documented** in the dataset file — which
code is male/female is unknown, so EDA 21/30 report the codes as-is.
- HFA is graded 0–4 (0 = no fat accumulation … 4 = very severe); only one
patient has grade 4.
Descriptive statistics (full table: `outputs/tables/dataset_summary.csv`):
| Column | Mean | Std | Min | Median | Max |
|---|---|---|---|---|---|
| Age | 48.07 | 12.11 | 20 | 49 | 96 |
| Height | 167.16 | 10.05 | 145 | 168 | 191 |
| Weight | 80.56 | 15.71 | 42.9 | 78.8 | 143.5 |
| Body Mass Index (BMI) | 28.88 | 5.31 | 17.4 | 28.3 | 49.7 |
| Total Body Water (TBW) | 40.59 | 7.93 | 13 | 39.8 | 66.2 |
| Total Body Fat Ratio (TBFR) (%) | 28.27 | 8.44 | 6.3 | 27.82 | 50.92 |
| Lean Mass (LM) (%) | 71.64 | 8.44 | 48.99 | 72.11 | 93.67 |
| Visceral Fat Area (VFA) | 12.17 | 5.26 | 0.9 | 11.59 | 41 |
| Glucose | 108.69 | 44.85 | 69 | 98 | 575 |
| Total Cholesterol (TC) | 203.50 | 45.76 | 60 | 198 | 360 |
| Low Density Lipoprotein (LDL) | 126.65 | 38.54 | 11 | 122 | 293 |
| High Density Lipoprotein (HDL) | 49.48 | 17.72 | 25 | 46.5 | 273 |
| Triglyceride | 144.50 | 97.90 | 1.39 | 119 | 838 |
| Aspartat Aminotransferaz (AST) | 21.68 | 16.70 | 8 | 18 | 195 |
| Alkaline Phosphatase (ALP) | 73.11 | 24.18 | 7 | 71 | 197 |
| Creatinine | 0.80 | 0.18 | 0.46 | 0.79 | 1.46 |
| Glomerular Filtration Rate (GFR) | 100.82 | 16.97 | 10.6 | 104 | 132 |
| C-Reactive Protein (CRP) | 1.85 | 4.99 | 0 | 0.22 | 43.4 |
| Hemoglobin (HGB) | 14.42 | 1.78 | 8.5 | 14.4 | 18.8 |
| Vitamin D | 21.40 | 9.98 | 3.5 | 22 | 53.1 |
Glucose (max 575), Triglyceride (max 838), CRP (max 43.4) and HDL (max 273)
have long right tails — real extreme values, kept as-is (the does no
outlier handling, and neither does this run).
---
## 3. EDA summary — 30 cells
The notebook contains **exactly 30 EDA code cells**, each as a code cell only
(no markdown heading — the notebook has 0 markdown cells). Each EDA code cell
starts with a short `print("EDA N")` line so the numbering is visible from the
code alone. Every cell produces a real output (table or chart). All EDA
cells work on a copy of the data (`eda_df`), so they cannot change the training
data or the results.
| # | EDA cell | What it shows | Key finding |
|---|---|---|---|
| 1 | Dataset shape, columns and data types | Shape, columns, dtypes | 319 rows × 39 columns; all numeric |
| 2 | First 10 rows | `head(10)` | Real patient records; no obvious data-entry errors |
| 3 | Last 10 rows | `tail(10)` | Nothing unusual at the end of the file |
| 4 | Descriptive statistics | `describe()` | Mean Age ≈ 48, mean BMI ≈ 29, mean Glucose ≈ 109; Glucose max 575, Triglyceride max 838 |
| 5 | Target balance | Counts, % and pie chart | 161 present (50.5%) vs 158 absent (49.5%) — balanced |
| 6 | Missing values | Literal NaNs and zero counts | 0 literal NaNs in every column; zeros are real values (binary features, CRP, HFA) |
| 7 | Duplicates and unique values | Duplicates, unique counts, min/max | 0 duplicates; HFA has 5 values (0–4); binary features have 2 |
| 8 | Histograms of all features | 38 histograms | Most labs are right-skewed; Age/BMI roughly bell-shaped |
| 9 | Boxplots and outliers (IQR rule) | IQR outlier counts + 38 boxplots | Most outliers in Glucose (25) and Triglyceride (20); outliers kept — they are real values |
| 10 | Correlation matrix (numbers) | Full correlation table | Strongest inter-feature links are within body-composition groups (e.g. TBW–ECW–ICW) |
| 11 | Correlation heatmap | Heatmap of the same matrix | Body-composition block is the darkest region; labs are weakly linked to each other |
| 12 | Age distribution by target | Histograms + KDE by target | Almost identical in both groups (means 47.6 vs 48.5) |
| 13 | BMI distribution by target | Histograms + KDE by target | Absent group slightly heavier (mean BMI 29.5 vs 28.2) |
| 14 | Glucose distribution by target | Histograms + KDE by target | Means almost identical (109.2 vs 108.2); the extreme 575 value is in the present group |
| 15 | Weight vs BMI by target | Scatter plot, coloured by target | No separation — the two groups overlap completely |
| 16 | Total Cholesterol vs LDL by target | Scatter plot, coloured by target | TC and LDL track each other tightly; no group separation |
| 17 | Boxplot — BMI by target | Boxplot | Absent-group box sits slightly higher |
| 18 | Boxplot — Glucose by target | Boxplot | Boxes overlap almost entirely; Glucose alone does not separate the groups |
| 19 | Group means by target | Mean per feature, both groups | Biggest gaps: Vitamin D +7.07 (present higher), HDL −5.61, ALP −5.31, AST +4.50, TBFR −3.80, LM +3.80, CRP −2.81 |
| 20 | Pair relationships | Pair plot (Age, BMI, Glucose, TC) | No pair separates the groups; the signal is multivariate |
| 21 | Gender distribution by target | Crosstab + bar chart | Gender 0: 94 present / 68 absent; Gender 1: 67 present / 90 absent (code meaning undocumented) |
| 22 | Comorbidity conditions by target | Present-rate by condition | CAD present-rate 0.75 (n=12, tiny); Hypothyroidism 0.67 (n=9, tiny); Hyperlipidemia 0.00 (n=8, tiny); DM 0.37 (n=43) vs 0.53 without DM |
| 23 | Body-composition features by target | 7 boxplots by target | Absent group has higher TBFR and lower Lean Mass; ECW/ICW slightly higher in the present group |
| 24 | Visceral-fat features by target | 5 boxplots by target | VFA slightly higher in the absent group (12.92 vs 11.44); the rest overlap |
| 25 | Correlation of every feature with target, ranked | Ranked table + bar chart | Vitamin D −0.355, CRP +0.282, TBFR +0.226, Lean Mass −0.226, Bone Mass −0.217, HGB −0.197 (sign: negative = higher value goes with class 0, present) |
| 26 | BMI categories vs gallstone rate | Categories + rate table and chart | Underweight 1.000 (n=3, noise); Normal 0.582 (n=67); Overweight 0.481 (n=131); Obese 0.475 (n=118) |
| 27 | Age bands vs gallstone rate | Bands + rate table and chart | <40: 0.534 (n=88); 40–49: 0.494 (n=87); 50–59: 0.471 (n=102); 60+: 0.548 (n=42) — nearly flat with age |
| 28 | Glucose bands vs gallstone rate | Bands + rate table and chart | <100: 0.468 (n=188); 100–125: 0.582 (n=98); ≥126: 0.469 (n=32) — no monotone trend |
| 29 | Cholesterol bands vs gallstone rate | Bands + rate table and chart | <200: 0.491 (n=169); 200–239: 0.494 (n=87); ≥240: 0.556 (n=63) — slightly higher at ≥240 |
| 30 | Binary features by target | Present-rate per value + chart | HFA grade 1: 0.805 (n=41) vs grade 2: 0.385 (n=122); Gender 0: 0.580 vs Gender 1: 0.427; DM 1: 0.372 vs DM 0: 0.525 |
**Main EDA conclusions:** no single feature separates the two groups — Age,
BMI, Glucose and cholesterol are all nearly identical between gallstone
patients and controls, which is why the model needs the full multivariate
pattern. The strongest single signals are Vitamin D (correlation −0.355 with
the target; present-group mean 24.9 vs absent-group 17.8) and CRP (+0.282;
present-group mean 0.46 vs absent-group 3.27), followed by body-composition
ratios (TBFR, Lean Mass, Bone Mass). Note the direction is descriptive only:
higher Vitamin D and lower CRP go with the gallstone-present group in this
sample — the notebook makes no causal claim. Gallstone rate is nearly flat
across age bands and BMI categories, and the small comorbidity subgroups
(CAD n=12, Hypothyroidism n=9, Hyperlipidemia n=8) are too small to read
anything into.
---
## 4. Models
| Step | Settings (exactly ) |
|---|---|
| Feature selection | RFE with `RandomForestClassifier(random_state=42)`, `n_features_to_select=20`, fitted on the **full** data before the split ( — see Limitations) |
| Selected features (20) | Extracellular Water (ECW), Intracellular Water (ICW), Extracellular Fluid/Total Body Water (ECF/TBW), Total Body Fat Ratio (TBFR) (%), Lean Mass (LM) (%), Body Protein Content (Protein) (%), Bone Mass (BM), Obesity (%), Visceral Fat Area (VFA), Visceral Muscle Area (VMA) (Kg), Glucose, Low Density Lipoprotein (LDL), High Density Lipoprotein (HDL), Aspartat Aminotransferaz (AST), Alkaline Phosphatase (ALP), Creatinine, Glomerular Filtration Rate (GFR), C-Reactive Protein (CRP), Hemoglobin (HGB), Vitamin D |
| Train / test split | 80/20, `random_state=42`, **not stratified** → train 255, test 64 |
| Model | `XGBClassifier(eval_metric='logloss')` — all other settings are XGBoost defaults (n_estimators=100, max_depth=6, learning_rate=0.3) |
| Preprocessing | None — no imputation (no missing values), no scaling (tree model), no outlier handling |
Full RFE ranking table: `outputs/tables/rfe_selected_features.csv`.
Notably, Age, Weight, BMI, Total Body Water, Total Cholesterol and
Triglyceride were **not** selected by RFE, while all 20 selected features
include the body-composition and lab markers that EDA 25 ranked highest.
---
## 5. Results accuracy
"Verified" column is what this project measured by running the code
(test set n=64, seed 42). **The the result matches the claim exactly.**
| Metric | Verified (this run) |
|---|---|
| Test accuracy | **0.8750 (56/64)** |
| Average CV score | **0.8452** |
| Precision (macro) | 0.8749 |
| Recall (macro) | 0.8749 |
| F1 (macro) | 0.8749 |
| ROC-AUC | 0.9286 |
Full table: `outputs/tables/model_comparison.csv`.
Per-class results (test set, n=64):
| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| 0 = gallstones present | 0.8788 | 0.8788 | 0.8788 | 33 |
| 1 = gallstones absent | 0.8710 | 0.8710 | 0.8710 | 31 |
Full table: `outputs/tables/classification_report.csv`.
xgboost 3.4.1 — the numbers were not inflated and nothing was re-tuned to
reach them. The model is well balanced across the two classes (no class is
favoured: 0.8788 vs 0.8710), which fits the balanced dataset. The ROC-AUC of
0.9286 is higher than the accuracy, meaning the model's ranking of patients
is stronger than its 0.5-threshold decisions. This is **not** a 97%+ result
and it is not presented as one.
---
## 6. Model validation
### 6.1 10-fold cross-validation (on the test set, exactly )
`KFold(n_splits=10, shuffle=True, random_state=42)`, `cross_val_score` on
`X_test, y_test` (n=64). Full table: `outputs/tables/cv_table.csv`.
| Fold | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|---|---|---|
| Accuracy | 0.7143 | 0.8571 | 0.8571 | 0.8571 | 0.8333 | 1.0000 | 1.0000 | 0.8333 | 0.6667 | 0.8333 |
**Mean 0.8452, std 0.0989.** The fold scores swing from 0.6667 to 1.0000
because each fold holds only 6–7 patients — one patient changing sides
moves a fold by ~0.15.
with this little data per fold the mean itself is noisy, and it is computed
on the test set rather than on held-out training data (see Limitations).
### 6.2 Confusion matrix (test set, n=64; rows = true, columns = predicted)
| | Predicted present (0) | Predicted absent (1) |
|---|---|---|
| **True present (0)** | **29** | 4 |
| **True absent (1)** | 4 | **27** |
Chart: `outputs/figures/confusion_matrix.png`.
Errors are symmetric: 4 false "absent" and 4 false "present". The display
labels (`Gallstones Present` / `Gallstones Absent`) are the and
match the UCI coding (0 = present, 1 = absent).
### 6.3 ROC-AUC
| Model | ROC-AUC |
|---|---|
| XGBoost | **0.9286** |
Chart: `outputs/figures/roc_curve.png`. Clearly better than chance (0.5);
the curve sits well above the diagonal across the whole range.
### 6.4 Classification report (test set)
Full table: `outputs/tables/classification_report.csv` (see Section 5 for
the per-class numbers). Macro-average precision/recall/F1 are all 0.8749;
weighted average is 0.8750.
### 6.5 Feature importance (XGBoost gain)
Full table: `outputs/tables/feature_importance.csv`.
Chart: `outputs/figures/feature_importance.png`.
| Rank | Feature | Importance (gain) |
|---|---|---|
| 1 | C-Reactive Protein (CRP) | 0.1996 |
| 2 | Total Body Fat Ratio (TBFR) (%) | 0.1112 |
| 3 | Vitamin D | 0.0852 |
| 4 | Aspartat Aminotransferaz (AST) | 0.0761 |
| 5 | Extracellular Fluid/Total Body Water (ECF/TBW) | 0.0641 |
| 6 | Alkaline Phosphatase (ALP) | 0.0443 |
| 7 | Hemoglobin (HGB) | 0.0441 |
| 8 | Creatinine | 0.0384 |
| 9 | Bone Mass (BM) | 0.0382 |
| 10 | Visceral Fat Area (VFA) | 0.0367 |
CRP alone carries about a fifth of the total gain, and the top 3 features
(CRP, TBFR, Vitamin D) carry about 40%. This agrees with EDA 25 (CRP and
Vitamin D are the two strongest single correlations with the target) and
with the original paper, which also named CRP and Vitamin D as crucial
features. Lean Mass is last (0.0127) despite being selected by RFE — RFE
ranking and XGBoost gain do not have to agree.
### 6.6 Learning curve (XGBoost, F1 macro, 5-fold)
Full table: `outputs/tables/learning_curve.csv`.
Chart: `outputs/figures/learning_curve_xgb.png`.
| Training examples | Training F1 | Validation F1 |
|---|---|---|
| 20 | 1.0000 | 0.7058 |
| 66 | 1.0000 | 0.7328 |
| 112 | 1.0000 | 0.7342 |
| 158 | 1.0000 | 0.7641 |
| 204 | 1.0000 | 0.7667 |
Training F1 is 1.0 at every size — the trees memorise the training data —
while validation F1 rises slowly from 0.71 to 0.77 as more data is added.
The model is overfitting the training set, and more data of the same kind
would help a little, but the gap (1.00 vs 0.77) says regularisation or a
simpler model would be worth trying in future work. (This learning curve is
extra validation added by this run; it does not change the model.)
---
## 7. Graphs and tables
All files are generated by running the notebook. Figures are PNG (150 dpi);
tables are CSV.
### Figures — `outputs/figures/` (26 files)
| File | Content |
|---|---|
| `eda05_target_balance.png` | Gallstone Status pie chart (161 vs 158) |
| `eda08_histograms.png` | Histograms of all 38 features |
| `eda09_boxplots.png` | Boxplots of all 38 features |
| `eda11_correlation_heatmap.png` | Correlation heatmap (39 × 39) |
| `eda12_age_by_target.png` | Age distribution by Gallstone Status |
| `eda13_bmi_by_target.png` | BMI distribution by Gallstone Status |
| `eda14_glucose_by_target.png` | Glucose distribution by Gallstone Status |
| `eda15_weight_vs_bmi.png` | Weight vs BMI, coloured by Gallstone Status |
| `eda16_tc_vs_ldl.png` | Total Cholesterol vs LDL, coloured by Gallstone Status |
| `eda17_bmi_box_by_target.png` | Boxplot, BMI by Gallstone Status |
| `eda18_glucose_box_by_target.png` | Boxplot, Glucose by Gallstone Status |
| `eda20_pairplot.png` | Pair plot (Age, BMI, Glucose, Total Cholesterol) |
| `eda21_gender_by_target.png` | Gallstone Status by Gender code |
| `eda22_comorbidity_by_target.png` | Gallstone-present rate by comorbidity feature |
| `eda23_bodycomp_by_target.png` | Body-composition boxplots by Gallstone Status |
| `eda24_visceral_by_target.png` | Visceral-fat boxplots by Gallstone Status |
| `eda25_feature_target_corr.png` | Ranked correlation of each feature with Gallstone Status |
| `eda26_bmi_categories.png` | Gallstone-present rate by BMI category |
| `eda27_age_bands.png` | Gallstone-present rate by age band |
| `eda28_glucose_bands.png` | Gallstone-present rate by Glucose band |
| `eda29_cholesterol_bands.png` | Gallstone-present rate by Total Cholesterol band |
| `eda30_binary_by_target.png` | Gallstone-present rate by binary feature value |
| `confusion_matrix.png` | Confusion matrix (test set, n=64) |
| `feature_importance.png` | XGBoost feature importance (gain, top 20) |
| `roc_curve.png` | ROC curve, XGBoost (AUC 0.9286) |
| `learning_curve_xgb.png` | Learning curve, XGBoost (F1 macro) |
### Tables — `outputs/tables/` (20 files)
| File | Content |
|---|---|
| `dataset_summary.csv` | Descriptive statistics (`describe()`) |
| `target_distribution.csv` | Gallstone Status counts and percentages |
| `missing_zero_counts.csv` | Literal NaNs and zero counts per column |
| `outliers_iqr.csv` | IQR outlier counts per feature |
| `correlation_matrix.csv` | Full correlation matrix |
| `group_means_by_target.csv` | Mean per feature, by Gallstone Status, with difference |
| `eda21_gender_by_target.csv` | Crosstab of Gender × Gallstone Status |
| `eda22_comorbidity_by_target.csv` | Gallstone-present rate by comorbidity feature and value |
| `eda25_feature_target_corr.csv` | Ranked correlation of each feature with Gallstone Status |
| `eda26_bmi_categories.csv` | Patient counts and gallstone-present rate by BMI category |
| `eda27_age_bands.csv` | Patient counts and gallstone-present rate by age band |
| `eda28_glucose_bands.csv` | Patient counts and gallstone-present rate by Glucose band |
| `eda29_cholesterol_bands.csv` | Patient counts and gallstone-present rate by Total Cholesterol band |
| `eda30_binary_by_target.csv` | Gallstone-present rate by binary feature and value |
| `model_comparison.csv` | Accuracy, precision, recall, F1, ROC-AUC — XGBoost |
| `cv_table.csv` | 10-fold CV accuracy per fold (on the test set, ) |
| `classification_report.csv` | Precision, recall, F1 per class |
| `feature_importance.csv` | XGBoost feature importance (gain) |
| `learning_curve.csv` | Training / validation F1 by training-set size |
| `rfe_selected_features.csv` | RFE selection flag and ranking for all 38 features |
### Other files in this folder
| File | Content |
|---|---|
| `gallstone-xgboost-87-5.ipynb` | **The new notebook** — 43 code cells, 0 markdown cells, executed, no errors |
| `data/gallstone_.csv` | The dataset (319 rows) |
| `REPORT.md` | This report |
| `README.md` | Short README with how to run and the results table |
---
## 8. Limitations
84.52% figures are the title claim, not numbers read from the file.
They were verified independently here by running the code (Section 5).
2. **RFE was fitted on the full data before the split (source design).**
The 20 selected features were chosen using all 319 patients, including
the 64 test patients, so the test accuracy is slightly optimistic. This
was verified as-is to keep the baseline identical; a clean version
would fit RFE on the training set only.
3. **Cross-validation was computed on the test set (source design).**
`cross_val_score` runs on `X_test, y_test` (n=64), not on held-out
training data, and each of the 10 folds holds only 6–7 patients. The
84.52% mean is therefore noisy (fold scores 0.6667–1.0000, std 0.0989)
and is not a standard CV estimate.
4. **Single small test set.** The test set has only 64 patients. A
different 80/20 split changes the numbers — the split is not
stratified, so class counts in the test set (33 vs 31) are luck of the
seed. No confidence interval is reported for that reason.
5. **Small, single-centre dataset.** 319 patients from one hospital in
Ankara, collected June 2022–June 2023. Results do not generalise to
other populations, hospitals, or time periods without external
validation.
6. **Overfitting.** Training F1 is 1.0 at every learning-curve size while
validation F1 is ~0.77 — the default XGBoost trees memorise the
training data. Regularisation, shallower trees, or fewer estimators
were not tried, because the task was to reproduce the baseline, not
improve it.
7. **No calibration, no threshold tuning, no external test set.** The 0.5
decision threshold was not tuned, and no separate hospital or
population was used to check the model.
8. **Coding quirks.** The target uses the UCI convention 0 = gallstones
present, 1 = absent (the opposite of the usual "1 = disease" coding);
the Gender code meaning is not documented in the dataset file.
9. **Not a medical device.** This is a learning / portfolio notebook. It
must not be used to diagnose gallstone disease or to make treatment
decisions.
---
## 9. How to run
```bash
# 1. Go to this folder
cd 27-gallstone-xgboost-87-5
# 2. Use the project Python environment (xgboost, pandas, matplotlib, seaborn, nbconvert)
~/workspace/venv_nb/bin/python -m nbconvert --to notebook --execute \
gallstone-xgboost-87-5.ipynb \
--output gallstone-xgboost-87-5.ipynb \
--ExecutePreprocessor.timeout=1200
```
The notebook reads `data/gallstone_.csv` (shipped in this folder; originally
downloaded from dataset `xixama/gallstone-dataset-uci`). Running it
regenerates all files under `outputs/figures/` and `outputs/tables/`.
Runtime is a few minutes (the RFE step is the slowest part; on a heavily
loaded VM it took about 10 minutes).
---
