# Gallstone Prediction from Clinical and Body-Composition Features

Predict gallstone status (present vs absent) from 38 clinical, laboratory and body-composition features for 319 patients, plus 5 engineered ratio features, using 7 models.

## Results

| Model | CV accuracy (5-fold) | CV ROC-AUC | Test accuracy | Precision | Recall | F1 | ROC-AUC | Brier |
|---|---|---|---|---|---|---|---|---|
| Calibrated XGBoost | 0.7843 | 0.8382 | 0.8281 | 0.8889 | 0.7500 | 0.8136 | 0.9258 | 0.1200 |
| Calibrated LogReg | 0.7490 | 0.8425 | 0.8281 | 0.8387 | 0.8125 | 0.8254 | 0.9023 | 0.1725 |
| SVM (RBF) | 0.7216 | 0.7985 | 0.7656 | 0.7742 | 0.7500 | 0.7619 | 0.8906 | 0.1427 |
| Random Forest | 0.7451 | 0.8400 | 0.7812 | 0.8000 | 0.7500 | 0.7742 | 0.8887 | 0.1543 |
| Logistic Regression | 0.7451 | 0.8225 | 0.8125 | 0.7941 | 0.8438 | 0.8182 | 0.8887 | 0.1280 |
| XGBoost | 0.7765 | 0.8400 | 0.8281 | 0.9200 | 0.7188 | 0.8070 | 0.8857 | 0.1370 |
| XGBoost (RFE-20) | 0.8000 | 0.8674 | 0.8125 | 0.8846 | 0.7188 | 0.7931 | 0.8828 | 0.1389 |

- Test set: **64 held-out patients** (32 present, 32 absent).
- Honest headline: test accuracy **0.8281** — never 87.5%. Three models tie at 0.8281; the notebook selects by ROC-AUC, so **Calibrated XGBoost (ROC-AUC 0.9258)** is the best model, with the lowest Brier score (0.1200).
- The tree models memorise training (train accuracy 1.0000) while CV accuracy is 0.7451–0.8000 — the overfitting gap is shown next to every score in `REPORT.md`.
- Final live demo in the notebook: **2/3 CORRECT** — sample 2 is WRONG (predicted gallstones absent, true present).

## Data

319 patient records, 39 columns, 0 missing values, 0 duplicates. Target is almost perfectly balanced: 161 present (50.47%), 158 absent (49.53%). Strongest single signals: Vitamin D correlates −0.355 with gallstone status, CRP 0.282, Lean Mass −0.226, Total Body Fat Ratio 0.225. CRP is also the top XGBoost feature (importance 0.0962), followed by BMI (0.0576) and AST (0.0484).

![Correlation heatmap, 38 features + target](figures/correlation-heatmap.png)

![Top 10 features by correlation with Gallstone Status](figures/top10-correlation.png)

![Confusion matrix, Calibrated XGBoost, test set](figures/confusion-matrix.png)

![ROC curves on the held-out test set, all models](figures/roc-curves.png)

![XGBoost feature importance, top 15](figures/feature-importance.png)

## Files

- `27-gallstone-xgboost-87-5-github.ipynb` — the full analysis, 30 code cells, executed with stored outputs (0 errors). Loads the local `gallstone_.csv`, engineers 5 ratio features, runs RFE, trains 7 models, validates and evaluates.
- `REPORT.md` — the complete report: gap, innovation, methodology, dataset, results, validation, prediction demo, future plan, references, and rerun notes.
- `figures/` — the notebook's own plot outputs: correlation heatmap, top-10 correlation, boxplots, histograms, confusion matrix, ROC curves, feature importance, learning curve.

## Rerunning

Python 3.12 with NumPy, pandas, Matplotlib, Seaborn, scikit-learn and XGBoost. Place `gallstone_.csv` in the same folder as the notebook and run it top to bottom — it regenerates `results_summary.csv`. All random seeds are fixed (`random_state=42`), so a rerun gives the same numbers. Note: one test row is 1.6% of accuracy (n = 64).
