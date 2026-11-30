# XGBoost Gallstone Prediction — Gallstone Dataset (UCI)
An ML notebook, with a full 30-cell EDA,
model training and validation.
Training and results are identical to the checked baseline (same RFE feature
selection, same 80/20 split with seed 42, same XGBoost defaults). Only the
variable names were renamed consistently throughout the notebook, and 30 EDA
cells (EDA 1–30) were added. No new models were added and nothing in the
training pipeline was changed.
- **Dataset:** Gallstone Dataset (UCI) — 319 rows, 38 features, target `Gallstone Status` (0 = gallstones present, 161; 1 = gallstones absent, 158)
- **Notebook:** `gallstone-xgboost-87-5.ipynb` (43 code cells, 0 markdown cells, executed, no errors)
- **Full report:** `REPORT.md`
This notebook is unrelated to the user's own gallstone research, which is
not used or cited anywhere in this repo.
## Results (verified, test set n=64, seed 42)
The result matches the 87.5% figure **exactly**.
| Model | Accuracy | Precision (macro) | Recall (macro) | F1 (macro) | ROC-AUC |
|---|---|---|---|---|---|
| XGBoost | **0.8750** | 0.8749 | 0.8749 | 0.8749 | 0.9286 |
Per class: gallstones present (0): precision/recall/F1 0.8788; gallstones
absent (1): 0.8710. Confusion matrix (test, n=64): [[29, 4], [4, 27]].
10-fold CV (on the test set, exactly ): mean **0.8452**,
std 0.0989; fold scores 0.7143, 0.8571, 0.8571, 0.8571, 0.8333, 1.0000,
1.0000, 0.8333, 0.6667, 0.8333. Strongest features (gain): CRP 0.1996,
Total Body Fat Ratio 0.1112, Vitamin D 0.0852.
## Graphs
![Target balance](outputs/figures/eda05_target_balance.png)
![Ranked correlation with target](outputs/figures/eda25_feature_target_corr.png)
![Confusion matrix](outputs/figures/confusion_matrix.png)
![Feature importance](outputs/figures/feature_importance.png)
![ROC curve](outputs/figures/roc_curve.png)
![Learning curve](outputs/figures/learning_curve_xgb.png)
## What's inside
- `gallstone-xgboost-87-5.ipynb` — clean notebook: 43 code cells only (0 markdown cells), 30 EDA code cells (EDA 1–EDA 30),
RFE feature selection (20 features), XGBoost training, validation (CV, confusion matrix, ROC, classification report, learning curve)
- `data/gallstone_.csv` — dataset (319 rows)
- `outputs/figures/` — 26 PNG charts
- `outputs/tables/` — 20 CSV tables (model comparison, CV, classification report, dataset summary, …)
## How to run
```bash
cd 27-gallstone-xgboost-87-5
~/workspace/venv_nb/bin/python -m nbconvert --to notebook --execute \
gallstone-xgboost-87-5.ipynb \
--output gallstone-xgboost-87-5.ipynb \
--ExecutePreprocessor.timeout=1200
```
Runs in a few minutes and regenerates `outputs/figures/` and `outputs/tables/`.
