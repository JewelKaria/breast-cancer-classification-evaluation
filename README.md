# Breast Cancer Classification – Evaluation Metrics & Handling Imbalanced Data

**Author:** Jewel Kariya  
AI & ML Internship – Task 4. Moves from regression to **binary classification**: predict whether a tumour is malignant or benign,
evaluate it with the right metrics (not just accuracy), and handle class imbalance.
*Educational project, not a medical device.*

## Key results (114 test patients; malignant = positive class)

| Model | CV F1 (5-fold) | Test Recall | Test Precision | Test F1 | ROC-AUC |
|---|---|---|---|---|---|
| **Logistic Regression, tuned (final)** | **0.967 ± 0.020** | **0.976** | **0.976** | **0.976** | **0.997** |
| Logistic Regression (baseline) | 0.964 ± 0.021 | 0.929 | 0.975 | 0.951 | 0.996 |
| Random Forest (extra) | 0.949 ± 0.021 | 0.905 | 1.000 | 0.950 | 0.994 |
| Decision Tree, tuned | 0.938 ± 0.030 | 0.833 | 0.897 | 0.864 | 0.908 |
| Decision Tree, no limits | 0.896 ± 0.045 | 0.905 | 0.905 | 0.905 | 0.925 |

Final model on the test set: **1 missed cancer, 1 false alarm** out of 114 patients.

![Final model](outputs/fig_final_model.png)

## What this project shows
1. **Confusion matrix** (TP / TN / FP / FN) and why a missed cancer is the costly error
2. **Precision, recall, F1** and which one matters for medical diagnosis (recall of the malignant class)
3. **ROC curve, AUC and precision-recall curves**
4. **Imbalance handling:** class weights and threshold tuning, tested on a deliberately imbalanced version (6.5 % malignant), where a model that always says "benign" scores 93.5 % accuracy with zero recall
5. **Model comparison:** Logistic Regression vs. Decision Tree (overfitting, stability vs. interpretability) plus Random Forest; hyper-parameter tuning with `GridSearchCV`
6. **Final model decision** with honest caveats (small test set, single-source data)

## Files
```
├── AI_ML_Task4_Classification_Evaluation.ipynb   # main notebook
├── Task4_Report.pdf                              # 3-page report (metric selection, imbalance handling, final decision)
├── make_report.py                                # rebuilds the PDF from the notebook results
├── outputs/                                      # best_model.joblib, model_comparison.csv, results.json, figures
└── requirements.txt
```
The dataset is built into scikit-learn (`load_breast_cancer`), so no download is needed.

## Run
```bash
pip install -r requirements.txt
jupyter notebook AI_ML_Task4_Classification_Evaluation.ipynb     # run all cells (under 1 minute)
python make_report.py                                            # optional: rebuild the PDF
```

Use the saved model:
```python
import joblib
from sklearn.datasets import load_breast_cancer
import pandas as pd
data = load_breast_cancer()
X = pd.DataFrame(data.data, columns=data.feature_names)
model = joblib.load("outputs/best_model.joblib")
print(model.predict_proba(X.iloc[[0]])[0, 1])      # probability that the tumour is malignant
```
