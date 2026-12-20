# Employee Attrition Prediction – Logistic Regression in PyTorch

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-Logistic%20Regression-EE4C2C?logo=pytorch&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-preprocessing%20%26%20metrics-F7931E?logo=scikitlearn&logoColor=white)
![Jupyter](https://img.shields.io/badge/Notebook-Jupyter-F37626?logo=jupyter&logoColor=white)

This project predicts whether an employee will **leave** or **stay**, and finds out **which factors drive attrition**. It uses a logistic regression model built from scratch in PyTorch.

The project follows the standard PyTorch classification workflow (data → model → training loop → evaluation → improvement) and applies it to a real tabular HR dataset of **74,610 employees** with **22 features**.

---

## Results at a glance

| Metric (test set, 14,922 employees) | Value |
|---|---|
| **Accuracy** | **73.74%** (baseline: 52.53%) |
| **ROC-AUC** | **0.829** |
| Precision / Recall for "Left" (threshold 0.5) | 0.727 / 0.716 |
| Recall for "Left" (threshold 0.4) | **0.814** |
| scikit-learn `LogisticRegression` (cross-check) | 73.76% accuracy, 0.829 ROC-AUC |

<p align="center">
  <img src="images/roc_curve.png" width="38%" alt="ROC curve">
  <img src="images/confusion_matrix.png" width="45%" alt="Confusion matrix">
</p>

---

## Key findings

<p align="center">
  <img src="images/feature_weights.png" width="70%" alt="Logistic regression feature weights">
</p>

| Pushes towards **staying** | Pushes towards **leaving** | Little to no effect |
|---|---|---|
| Higher **Job Level** (strongest factor) | Being **Single** (compared with Divorced) | Monthly Income |
| **Remote Work** | Long **Distance from Home** | Job Role |
| Good **Work-Life Balance** | **Overtime** | Company Tenure |
| Good **Company Reputation** | | Employee Recognition |
| More **Promotions** and **Dependents** | | |

- Entry-level employees leave at **63%**, compared with **20%** for senior employees.
- Remote workers leave at **25%**, compared with **53%** for on-site employees.
- Monthly income barely matters once the other factors are taken into account.
- Lowering the decision threshold from 0.5 to 0.4 catches **696 more leavers** with almost no loss in accuracy.

> These are associations in this dataset, not proven causes.

---

## Exploratory data analysis

<p align="center">
  <img src="images/attrition_distribution.png" width="40%" alt="Attrition distribution">
  <img src="images/correlation_heatmap.png" width="48%" alt="Correlation heatmap">
</p>

**Attrition rate for every categorical feature.** Red bars are above the overall rate of 47.5%.

<p align="center">
  <img src="images/attrition_rate_by_category.png" width="95%" alt="Attrition rate by category">
</p>

**Numeric features: Stayed vs Left**

<p align="center">
  <img src="images/numeric_distributions.png" width="95%" alt="Numeric feature distributions">
</p>

---

## Approach

| Step | What was done |
|---|---|
| 1. Load and inspect | Checked shape, data types, target balance and missing values |
| 2. Clean and explore | Dropped `Employee ID`; visualized distributions, attrition rates and correlations |
| 3. Encode | Target → 0/1. Binary features → 0/1. Ordered categories → 0, 1, 2…. Job Role and Marital Status → one-hot |
| 4. Split | 80/20 stratified train/test split |
| 5. Impute and scale | Median imputation and `StandardScaler`, both fitted **on the training set only** |
| 6. Model | `nn.Linear(26, 1)`: a single layer, so a true logistic regression (27 parameters) |
| 7. Loss and optimizer | `BCEWithLogitsLoss` with SGD (`lr = 0.1`) |
| 8. Train | 1,000 epochs, full batch |
| 9. Evaluate | Accuracy, confusion matrix, precision, recall, F1 and ROC-AUC |
| 10. Interpret | Weights and odds ratios for each feature |
| 11. Improve | Threshold tuning, L2 regularization, scikit-learn cross-check, saving the model |

### Training

<p align="center">
  <img src="images/loss_curves.png" width="48%" alt="Loss curves">
  <img src="images/threshold_tuning.png" width="48%" alt="Threshold tuning">
</p>

The loss converges after about 300 epochs, and the train and test curves overlap, so there is no overfitting.

---

## Project structure

```
employee-attrition-logistic-regression-pytorch/
├── Employee_Attrition_Logistic_Regression_PyTorch.ipynb   # full workflow, with outputs
├── data/
│   └── README.md            # where to place Employee_data.csv
├── images/                  # charts used in this README
├── requirements.txt
├── .gitignore
└── README.md
```

Running the notebook also creates a `models/` folder containing:
- `logreg_attrition.pth`: the trained weights
- `preprocessing.joblib`: the encoding maps, medians, scaler and feature order

---

## How to run

**Option 1: Google Colab**
1. Open the notebook in Colab.
2. Upload `Employee_data.csv` to `/content/`.
3. Run all cells.

**Option 2: Locally**
```bash
git clone https://github.com/<your-username>/employee-attrition-logistic-regression-pytorch.git
cd employee-attrition-logistic-regression-pytorch
pip install -r requirements.txt
jupyter notebook Employee_Attrition_Logistic_Regression_PyTorch.ipynb
```
Place the dataset at `data/Employee_data.csv`. Then, in the first cell of Step 1, change the path from `/content/Employee_data.csv` to `data/Employee_data.csv`.

---

## Dataset

The dataset has 74,610 employee records with 22 features and the target `Attrition` (Stayed / Left).

| Type | Features |
|---|---|
| Numeric | Age, Years at Company, Monthly Income, Number of Promotions, Distance from Home, Number of Dependents, Company Tenure (In Months) |
| Binary | Gender, Overtime, Remote Work, Leadership Opportunities, Innovation Opportunities |
| Ordered | Work-Life Balance, Job Satisfaction, Performance Rating, Education Level, Job Level, Company Size, Company Reputation, Employee Recognition |
| Unordered | Job Role, Marital Status |

---

## Limitations and next steps

- **Linear model:** each feature gets one straight-line effect. It cannot capture the U-shaped Job Satisfaction pattern (both *Low* and *Very High* satisfaction leave at 53%) or interactions between features.
- **Next steps:**
  - a neural network with hidden layers and non-linear activations
  - tree-based models such as Random Forest or XGBoost
  - feature engineering, such as interaction terms
- **Fairness:** features such as Gender and Marital Status are predictive here, but they should not be used to make decisions about individual employees.

---

## Tech stack

Python · PyTorch · pandas · NumPy · scikit-learn · Matplotlib · Seaborn · Jupyter
