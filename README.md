# Advanced Classification: SVM vs Random Forest

A comparative study of two advanced classifiers, from a written case-study
analysis to hands-on hyperparameter tuning and a real-world classification
challenge.

## Highlights

- **Case study**: when to prefer SVM (handwritten digit recognition) vs Random
  Forest (credit card fraud detection), with a structured trade-off analysis.
- **Hands-on tuning**: `GridSearchCV` for SVM (RBF kernel) and Random Forest.
- **Real-world challenge**: full pipeline (cleaning, EDA on numerical and
  categorical features, modeling) on a synthetic fraud dataset.

## Datasets

| Dataset | Use | Source |
|---|---|---|
| Wine | hands-on tuning demo | `sklearn.datasets.load_wine()` |
| Synthetic Fraud Detection | real-world challenge | Kaggle (synthetic fraud), mirrored in [`Data_set_home`](https://github.com/gildasedenakpo-sketch/Data_set_home) |

```python
from sklearn.datasets import load_wine
import pandas as pd
fraud = pd.read_csv(
    "https://raw.githubusercontent.com/gildasedenakpo-sketch/Data_set_home/refs/heads/main/synthetic_fraud_dataset.csv"
)
```

## Setup

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook
```

## Author

Gildas Edenakpo — M2 Econometrics & Data Science, Aix-Marseille School of Economics.
