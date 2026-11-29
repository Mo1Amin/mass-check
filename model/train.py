"""
Mammographic Mass - Benign vs Malignant (UCI dataset, 961 cases)

Cleaning, from the raw UCI file (mammographic_masses.data, "?" = missing):
  * BI-RADS is dropped: it is the radiologist's verdict, so using it would make the
    model copy the doctor (UCI marks it non-predictive). It also has a typo (55).
  * Density is dropped: 91% of masses share one value and its weight is ~0.
    Dropping it keeps 57 more cases that only lacked density.
  * Rows missing Age, Shape or Margin are dropped: 961 -> 887 cases.
    (Cleaned_data.csv dropped every row with any gap: 830 cases. The dropped rows
    were 32% malignant vs 49% overall, so dropping more rows skews the data more.)
  * Shape and Margin are category codes, so they are one-hot encoded, not used as numbers.

Writes model.json, which gui.html reads.

Run:  pip install pandas scikit-learn
      python train.py
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

HERE = Path(__file__).parent
COLUMNS = ["BI-RADS", "Age", "Shape", "Margin", "Density", "Severity"]
NUMERIC = ["Age"]
CATEGORICAL = ["Shape", "Margin"]

raw = pd.read_csv(HERE / "mammographic_masses.data", names=COLUMNS, na_values="?")
df = raw.dropna(subset=NUMERIC + CATEGORICAL).astype({"Shape": int, "Margin": int})
X, y = df[NUMERIC + CATEGORICAL], df["Severity"]
print(f"{len(raw)} raw cases -> {len(df)} kept, {y.mean():.1%} malignant")

model = make_pipeline(
    ColumnTransformer([
        ("num", StandardScaler(), NUMERIC),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
    ]),
    LogisticRegression(max_iter=1000),
)

# Honest numbers: every case is scored by a model that never saw it.
cv = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
proba = cross_val_predict(model, X, y, cv=cv, method="predict_proba")[:, 1]
auc = roc_auc_score(y, proba)


def report(threshold):
    tn, fp, fn, tp = confusion_matrix(y, proba >= threshold).ravel()
    return {
        "threshold": threshold,
        "accuracy": (tp + tn) / len(y),
        "sensitivity": tp / (tp + fn),   # malignant cases caught
        "specificity": tn / (tn + fp),   # benign cases correctly cleared
        "tp": int(tp), "fn": int(fn), "tn": int(tn), "fp": int(fp),
    }


# A screening aid should miss few cancers, so also pick the cut-off that catches 95%.
ths = np.sort(np.unique(proba))
screening_t = float(max(t for t in ths if (proba[y == 1] >= t).mean() >= 0.95))
results = {"auc": auc, "default": report(0.5), "screening": report(screening_t)}
print(f"AUC {auc:.3f}")
for k in ("default", "screening"):
    r = results[k]
    print(f"{k:9s} t={r['threshold']:.3f}  acc {r['accuracy']:.1%}  sens {r['sensitivity']:.1%} "
          f"({r['tp']}/{r['tp'] + r['fn']})  spec {r['specificity']:.1%} ({r['tn']}/{r['tn'] + r['fp']})")

# Fit on everything and export the numbers the browser needs to reproduce predict_proba.
model.fit(X, y)
pre, lr = model[0], model[1]
scaler, onehot = pre.named_transformers_["num"], pre.named_transformers_["cat"]
coef = dict(zip(pre.get_feature_names_out(), lr.coef_[0]))
export = {
    "intercept": float(lr.intercept_[0]),
    "age": {"mean": float(scaler.mean_[0]), "scale": float(scaler.scale_[0]), "coef": float(coef["num__Age"])},
    "shape": {str(int(v)): float(coef[f"cat__Shape_{v}"]) for v in onehot.categories_[0]},
    "margin": {str(int(v)): float(coef[f"cat__Margin_{v}"]) for v in onehot.categories_[1]},
    "metrics": results,
    "n": int(len(df)),
}
(HERE / "model.json").write_text(json.dumps(export, indent=2, default=float))
print("saved model.json")

# Pressing Run on this file (for example in VS Code) also opens the website.
# run.py sets MASSCHECK_NO_SERVE when it calls this file, because it opens the site itself.
if __name__ == "__main__" and os.environ.get("MASSCHECK_NO_SERVE") != "1":
    run_py = next((p for p in (HERE / "run.py", HERE.parent / "run.py") if p.exists()), None)
    if run_py:
        sys.path.insert(0, str(run_py.parent))
        import run
        run.serve()
