from pathlib import Path

import pandas as pd
from sklearn.ensemble import AdaBoostClassifier
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "breast_cancer.csv"
MODEL_PATH = ROOT / "models" / "model.joblib"
METRICS_PATH = ROOT / "models" / "metrics.json"

TARGET = "malignant"
# Ten cell-nucleus measurements, each recorded as mean, standard error and worst (largest) value.
MEASURES = ["radius", "texture", "perimeter", "area", "smoothness", "compactness",
            "concavity", "concave points", "symmetry", "fractal_dimension"]
FEATURES = [f"{m}_{s}" for s in ("mean", "se", "worst") for m in MEASURES]


def load_data(path=DATA_PATH):
    df = pd.read_csv(path)
    df[TARGET] = (df["diagnosis"] == "M").astype(int)
    return df[FEATURES + [TARGET]]


def build_model(**params):
    """AdaBoost over depth-1 trees (stumps): each round focuses on the samples the previous
    stumps got wrong."""
    return AdaBoostClassifier(estimator=DecisionTreeClassifier(max_depth=1, random_state=42),
                              random_state=42, **params)


def predict_malignant(model, values):
    row = pd.DataFrame([values])[FEATURES]
    return float(model.predict_proba(row)[0, 1])
