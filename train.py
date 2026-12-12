import json
import warnings

import joblib
import numpy as np
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import (GridSearchCV, RepeatedStratifiedKFold, cross_val_score,
                                     train_test_split)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from src.model import FEATURES, METRICS_PATH, MODEL_PATH, TARGET, build_model, load_data

SEED = 42
GRID = {"n_estimators": [50, 100, 200, 300], "learning_rate": [0.1, 0.3, 0.5, 1.0]}


def report(model, X, y):
    p = model.predict(X)
    return {"accuracy": accuracy_score(y, p), "precision": precision_score(y, p),
            "recall": recall_score(y, p), "f1": f1_score(y, p),
            "roc_auc": roc_auc_score(y, model.predict_proba(X)[:, 1]),
            "confusion_matrix": confusion_matrix(y, p).tolist()}


def main():
    warnings.filterwarnings("ignore")
    df = load_data()
    X, y = df[FEATURES], df[TARGET]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=SEED)

    baselines = {
        "Single stump": build_model(n_estimators=1),
        "Decision tree": DecisionTreeClassifier(random_state=SEED),
        "Logistic regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
    }
    comparison = {n: float(cross_val_score(m, X_tr, y_tr, cv=cv).mean())
                  for n, m in baselines.items()}

    gs = GridSearchCV(build_model(), GRID, cv=cv, scoring="accuracy", n_jobs=-1).fit(X_tr, y_tr)
    best = gs.best_estimator_
    comparison["AdaBoost (tuned)"] = float(gs.best_score_)

    # Deployed form: AdaBoost with calibrated probabilities, so the percentage shown is meaningful.
    deployed = CalibratedClassifierCV(clone(best), method="sigmoid", cv=5).fit(X_tr, y_tr)
    test = report(deployed, X_te, y_te)
    train_acc = accuracy_score(y_tr, deployed.predict(X_tr))
    print("CV accuracy:", {k: round(v, 4) for k, v in comparison.items()})
    print("best params:", gs.best_params_, "train acc:", round(train_acc, 4))
    print("test:", {k: (round(v, 4) if k != "confusion_matrix" else v) for k, v in test.items()})

    final = CalibratedClassifierCV(clone(best), method="sigmoid", cv=5).fit(X, y)
    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump(final, MODEL_PATH)

    stats = {c: {"min": float(X[c].min()), "max": float(X[c].max()),
                 "benign_median": float(X[y == 0][c].median()),
                 "malignant_median": float(X[y == 1][c].median())} for c in FEATURES}
    METRICS_PATH.write_text(json.dumps({
        "best_params": gs.best_params_, "cv_accuracy": comparison, "train_accuracy": train_acc,
        "test": test, "rows": len(df), "test_rows": len(X_te), "feature_stats": stats},
        indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o)))


if __name__ == "__main__":
    main()
