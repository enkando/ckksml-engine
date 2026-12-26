"""Runs ckksml end to end on the installed engine, at full security: encrypted predictions of three models."""

import numpy as np
from ckksml import CKKSParams
from ckksml.sklearn import SVC, LogisticRegression, RandomForestClassifier
from sklearn.datasets import load_breast_cancer
from sklearn.preprocessing import StandardScaler

X, y = load_breast_cancer(return_X_y=True)
X = StandardScaler().fit_transform(X)
params = CKKSParams(backend="ckksml-engine")

for model, method in (
    (LogisticRegression(ckks_params=params), "decision_function"),
    (SVC(ckks_params=params), "decision_function"),
    (RandomForestClassifier(n_estimators=4, max_depth=3, random_state=0, ckks_params=params), "predict_proba"),
):
    predict = getattr(model.fit(X, y).compile(X), method)
    error = float(np.abs(predict(X[:16], fhe="simulate") - predict(X[:16], fhe="execute")).max())
    print(f"{type(model).__name__}: max |execute - simulate| = {error:.1e}")
    assert error < 1e-4, error
