"""Independent, chronological fraud experiments for two public benchmark datasets."""

from hashlib import sha256
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score)
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from .evidence import ROOT
from .preprocessing import PROCESSED, read_json, save_json

OUTPUT = ROOT / "artifacts/fraud"


def choose_threshold(labels, scores):
    precision, recall, thresholds = precision_recall_curve(labels, scores)
    f1 = 2 * precision[:-1] * recall[:-1] / np.maximum(precision[:-1] + recall[:-1], 1e-10)
    return float(thresholds[np.argmax(f1)])


def metrics(labels, scores, threshold):
    predicted = scores >= threshold
    return {
        "pr_auc_ap": float(average_precision_score(labels, scores)), "roc_auc": float(roc_auc_score(labels, scores)),
        "precision": float(precision_score(labels, predicted, zero_division=0)),
        "recall": float(recall_score(labels, predicted, zero_division=0)),
        "f1": float(f1_score(labels, predicted, zero_division=0)),
        "confusion": confusion_matrix(labels, predicted, labels=[0, 1]).tolist(),
    }


def experiment(name, target):
    folder = PROCESSED / "fraud" / name
    files = [folder / f"{split}.csv" for split in ("train", "validation", "test")]
    signature = sha256(Path(__file__).read_bytes())
    for file in files:
        signature.update(file.read_bytes())
    report_file = OUTPUT / f"{name}.json"
    prediction_file = OUTPUT / f"{name}-curves.npz"
    model_file = OUTPUT / f"{name}.joblib"
    if report_file.is_file() and prediction_file.is_file() and model_file.is_file():
        cached = read_json(report_file)
        if cached.get("cache_key") == signature.hexdigest():
            with np.load(prediction_file) as scores:
                return cached, scores["truth"], {key: scores[key] for key in scores.files if key != "truth"}
    training, validation, test = (pd.read_csv(file) for file in files)
    x_train = training.drop(columns=target)
    y_train = training[target]
    x_val = validation[x_train.columns]
    x_test = test[x_train.columns]
    numeric = x_train.select_dtypes("number").columns.tolist()
    categories = [column for column in x_train if column not in numeric]
    preprocess = ColumnTransformer([
        ("numeric", make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler()), numeric),
        ("categorical", make_pipeline(SimpleImputer(strategy="most_frequent"),
                                      OneHotEncoder(handle_unknown="ignore", min_frequency=5)), categories),
    ])
    weight = float((y_train == 0).sum() / (y_train == 1).sum())
    models = {
        "prevalence_baseline": DummyClassifier(strategy="prior"),
        "logistic_regression": LogisticRegression(class_weight="balanced", max_iter=800, random_state=42),
        "random_forest": RandomForestClassifier(n_estimators=110, min_samples_leaf=7,
                                                 class_weight="balanced_subsample", n_jobs=4, random_state=42),
        "xgboost": XGBClassifier(n_estimators=115, max_depth=3, learning_rate=.07, subsample=.85, colsample_bytree=.85,
                                 scale_pos_weight=weight, n_jobs=4, eval_metric="aucpr", random_state=42),
    }
    rows, fitted, test_scores = {}, {}, {}
    from sklearn.base import clone

    for label, classifier in models.items():
        model = Pipeline([("preprocessing", clone(preprocess)), ("model", classifier)])
        start = perf_counter()
        model.fit(x_train, y_train)
        fit_seconds = perf_counter() - start
        val_scores = model.predict_proba(x_val)[:, 1]
        predictions = model.predict_proba(x_test)[:, 1]
        threshold = choose_threshold(validation[target], val_scores) if label != "prevalence_baseline" else .5
        rows[label] = {"threshold": threshold, "fit_seconds": fit_seconds,
                       "validation_pr_auc_ap": float(average_precision_score(validation[target], val_scores)),
                       **metrics(test[target], predictions, threshold)}
        fitted[label] = model
        test_scores[label] = predictions

    winner = max((label for label in models if label != "prevalence_baseline"),
                 key=lambda label: rows[label]["validation_pr_auc_ap"])
    best = fitted[winner]
    importance = permutation_importance(best, x_test, test[target], scoring="average_precision",
                                        n_repeats=4, random_state=42)
    impact = dict(sorted(zip(x_test.columns, map(float, importance.importances_mean)),
                         key=lambda item: item[1], reverse=True))
    review = test_scores[winner] >= rows[winner]["threshold"]
    base_row = x_test.iloc[[int(np.argmax(test_scores[winner]))]].copy()
    base_score = float(best.predict_proba(base_row)[0, 1])
    effects = {}
    for column in x_train:
        changed = base_row.copy()
        changed[column] = x_train[column].median() if column in numeric else x_train[column].mode()[0]
        effects[column] = base_score - float(best.predict_proba(changed)[0, 1])
    explanation = dict(sorted(effects.items(), key=lambda item: abs(item[1]), reverse=True)[:6])
    fit_report = {
        "experiment": name, "selected": winner, "metrics": rows, "test_rows": len(test),
        "test_positives": int(test[target].sum()), "features": x_train.columns.tolist(),
        "permutation_ap_drop": impact, "example_score": base_score, "score_change_toward_training_typical": explanation,
        "review_rate": float(review.mean()), "compatible_with_vericlaim": False,
        "cache_key": signature.hexdigest(),
    }
    OUTPUT.mkdir(parents=True, exist_ok=True)
    save_json(report_file, fit_report)
    np.savez_compressed(prediction_file, truth=test[target].to_numpy(), **test_scores)
    joblib.dump({"pipeline": best, "threshold": rows[winner]["threshold"], "features": x_train.columns.tolist(),
                 "target": target}, model_file, compress=3)
    return fit_report, test[target].to_numpy(), test_scores
