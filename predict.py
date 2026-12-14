"""Check the data, backtest against a naive baseline, then predict with TabPFN."""
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, mean_absolute_error, roc_auc_score

from lookup import apply_filters

from config import (
    MIN_TRAIN,
    MAX_TRAIN,
    MAX_CLASSES,
    EXPLAIN_ROWS,
    ENABLE_BACKTEST,
    ENABLE_INFLUENTIAL_COLUMNS,
)


MODEL_PATH = "v4_default"


class CannotPredict(Exception):
    """The data does not support an honest prediction."""


def tabpfn(task: str):
    from tabpfn_client import TabPFNClassifier, TabPFNRegressor

    cls = TabPFNClassifier if task == "classification" else TabPFNRegressor
    return cls(model_path=MODEL_PATH)


@dataclass
class Prepared:
    X_train: pd.DataFrame
    y_train: pd.Series
    X_new: pd.DataFrame
    new_rows: pd.DataFrame
    notes: list[str]


def prepare(df: pd.DataFrame, plan) -> Prepared:
    if plan.target not in df.columns:
        raise CannotPredict(f"There is no column called '{plan.target}'.")
    labeled = df[df[plan.target].notna()]
    new_rows = apply_filters(df[df[plan.target].isna()], plan.filters)
    if new_rows.empty:
        raise CannotPredict(f"No row has an empty '{plan.target}', so there is nothing to predict.")
    if len(labeled) < MIN_TRAIN:
        raise CannotPredict(f"Only {len(labeled)} labeled rows; at least {MIN_TRAIN} are needed.")

    notes = []
    if plan.time_column:
        labeled = labeled.sort_values(plan.time_column, kind="stable")
    if len(labeled) > MAX_TRAIN:
        labeled = labeled.tail(MAX_TRAIN) if plan.time_column else labeled.sample(MAX_TRAIN, random_state=0)
        notes.append(f"Used {MAX_TRAIN:,} training rows.")

    y = labeled[plan.target]
    if plan.task == "classification":
        if not 2 <= y.nunique() <= MAX_CLASSES:
            raise CannotPredict(f"'{plan.target}' has {y.nunique()} classes; need 2 to {MAX_CLASSES}.")
        y = y.astype(str)
    else:
        y = pd.to_numeric(y)

    drop = {plan.target, *plan.leaky_columns} & set(df.columns)
    for name in df.columns.drop(list(drop)):
        # Filled in the past but never for the rows to predict: a likely leak.
        if new_rows[name].isna().all() and labeled[name].notna().any():
            drop.add(name)
        elif labeled[name].nunique() <= 1:
            drop.add(name)
    features = [c for c in df.columns if c not in drop]
    if not features:
        raise CannotPredict("No usable input column is left.")
    notes.append(f"Ignored columns: {', '.join(sorted(drop - {plan.target})) or 'none'}.")
    X_train, X_new = labeled[features].copy(), new_rows[features].copy()
    if plan.time_column in features and not pd.api.types.is_numeric_dtype(X_train[plan.time_column]):
        for X in (X_train, X_new):  # dates as day numbers, so that order is visible
            X[plan.time_column] = (pd.to_datetime(X[plan.time_column]) - pd.Timestamp(0)).dt.days
    return Prepared(X_train, y, X_new, new_rows, notes)


def backtest(data: Prepared, plan, make_model) -> dict:
    """Hide the most recent 20% (random 20% without dates) and score the model on it."""
    X, y = data.X_train, data.y_train
    if not plan.time_column:
        order = np.random.default_rng(0).permutation(len(X))
        X, y = X.iloc[order], y.iloc[order]
    cut = int(len(X) * 0.8)
    X_fit, X_val, y_fit, y_val = X.iloc[:cut], X.iloc[cut:], y.iloc[:cut], y.iloc[cut:]
    if plan.task == "classification" and y_fit.nunique() < 2:
        raise CannotPredict("The older data contains a single class, so it cannot be tested.")

    report: dict = {"tested_on": len(X_val), "split": "by time" if plan.time_column else "random"}

    model = make_model(plan.task).fit(X_fit, y_fit)

    if plan.task == "regression":
        report["metric"] = "mean absolute error (lower is better)"
        report["model"] = mean_absolute_error(y_val, model.predict(X_val))
        report["baseline"] = mean_absolute_error(y_val, np.full(len(y_val), y_fit.median()))
        report["beats_baseline"] = report["model"] < report["baseline"]
        return report

    proba = model.predict_proba(X_val)
    classes = list(model.classes_)
    if len(classes) == 2 and y_val.nunique() == 2:
        truth = (y_val == classes[1]).astype(int)
        report["metric"] = "ROC AUC (0.5 = guessing)"
        report["model"] = roc_auc_score(truth, proba[:, 1])
        report["baseline"] = 0.5
        rate = (y_fit == classes[1]).mean()
        report["beats_baseline"] = bool(
            report["model"] > 0.55
            and brier_score_loss(truth, proba[:, 1]) < brier_score_loss(truth, np.full(len(truth), rate))
        )
    else:
        report["metric"] = "accuracy"
        report["model"] = float((model.predict(X_val) == y_val.to_numpy()).mean())
        report["baseline"] = float((y_val == y_fit.mode()[0]).mean())
        report["beats_baseline"] = report["model"] > report["baseline"]
    return report


def influential_columns(model, X: pd.DataFrame, task: str, top: int = 3) -> list[str]:
    """Shuffle one column at a time and see how much the predictions move.

    All shuffled copies go in ONE predict call, so the training set is processed once.
    """
    sample = X.sample(min(EXPLAIN_ROWS, len(X)), random_state=0)
    rng = np.random.default_rng(0)
    copies = [sample]
    for name in X.columns:
        shuffled = sample.copy()
        shuffled[name] = X[name].sample(len(sample), replace=True, random_state=rng).to_numpy()
        copies.append(shuffled)
    big = pd.concat(copies, ignore_index=True)
    out = model.predict_proba(big) if task == "classification" else model.predict(big)
    blocks = np.split(np.asarray(out), len(copies))
    change = {name: np.abs(block - blocks[0]).mean() for name, block in zip(X.columns, blocks[1:])}
    return sorted(change, key=change.get, reverse=True)[:top]


def predict(df: pd.DataFrame, plan, make_model=tabpfn) -> dict:
    data = prepare(df, plan)
    report = backtest(data, plan, make_model)
    model = make_model(plan.task).fit(data.X_train, data.y_train)
    result = data.new_rows.dropna(axis=1, how="all").copy()

    if plan.task == "regression":
        low, mid, high = model.predict(data.X_new, output_type="quantiles", quantiles=[0.1, 0.5, 0.9])
        result["low_10"], result["estimate"], result["high_90"] = low, mid, high
        result = result.sort_values("estimate", ascending=False)
    else:
        proba = model.predict_proba(data.X_new)
        classes = [str(c) for c in model.classes_]
        if len(classes) == 2:
            result[f"probability_{classes[1]}"] = proba[:, 1]
            result = result.sort_values(f"probability_{classes[1]}", ascending=False)
        else:
            result["prediction"] = np.array(classes)[proba.argmax(axis=1)]
            result["confidence"] = proba.max(axis=1)

    drivers: list[str] = []
    if ENABLE_INFLUENTIAL_COLUMNS:
        drivers = influential_columns(model, data.X_train, plan.task)

    return {
        "predictions": result,
        "backtest": report,
        "drivers": drivers,
        "notes": data.notes,
    }