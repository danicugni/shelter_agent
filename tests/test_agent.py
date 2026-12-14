"""Offline tests: a scripted LLM and a scikit-learn stand-in replace the two APIs."""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parents[1]))

from agent import answer
from lookup import lookup
from predict import CannotPredict, predict, prepare
from prepare_data import build
from router import Plan


def plan(**changes) -> Plan:
    base = dict(kind="prediction", reason="r", clarifying_question="", filters=[],
                aggregation="count", value_column="", group_by="", target="y",
                task="classification", time_column="day", leaky_columns=[])
    return Plan(**{**base, **changes})


class StandIn:
    def __init__(self, task):
        self.task = task

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        self.columns, self.mean = list(X.columns), None
        if self.task == "regression":
            self.mean = y.mean()
        return self

    def predict_proba(self, X):
        p = np.clip(X["x"].to_numpy(), 0.05, 0.95)
        return np.column_stack([1 - p, p])

    def predict(self, X, output_type="mean", quantiles=None):
        values = X["x"].to_numpy() * 10
        return [values - 1, values, values + 1] if quantiles else values


@pytest.fixture
def table():
    x = np.random.default_rng(0).random(300)
    df = pd.DataFrame({"day": range(300), "x": x, "noise": 1.0 * (np.arange(300) % 7),
                       "after": x, "y": np.where(x > 0.5, "yes", "no")})
    df.loc[280:, ["y", "after"]] = None
    return df


def test_column_filled_only_afterwards_is_dropped(table):
    assert "after" not in prepare(table, plan()).X_train


def test_prediction_is_ranked_and_backtested(table):
    out = predict(table, plan(), make_model=StandIn)
    assert len(out["predictions"]) == 20
    assert out["predictions"]["probability_yes"].is_monotonic_decreasing
    assert out["backtest"]["beats_baseline"]
    assert out["drivers"][0] == "x"


def test_regression_returns_an_interval(table):
    table["y"] = (table["x"] * 10).where(table["y"].notna())
    result = predict(table, plan(task="regression"), make_model=StandIn)["predictions"]
    assert (result.low_10 < result.high_90).all()


def test_refuses_when_data_is_too_small(table):
    with pytest.raises(CannotPredict):
        prepare(table.iloc[260:], plan())


def test_lookup_uses_filters(table):
    out = lookup(table, plan(filters=[{"column": "day", "op": "<", "value": "10"}]))
    assert out.startswith("count: 10")


def test_impossible_question_never_reaches_a_model(table):
    response = SimpleNamespace(stop_reason="end_turn", parsed_output=plan(kind="impossible"))
    client = SimpleNamespace(messages=SimpleNamespace(parse=lambda **_: response))
    assert answer(client, "?", table) == "[impossible] r"


def test_data_preparation_does_not_see_the_future():
    raw = pd.DataFrame({c: "a" for c in ["animal_id", "animal_name", "sex", "primary_color",
        "intake_condition", "intake_type", "intake_subtype", "jurisdiction"]}, index=range(3))
    raw["animal_type"] = "dog"
    raw["dob"] = "2020-01-01"
    raw["intake_date"] = ["2024-01-01", "2024-09-20", "2024-09-20"]
    raw["outcome_date"] = ["2024-01-05", "2024-12-20", "2024-09-25"]
    table, truth = build(raw)
    assert table.long_stay.tolist()[0] == "no" and pd.isna(table.long_stay.iloc[1])
    assert len(table) == 2 and truth.long_stay.tolist() == ["yes"]
