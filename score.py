"""Compare the predictions with what really happened: python score.py (uses TabPFN)."""
import pandas as pd
from sklearn.metrics import roc_auc_score

from predict import predict
from router import Plan

PLAN = Plan(kind="prediction", reason="", clarifying_question="", filters=[],
            aggregation="count", value_column="", group_by="", target="long_stay",
            task="classification", time_column="intake_date",
            leaky_columns=["animal_id", "animal_name"])

if __name__ == "__main__":
    out = predict(pd.read_csv("data/shelter.csv"), PLAN)
    truth = pd.read_csv("data/truth.csv")
    merged = out["predictions"].drop(columns="long_stay", errors="ignore").merge(
        truth, on=["animal_id", "intake_date"])
    actual = merged.long_stay == "yes"
    top = merged.nlargest(20, "probability_yes")
    print("Backtest:", out["backtest"])
    print(f"Real outcome, {len(merged)} animals: ROC AUC "
          f"{roc_auc_score(actual, merged.probability_yes):.3f}")
    print(f"Long stays among the 20 flagged first: {(top.long_stay == 'yes').mean():.0%} "
          f"(all waiting animals: {actual.mean():.0%})")
