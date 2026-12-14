"""Turn raw Long Beach shelter records into "what the staff knew on a given date".

data/shelter.csv  one row per dog, cat or rabbit; long_stay is empty for recent arrivals
data/truth.csv    what really happened to those arrivals (never shown to the agent)
"""
from pathlib import Path

import pandas as pd

URL = ("https://raw.githubusercontent.com/rfordatascience/tidytuesday/main/"
       "data/2025/2025-03-04/longbeach.csv")

# Default: same as original code. Can be overridden via CONFIG_SHELTER_TODAY env var.
_TODAY_DEFAULT = pd.Timestamp("2024-10-01")


def build(raw: pd.DataFrame, today: pd.Timestamp | None = None, days: int | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    today = today or _TODAY_DEFAULT
    days = days or 30

    df = raw[raw.animal_type.isin(["dog", "cat", "rabbit"])].copy()
    intake = pd.to_datetime(df.intake_date)
    outcome = pd.to_datetime(df.outcome_date)
    age = (intake - pd.to_datetime(df.dob, errors="coerce")).dt.days / 365.25
    df["age_years"] = age.where(age >= 0).round(1)

    # The recorded sex is the "altered" one: neutering can happen after intake,
    # so keeping it would leak the future into the model.
    df["sex"] = df.sex.map({"Male": "male", "Neutered": "male",
                            "Female": "female", "Spayed": "female"}).fillna("unknown")

    stayed = (outcome.fillna(pd.Timestamp.max) - intake).dt.days > days
    old_enough = intake <= today - pd.Timedelta(days, unit="D")  # label is fully known
    waiting = (intake > today - pd.Timedelta(days, unit="D")) & (intake <= today) & ~(outcome <= today)
    df["long_stay"] = stayed.map({True: "yes", False: "no"}).where(old_enough)

    # Only facts known at intake: no outcome columns.
    columns = ["animal_id", "animal_name", "animal_type", "sex", "age_years", "primary_color",
               "intake_date", "intake_condition", "intake_type", "intake_subtype",
               "jurisdiction", "long_stay"]
    table = df.loc[old_enough | waiting, columns]
    truth = df.loc[waiting, ["animal_id", "intake_date"]].assign(
        long_stay=stayed[waiting].map({True: "yes", False: "no"}))
    return table, truth


if __name__ == "__main__":
    out = Path(__file__).parent / "data"
    out.mkdir(exist_ok=True)
    table, truth = build(pd.read_csv(URL))
    table.to_csv(out / "shelter.csv", index=False)
    truth.to_csv(out / "truth.csv", index=False)
    print(f"{table.long_stay.notna().sum()} past animals, {len(truth)} waiting")