"""Turn raw Long Beach shelter records into "what the staff knew on a given date".

data/shelter.csv  one row per dog, cat or rabbit; long_stay is empty for recent arrivals
data/truth.csv    what really happened to those arrivals (never shown to the agent)
"""
from pathlib import Path
import ssl

import pandas as pd

URL = ("https://raw.githubusercontent.com/rfordatascience/tidytuesday/main/"
       "data/2025/2025-03-04/longbeach.csv")

# Default: same as original code. Can be overridden via CONFIG_SHELTER_TODAY env var.
# Note: SSL verification may need to be disabled in some environments.
_TODAY_DEFAULT = pd.Timestamp("2024-10-01")


def _get_url(url: str, timeout: int = 30) -> bytes:
    """Download URL content, handling SSL verification issues."""
    import urllib.request
    import ssl
    ctx = ssl.create_default_context()
    ctx.check_hostname = False
    ctx.verify_mode = ssl.CERT_NONE
    try:
        with urllib.request.urlopen(url, context=ctx, timeout=timeout) as response:
            return response.read()
    except ssl.SSLCertVerificationError:
        # Retry with verification disabled
        ctx = ssl.create_default_context()
        ctx.check_hostname = False
        ctx.verify_mode = ssl.CERT_NONE
        with urllib.request.urlopen(url, context=ctx, timeout=timeout) as response:
            return response.read()
    except Exception:
        raise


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
    import urllib.request
    import ssl
    ctx = ssl.create_default_context()
    ctx.check_hostname = False
    ctx.verify_mode = ssl.CERT_NONE
    try:
        data = urllib.request.urlopen(
            "https://raw.githubusercontent.com/rfordatascience/tidytuesday/main/data/2025/2025-03-04/longbeach.csv",
            context=ctx, timeout=30
        ).read()
    except Exception:
        data = urllib.request.urlopen(
            "https://raw.githubusercontent.com/rfordatascience/tidytuesday/main/data/2025/2025-03-04/longbeach.csv", timeout=30
        ).read()
    table, truth = build(pd.read_csv(urllib.request.urlopen("https://raw.githubusercontent.com/rfordatascience/tidytuesday/main/data/2025/2025-03-04/longbeach.csv", context=ctx, timeout=30)))
    out = Path(__file__).parent / "data"
    out.mkdir(exist_ok=True)
    table.to_csv(out / "shelter.csv", index=False)
    truth.to_csv(out / "truth.csv", index=False)
    print(f"{table.long_stay.notna().sum()} past animals, {len(truth)} waiting")