"""Run a plan's filters and aggregation in pandas. No generated code is executed."""
import operator

import pandas as pd

OPS = {"==": operator.eq, "!=": operator.ne, ">": operator.gt,
       ">=": operator.ge, "<": operator.lt, "<=": operator.le}


def apply_filters(df: pd.DataFrame, filters) -> pd.DataFrame:
    for f in filters:
        col = df[f.column]
        if f.op == "is_missing":
            mask = col.isna()
        elif f.op == "not_missing":
            mask = col.notna()
        elif f.op == "contains":
            mask = col.astype(str).str.contains(f.value, case=False, regex=False) & col.notna()
        elif pd.api.types.is_bool_dtype(col):
            mask = OPS[f.op](col, f.value.lower() in ("true", "1", "yes"))
        elif pd.api.types.is_numeric_dtype(col):
            mask = OPS[f.op](col, float(f.value))
        else:  # text and ISO dates compare correctly as strings
            mask = OPS[f.op](col.astype(str).str.lower(), f.value.lower()) & col.notna()
        df = df[mask]
    return df


def lookup(df: pd.DataFrame, plan) -> str:
    rows = apply_filters(df, plan.filters)
    if plan.aggregation == "list":
        return f"{len(rows)} matching rows\n{rows.head(20).to_string(index=False)}"
    data = rows.groupby(plan.group_by, dropna=False) if plan.group_by else rows
    if plan.aggregation == "count":
        result = data.size() if plan.group_by else len(rows)
    else:
        result = data[plan.value_column].agg(plan.aggregation)
    if isinstance(result, pd.Series):
        result = result.sort_values(ascending=False).head(20).to_string()
    return f"{plan.aggregation}: {result}\n(computed on {len(rows)} rows)"
