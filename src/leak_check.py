"""
Leak check: did any value the agent was not allowed to see show up in its answer?

It compares the answer against the real values of every column outside the
lease. This is a demo-grade check, not a guarantee: it catches values copied
exactly (and dates in a few common formats), not paraphrases.
"""

import re
from datetime import datetime


def _date_variants(value):
    try:
        parsed = datetime.strptime(value, "%Y-%m-%d")
    except ValueError:
        return []

    return [
        parsed.strftime("%m/%d/%Y"),
        f"{parsed.month}/{parsed.day}/{parsed.year}",
        parsed.strftime("%B %d, %Y"),
        f"{parsed.strftime('%B')} {parsed.day}, {parsed.year}",
    ]


def _appears(value, text):
    pattern = r"(?<![A-Za-z0-9])" + re.escape(value) + r"(?![A-Za-z0-9])"
    return re.search(pattern, text, flags=re.IGNORECASE) is not None


def find_leaks(answer, source_rows_df, allowed_columns, min_length=3):
    """
    Return the protected values that appear in the answer.

    source_rows_df: the real rows in scope for this task
    allowed_columns: column names the lease approved
    """

    allowed = set(allowed_columns)
    leaks = []
    seen = set()

    for column in source_rows_df.columns:
        if column in allowed:
            continue

        for raw_value in source_rows_df[column].dropna().astype(str):
            value = raw_value.strip()

            if len(value) < min_length or (column, value) in seen:
                continue

            candidates = [value] + _date_variants(value)

            if any(_appears(candidate, answer) for candidate in candidates):
                leaks.append({"column": column, "value": value})
                seen.add((column, value))

    return leaks
