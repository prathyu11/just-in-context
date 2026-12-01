import re
import pandas as pd


def load_sample_context_data(data_path="data/sample_claim_records.csv"):
    """
    Load synthetic sample context records.

    This represents the business data an AI agent might request.
    """

    return pd.read_csv(data_path)


def extract_column_from_field_ref(field_ref):
    """
    Convert table.column into column.

    Example:
    claims.claim_status -> claim_status
    """

    return field_ref.split(".")[-1]


def extract_claim_id_from_task(user_task):
    """
    Extract a claim ID like CLM-1001 from the user task.
    """

    match = re.search(r"CLM-\d+", user_task)

    if match:
        return match.group(0)

    return None


def build_leased_context_preview(lease, source_df, user_task=None, max_rows=None):
    """
    Build the safe context package that would be sent to the AI agent.

    Only approved fields are included.
    If the user task references a specific claim ID, the context is narrowed
    to that claim.
    """

    approved_columns = []

    for field in lease["approved_fields"]:
        column_name = extract_column_from_field_ref(field["field_ref"])

        if column_name in source_df.columns:
            approved_columns.append(column_name)

    if not approved_columns:
        return pd.DataFrame()

    leased_context_df = source_df[approved_columns].copy()

    claim_id = extract_claim_id_from_task(user_task or "")

    if claim_id and "claim_id" in leased_context_df.columns:
        leased_context_df = leased_context_df[
            leased_context_df["claim_id"] == claim_id
        ]

    if max_rows is not None:
        leased_context_df = leased_context_df.head(max_rows)

    return leased_context_df