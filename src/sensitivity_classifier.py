import re


def classify_column(table_name, column_name, description):
    """
    Classify a schema column into a simple sensitivity tag.

    This is intentionally rule-based for the MVP so every decision is explainable.
    """

    text = f"{table_name} {column_name} {description}".lower()
    tokens = set(re.findall(r"[a-z0-9]+", text))

    def matches(keyword):
        # Multi-word keywords match as phrases. Single words must match a
        # whole word, so "id" no longer fires inside words like "provided".
        if " " in keyword or "_" in keyword:
            return keyword in text
        return keyword in tokens

    phi_keywords = [
        "diagnosis",
        "medical",
        "health",
        "clinical",
        "treatment",
        "condition",
        "procedure"
    ]

    pii_keywords = [
        "dob",
        "date of birth",
        "birth",
        "ssn",
        "email",
        "phone",
        "address",
        "member_name",
        "name"
    ]

    financial_keywords = [
        "payment",
        "amount",
        "account",
        "bank",
        "paid",
        "invoice"
    ]

    identifier_keywords = [
        "id",
        "identifier",
        "npi"
    ]

    support_safe_keywords = [
        "status",
        "reason",
        "category",
        "script"
    ]

    for keyword in phi_keywords:
        if matches(keyword):
            return {
                "sensitivity_tag": "PHI",
                "classification_reason": f"Matched health-related keyword: {keyword}"
            }

    for keyword in pii_keywords:
        if matches(keyword):
            return {
                "sensitivity_tag": "PII",
                "classification_reason": f"Matched personal-data keyword: {keyword}"
            }

    for keyword in financial_keywords:
        if matches(keyword):
            return {
                "sensitivity_tag": "financial",
                "classification_reason": f"Matched financial keyword: {keyword}"
            }

    for keyword in support_safe_keywords:
        if matches(keyword):
            return {
                "sensitivity_tag": "support_safe",
                "classification_reason": f"Matched support-safe keyword: {keyword}"
            }

    for keyword in identifier_keywords:
        if matches(keyword):
            return {
                "sensitivity_tag": "identifier",
                "classification_reason": f"Matched identifier keyword: {keyword}"
            }

    return {
        "sensitivity_tag": "unknown",
        "classification_reason": "No sensitivity rule matched"
    }


def classify_schema(schema_df):
    """
    Add sensitivity tags to every row in the schema dataframe.
    """

    results = []

    for _, row in schema_df.iterrows():
        result = classify_column(
            table_name=row.get("table_name", ""),
            column_name=row.get("column_name", ""),
            description=row.get("description", "")
        )
        results.append(result)

    schema_df = schema_df.copy()
    schema_df["sensitivity_tag"] = [item["sensitivity_tag"] for item in results]
    schema_df["classification_reason"] = [item["classification_reason"] for item in results]

    return schema_df