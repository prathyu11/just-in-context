from pathlib import Path
import yaml


def load_policy(policy_path):
    """
    Load an agent policy from a YAML file.

    The policy tells Just-in-Context what this agent is allowed to access,
    what must be blocked, and how risk should be scored.
    """

    path = Path(policy_path)

    if not path.exists():
        raise FileNotFoundError(f"Policy file not found: {policy_path}")

    with open(path, "r") as file:
        policy = yaml.safe_load(file)

    if policy is None:
        raise ValueError("Policy file is empty.")

    required_fields = [
        "agent_name",
        "display_name",
        "purpose",
        "allowed_actions",
        "blocked_actions",
        "allowed_data_tags",
        "blocked_data_tags",
        "ttl_minutes",
        "max_rows",
        "risk_model",
    ]

    missing_fields = []

    for field in required_fields:
        if field not in policy:
            missing_fields.append(field)

    if missing_fields:
        raise ValueError(f"Policy is missing required fields: {missing_fields}")

    validate_risk_model(policy["risk_model"])

    return policy


def validate_risk_model(risk_model):
    """
    Check that the risk model has the settings the lease engine needs.
    """

    required_risk_fields = [
        "max_score",
        "action_blocked_score",
        "levels",
        "weights",
    ]

    missing_fields = []

    for field in required_risk_fields:
        if field not in risk_model:
            missing_fields.append(field)

    if missing_fields:
        raise ValueError(f"Risk model is missing required fields: {missing_fields}")
    
    if not isinstance(risk_model["levels"], list):
        raise ValueError("Risk model levels must be a list.")

    if len(risk_model["levels"]) == 0:
        raise ValueError("Risk model must contain at least one risk level.")

    required_weights = [
        "PHI",
        "PII",
        "financial",
        "restricted",
        "unknown",
        "identifier",
        "support_safe",
    ]

    missing_weights = []

    for tag in required_weights:
        if tag not in risk_model["weights"]:
            missing_weights.append(tag)

    if missing_weights:
        raise ValueError(f"Risk model is missing weights for tags: {missing_weights}")


def get_policy_summary(policy):
    """
    Convert policy dictionary into simple rows that are easy to display in Streamlit.
    """

    risk_model = policy["risk_model"]

    summary_rows = [
        {
            "policy_field": "Agent Name",
            "value": policy["agent_name"],
        },
        {
            "policy_field": "Display Name",
            "value": policy["display_name"],
        },
        {
            "policy_field": "Purpose",
            "value": policy["purpose"],
        },
        {
            "policy_field": "Allowed Actions",
            "value": ", ".join(policy["allowed_actions"]),
        },
        {
            "policy_field": "Blocked Actions",
            "value": ", ".join(policy["blocked_actions"]),
        },
        {
            "policy_field": "Allowed Data Tags",
            "value": ", ".join(policy["allowed_data_tags"]),
        },
        {
            "policy_field": "Blocked Data Tags",
            "value": ", ".join(policy["blocked_data_tags"]),
        },
        {
            "policy_field": "TTL Minutes",
            "value": str(policy["ttl_minutes"]),
        },
        {
            "policy_field": "Max Rows",
            "value": str(policy["max_rows"]),
        },
        {
            "policy_field": "Max Risk Score",
            "value": str(risk_model["max_score"]),
        },
        {
            "policy_field": "Blocked Action Score",
            "value": str(risk_model["action_blocked_score"]),
        },
    ]

    return summary_rows