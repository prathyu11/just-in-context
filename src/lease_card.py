def get_risk_level(risk_score, policy):
    """
    Convert a numeric risk score into a risk level using policy configuration.

    Example:
    75 -> high
    """

    levels = policy["risk_model"]["levels"]

    sorted_levels = sorted(
        levels,
        key=lambda item: item["min_score"]
    )

    selected_level = sorted_levels[0]["name"]

    for level in sorted_levels:
        if risk_score >= level["min_score"]:
            selected_level = level["name"]

    return selected_level


def build_lease_summary(lease, policy):
    """
    Create a clean summary dictionary for the Context Lease Card.

    This keeps UI formatting separate from lease decision logic.
    """

    risk_level = get_risk_level(
        risk_score=lease["risk_score"],
        policy=policy
    )

    approved_count = len(lease["approved_fields"])
    blocked_count = len(lease["blocked_fields"])

    if lease["overall_decision"] == "denied":
        recommendation = (
            "Do not provide context to the agent. The requested action is blocked "
            "by policy and requires a different approval path."
        )
    elif blocked_count > 0:
        recommendation = (
            "Provide only the approved fields. Keep blocked fields hidden unless "
            "a human approval flow explicitly allows them."
        )
    else:
        recommendation = (
            "Provide the approved context lease. Continue logging the request "
            "for audit and review."
        )

    if blocked_count > 0:
        business_reason = (
            "The agent requested data that is broader or more sensitive than "
            "its stated purpose requires."
        )
    else:
        business_reason = (
            "The requested fields match the agent policy and do not include "
            "blocked sensitivity tags."
        )

    return {
        "lease_id": lease["lease_id"],
        "decision": lease["overall_decision"],
        "risk_score": lease["risk_score"],
        "risk_level": risk_level,
        "agent_name": lease["display_name"],
        "requested_action": lease["requested_action"],
        "ttl_minutes": lease["ttl_minutes"],
        "approved_field_count": approved_count,
        "blocked_field_count": blocked_count,
        "business_reason": business_reason,
        "recommendation": recommendation,
        "created_at": lease["created_at"],
        "expires_at": lease["expires_at"],
    }


def format_decision_label(decision):
    """
    Convert internal decision names into readable labels.
    """

    decision_labels = {
        "approved": "Approved",
        "approved_with_restrictions": "Approved with Restrictions",
        "denied": "Denied",
    }

    return decision_labels.get(decision, decision)