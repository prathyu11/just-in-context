def group_blocked_fields_by_tag(blocked_fields):
    """
    Group blocked fields by sensitivity tag.

    Example:
    PHI -> [claims.diagnosis_code]
    PII -> [members.dob]
    """

    grouped_fields = {}

    for field in blocked_fields:
        tag = field["sensitivity_tag"]

        if tag not in grouped_fields:
            grouped_fields[tag] = []

        grouped_fields[tag].append(field["field_ref"])

    return grouped_fields


def build_policy_recommendations(lease, policy):
    """
    Build practical recommendations based on the lease decision.

    These recommendations explain what a data/platform/security team
    should do before giving an AI agent production context.
    """

    recommendations = []

    if lease["overall_decision"] == "denied":
        recommendations.append(
            "Do not issue a context lease because the requested action is blocked by policy."
        )

        recommendations.append(
            "Route this request through a human approval workflow if the blocked action is genuinely required."
        )

        recommendations.append(
            "For this agent purpose, use an allowed action such as read or summarize instead."
        )

        return recommendations

    blocked_fields = lease["blocked_fields"]

    if not blocked_fields:
        recommendations.append(
            "The requested context matches the current policy. Continue logging this lease for audit review."
        )

        recommendations.append(
            "Keep the lease time-bound and avoid expanding this agent's policy unless a new business need is documented."
        )

        return recommendations

    grouped_fields = group_blocked_fields_by_tag(blocked_fields)

    for tag, fields in grouped_fields.items():
        field_list = ", ".join(fields)

        if tag == "PHI":
            recommendations.append(
                f"Exclude or mask PHI fields before giving context to this agent: {field_list}."
            )

        elif tag == "PII":
            recommendations.append(
                f"Keep PII fields out of the context package unless explicit approval is added: {field_list}."
            )

        elif tag == "financial":
            recommendations.append(
                f"Do not include financial fields for this support task unless the agent policy is extended with approval controls: {field_list}."
            )

        elif tag == "restricted":
            recommendations.append(
                f"Restricted fields should remain blocked and require a separate high-trust approval path: {field_list}."
            )

        elif tag == "unknown":
            recommendations.append(
                f"Review unknown fields before use. They are blocked by default until classified: {field_list}."
            )

        else:
            recommendations.append(
                f"Review blocked fields tagged as {tag}: {field_list}."
            )

    recommendations.append(
        "Keep this agent limited to the allowed data tags defined in policy: "
        + ", ".join(policy["allowed_data_tags"])
        + "."
    )

    recommendations.append(
        "If the agent repeatedly requests blocked fields, review whether the agent purpose is too broad."
    )

    return recommendations