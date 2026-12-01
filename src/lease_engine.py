from datetime import datetime, timedelta, timezone
import uuid


def build_field_ref(row):
    """
    Create a clean field reference like claims.claim_status.
    """

    return f"{row['table_name']}.{row['column_name']}"


def evaluate_action(requested_action, policy):
    """
    Check if the requested action is allowed or blocked by policy.
    """

    allowed_actions = policy.get("allowed_actions", [])
    blocked_actions = policy.get("blocked_actions", [])

    if requested_action in blocked_actions:
        return {
            "allowed": False,
            "reason": f"Action '{requested_action}' is blocked by policy."
        }

    if requested_action not in allowed_actions:
        return {
            "allowed": False,
            "reason": f"Action '{requested_action}' is not listed as an allowed action."
        }

    return {
        "allowed": True,
        "reason": f"Action '{requested_action}' is allowed by policy."
    }


def evaluate_field(row, policy):
    """
    Decide if one field should be approved or blocked.
    """

    sensitivity_tag = row["sensitivity_tag"]

    allowed_tags = policy.get("allowed_data_tags", [])
    blocked_tags = policy.get("blocked_data_tags", [])

    field_ref = build_field_ref(row)

    if sensitivity_tag in blocked_tags:
        return {
            "field_ref": field_ref,
            "column_name": row["column_name"],
            "table_name": row["table_name"],
            "sensitivity_tag": sensitivity_tag,
            "decision": "blocked",
            "reason": f"Field is tagged '{sensitivity_tag}', which is blocked by policy."
        }

    if sensitivity_tag in allowed_tags:
        return {
            "field_ref": field_ref,
            "column_name": row["column_name"],
            "table_name": row["table_name"],
            "sensitivity_tag": sensitivity_tag,
            "decision": "approved",
            "reason": f"Field is tagged '{sensitivity_tag}', which is allowed by policy."
        }

    return {
        "field_ref": field_ref,
        "column_name": row["column_name"],
        "table_name": row["table_name"],
        "sensitivity_tag": sensitivity_tag,
        "decision": "blocked",
        "reason": f"Field tag '{sensitivity_tag}' is not explicitly allowed. Defaulting to block."
    }


def block_field_due_to_action(row, action_reason):
    """
    Block a field because the requested action itself is not allowed.

    If the action is denied, no context should be leased even if some fields
    would normally be allowed for a read-only request.
    """

    return {
        "field_ref": build_field_ref(row),
        "column_name": row["column_name"],
        "table_name": row["table_name"],
        "sensitivity_tag": row["sensitivity_tag"],
        "decision": "blocked",
        "reason": f"No context leased because {action_reason}"
    }


def calculate_risk_score(field_decisions, action_allowed, policy):
    """
    Calculate risk score using risk weights from the policy YAML.

    Higher score means higher risk.
    """

    risk_model = policy["risk_model"]
    risk_weights = risk_model["weights"]
    max_score = risk_model["max_score"]
    action_blocked_score = risk_model["action_blocked_score"]

    if not action_allowed:
        return action_blocked_score

    score = 0

    for item in field_decisions:
        if item["decision"] == "blocked":
            tag = item["sensitivity_tag"]
            score += risk_weights.get(tag, risk_weights["unknown"])

    return min(score, max_score)


def create_context_lease(classified_df, policy, requested_action, requested_field_refs):
    """
    Main lease engine.

    Input:
    - classified schema dataframe
    - agent policy
    - requested action
    - requested fields

    Output:
    - lease decision with approved fields, blocked fields, risk score, and expiry
    """

    action_result = evaluate_action(requested_action, policy)

    schema_with_refs = classified_df.copy()
    schema_with_refs["field_ref"] = schema_with_refs.apply(build_field_ref, axis=1)

    requested_df = schema_with_refs[
        schema_with_refs["field_ref"].isin(requested_field_refs)
    ]

    field_decisions = []

    for _, row in requested_df.iterrows():
        if not action_result["allowed"]:
            field_decision = block_field_due_to_action(
                row=row,
                action_reason=action_result["reason"]
            )
        else:
            field_decision = evaluate_field(row, policy)

        field_decisions.append(field_decision)

    approved_fields = [
        item for item in field_decisions
        if item["decision"] == "approved"
    ]

    blocked_fields = [
        item for item in field_decisions
        if item["decision"] == "blocked"
    ]

    risk_score = calculate_risk_score(
        field_decisions=field_decisions,
        action_allowed=action_result["allowed"],
        policy=policy
    )

    if not action_result["allowed"]:
        overall_decision = "denied"
    elif blocked_fields:
        overall_decision = "approved_with_restrictions"
    else:
        overall_decision = "approved"

    created_at = datetime.now(timezone.utc).replace(tzinfo=None)
    expires_at = created_at + timedelta(minutes=policy["ttl_minutes"])

    lease = {
        "lease_id": f"JIC-{uuid.uuid4().hex[:8].upper()}",
        "agent_name": policy["agent_name"],
        "display_name": policy["display_name"],
        "requested_action": requested_action,
        "action_allowed": action_result["allowed"],
        "action_reason": action_result["reason"],
        "overall_decision": overall_decision,
        "risk_score": risk_score,
        "ttl_minutes": policy["ttl_minutes"],
        "created_at": created_at.isoformat(),
        "expires_at": expires_at.isoformat(),
        "requested_field_count": len(requested_field_refs),
        "approved_fields": approved_fields,
        "blocked_fields": blocked_fields,
    }

    return lease