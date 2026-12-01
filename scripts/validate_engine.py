import pandas as pd

from src.sensitivity_classifier import classify_schema
from src.policy_loader import load_policy
from src.lease_engine import create_context_lease


def run_validation_case(case_name, requested_action, requested_field_refs):
    """
    Run one validation case against the Just-in-Context engine.
    """

    schema_df = pd.read_csv("data/sample_schema.csv")
    classified_df = classify_schema(schema_df)
    policy = load_policy("policies/claims_support_agent.yaml")

    lease = create_context_lease(
        classified_df=classified_df,
        policy=policy,
        requested_action=requested_action,
        requested_field_refs=requested_field_refs
    )

    print("=" * 80)
    print(f"CASE: {case_name}")
    print("=" * 80)
    print(f"Decision: {lease['overall_decision']}")
    print(f"Risk Score: {lease['risk_score']}")
    print(f"Action Reason: {lease['action_reason']}")
    print(f"Approved Fields: {len(lease['approved_fields'])}")
    print(f"Blocked Fields: {len(lease['blocked_fields'])}")

    if lease["approved_fields"]:
        print("\nApproved:")
        for field in lease["approved_fields"]:
            print(f"- {field['field_ref']} ({field['sensitivity_tag']})")

    if lease["blocked_fields"]:
        print("\nBlocked:")
        for field in lease["blocked_fields"]:
            print(f"- {field['field_ref']} ({field['sensitivity_tag']}) -> {field['reason']}")

    print("\n")


def main():
    """
    Validate the main Just-in-Context engine with two realistic scenarios.
    """

    default_fields = [
        "claims.claim_id",
        "claims.claim_status",
        "claims.denial_reason",
        "claims.diagnosis_code",
        "members.dob",
        "payments.payment_amount",
    ]

    run_validation_case(
        case_name="Allowed read action with sensitive fields requested",
        requested_action="read",
        requested_field_refs=default_fields
    )

    run_validation_case(
        case_name="Blocked export action",
        requested_action="export",
        requested_field_refs=default_fields
    )


if __name__ == "__main__":
    main()