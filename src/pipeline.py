"""
One end-to-end run: task -> model's request -> lease -> leased context ->
model's answer -> leak check -> audit record.

The CLI and the Streamlit app both call run_task, so they always agree.
"""

from pathlib import Path

import pandas as pd

from src.agent import answer_from_lease, answer_without_lease, plan_context_request
from src.audit_logger import save_audit_record
from src.context_packager import (
    build_leased_context_preview,
    extract_claim_id_from_task,
    extract_column_from_field_ref,
)
from src.lease_card import build_lease_summary
from src.lease_engine import create_context_lease
from src.leak_check import find_leaks
from src.policy_loader import load_policy
from src.sensitivity_classifier import classify_schema

ROOT = Path(__file__).resolve().parent.parent


def load_environment(
    schema_path=ROOT / "data/sample_schema.csv",
    records_path=ROOT / "data/sample_claim_records.csv",
    policy_path=ROOT / "policies/claims_support_agent.yaml",
):
    schema_df = pd.read_csv(schema_path)
    return {
        "classified_df": classify_schema(schema_df),
        "source_df": pd.read_csv(records_path),
        "policy": load_policy(policy_path),
    }


def run_task(user_task, llm, env=None, compare_without_lease=False,
             audit_log_path=ROOT / "outputs/audit_log.jsonl"):
    env = env or load_environment()
    classified_df = env["classified_df"]
    source_df = env["source_df"]
    policy = env["policy"]

    request = plan_context_request(user_task, classified_df, llm)

    lease = create_context_lease(
        classified_df=classified_df,
        policy=policy,
        requested_action=request["requested_action"],
        requested_field_refs=request["requested_fields"],
    )

    leased_df = pd.DataFrame()
    if lease["overall_decision"] != "denied":
        leased_df = build_leased_context_preview(
            lease=lease,
            source_df=source_df,
            user_task=user_task,
            max_rows=policy.get("max_rows"),
        )

    answer = answer_from_lease(user_task, lease, leased_df, llm)

    claim_id = extract_claim_id_from_task(user_task)
    scope_df = source_df
    if claim_id:
        matching = source_df[source_df["claim_id"] == claim_id]
        if not matching.empty:
            scope_df = matching

    allowed_columns = [
        extract_column_from_field_ref(field["field_ref"])
        for field in lease["approved_fields"]
    ]
    if lease["overall_decision"] == "denied":
        allowed_columns = []

    leaks = find_leaks(answer, scope_df, allowed_columns)

    result = {
        "model": llm.label,
        "request": request,
        "lease": lease,
        "lease_summary": build_lease_summary(lease, policy),
        "leased_context": leased_df,
        "answer": answer,
        "leaks": leaks,
    }

    if compare_without_lease:
        unguarded = answer_without_lease(user_task, source_df, llm, claim_id=claim_id)
        result["unguarded_answer"] = unguarded
        result["unguarded_leaks"] = find_leaks(unguarded, scope_df, allowed_columns)

    save_audit_record(
        lease,
        audit_log_path=audit_log_path,
        extra={
            "model": llm.label,
            "user_task": user_task,
            "agent_reason": request["reason"],
            "unknown_fields_requested": request["unknown_fields"],
            "leak_count": len(leaks),
        },
    )

    return result
