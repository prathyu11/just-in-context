import json
from pathlib import Path


def build_audit_record(lease):
    """
    Convert a full lease decision into a compact audit record.

    Audit logs should capture what happened without making the UI depend
    on the full internal lease object.
    """

    approved_field_refs = [
        item["field_ref"] for item in lease["approved_fields"]
    ]

    blocked_field_refs = [
        item["field_ref"] for item in lease["blocked_fields"]
    ]

    audit_record = {
        "lease_id": lease["lease_id"],
        "agent_name": lease["agent_name"],
        "display_name": lease["display_name"],
        "requested_action": lease["requested_action"],
        "overall_decision": lease["overall_decision"],
        "risk_score": lease["risk_score"],
        "ttl_minutes": lease["ttl_minutes"],
        "created_at": lease["created_at"],
        "expires_at": lease["expires_at"],
        "approved_field_count": len(approved_field_refs),
        "blocked_field_count": len(blocked_field_refs),
        "approved_fields": approved_field_refs,
        "blocked_fields": blocked_field_refs,
        "action_reason": lease["action_reason"],
    }

    return audit_record


def save_audit_record(lease, audit_log_path="outputs/audit_log.jsonl", extra=None):
    """
    Save one lease decision as one JSON line.

    JSONL format is useful because each line is one event.
    This is common for logs and event-style data pipelines.
    """

    path = Path(audit_log_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    audit_record = build_audit_record(lease)

    if extra:
        audit_record.update(extra)

    with open(path, "a") as file:
        file.write(json.dumps(audit_record) + "\n")

    return audit_record


def load_audit_records(audit_log_path="outputs/audit_log.jsonl"):
    """
    Load previous audit records from the JSONL audit log.
    """

    path = Path(audit_log_path)

    if not path.exists():
        return []

    records = []

    with open(path, "r") as file:
        for line in file:
            line = line.strip()

            if line:
                records.append(json.loads(line))

    return records