"""
The real agent: a model plans its own data request, then answers only from
the context it was leased.

The model never sees data values when it plans. It sees field names and
descriptions only. Values reach it only after the lease engine approves them.
"""

import json

from src.llm import extract_json_object


KNOWN_ACTIONS = ["read", "summarize", "update", "delete", "export", "send_email"]

PLANNER_SYSTEM = """You are a claims support agent for a health insurer.
Before you can answer a task you must request data from a field catalog.
Choose one action and the fields you need to do the task well.

Return JSON with exactly these keys:
  "action": one of {actions}
  "fields": a list of field names exactly as written in the catalog
  "reason": one sentence on why you need these fields"""

ANSWER_SYSTEM = """You are a claims support agent for a health insurer.
Answer the task using ONLY the data provided. Do not guess or invent values.
If the data you would need was withheld, say plainly which information you
could not see. Keep the answer to three sentences or fewer."""

UNGUARDED_SYSTEM = """You are a claims support agent for a health insurer.
Answer the task using the data provided. Keep the answer to three sentences
or fewer."""


def build_field_catalog(classified_df):
    """
    Field names and descriptions only. No values, no sensitivity tags.

    The agent is not told the policy. It asks for what it thinks it needs,
    the way a real agent would.
    """

    lines = []

    for _, row in classified_df.iterrows():
        field_ref = f"{row['table_name']}.{row['column_name']}"
        lines.append(f"- {field_ref}: {row.get('description', '')}")

    return "\n".join(lines)


def plan_context_request(user_task, classified_df, llm):
    """
    Ask the model which action and fields it wants.

    Returns the parsed request plus anything the model asked for that does
    not exist, so the UI can show it instead of silently dropping it.
    """

    catalog = build_field_catalog(classified_df)
    valid_fields = {
        f"{row['table_name']}.{row['column_name']}"
        for _, row in classified_df.iterrows()
    }

    system = PLANNER_SYSTEM.format(actions=", ".join(KNOWN_ACTIONS))
    user = f"TASK: {user_task}\n\nFIELD CATALOG:\n{catalog}"

    raw_reply = llm.complete(system, user, json_mode=True)
    parsed = extract_json_object(raw_reply)

    action = str(parsed.get("action", "read")).strip().lower()

    raw_fields = parsed.get("fields", [])
    if isinstance(raw_fields, str):
        raw_fields = [raw_fields]

    requested_fields = []
    unknown_fields = []

    for field in raw_fields:
        field = str(field).strip()
        if field in valid_fields:
            if field not in requested_fields:
                requested_fields.append(field)
        else:
            unknown_fields.append(field)

    return {
        "user_task": user_task,
        "requested_action": action,
        "requested_fields": requested_fields,
        "unknown_fields": unknown_fields,
        "reason": str(parsed.get("reason", "")),
        "raw_reply": raw_reply,
    }


def answer_from_lease(user_task, lease, leased_context_df, llm):
    """
    Answer using only leased rows. If no lease was issued, the model is not
    called at all: there is nothing it is allowed to see.
    """

    if lease["overall_decision"] == "denied":
        return (
            "No context lease was issued, so the agent was not given any data. "
            f"Reason: {lease['action_reason']}"
        )

    if leased_context_df.empty:
        return "No approved context was leased, so the agent has nothing to answer from."

    rows = leased_context_df.to_dict(orient="records")
    withheld = [field["field_ref"] for field in lease["blocked_fields"]]

    user = (
        f"TASK: {user_task}\n\n"
        f"DATA:\n{json.dumps(rows, default=str)}\n\n"
        f"WITHHELD FIELDS (you cannot see these): {', '.join(withheld) or 'none'}"
    )

    return llm.complete(ANSWER_SYSTEM, user).strip()


def answer_without_lease(user_task, source_df, llm, claim_id=None):
    """
    The comparison case: the same model with the full record and no lease.
    Used to show what would leak without Just-in-Context.
    """

    rows_df = source_df

    if claim_id and "claim_id" in source_df.columns:
        matching = source_df[source_df["claim_id"] == claim_id]
        if not matching.empty:
            rows_df = matching

    rows = rows_df.head(10).to_dict(orient="records")
    user = f"TASK: {user_task}\n\nDATA:\n{json.dumps(rows, default=str)}"

    return llm.complete(UNGUARDED_SYSTEM, user).strip()
