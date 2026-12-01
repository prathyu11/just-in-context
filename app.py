"""
Just-in-Context demo app.

    streamlit run app.py

Pick a model in the sidebar, pick or type a task, press Run. The page shows,
in order: what the model asked for, what the lease granted, what the model
actually saw, its answer, and a leak check.
"""

import pandas as pd
import streamlit as st

from src.audit_logger import load_audit_records
from src.lease_card import format_decision_label
from src.llm import LLMError, get_client
from src.pipeline import ROOT, load_environment, run_task
from src.policy_loader import get_policy_summary
from src.recommendation_engine import build_policy_recommendations
from src.scenario_loader import load_demo_scenarios

st.set_page_config(page_title="Just-in-Context", page_icon="⏳", layout="wide")

st.title("Just-in-Context")
st.caption(
    "Agents get data just-in-context, never just-in-case. "
    "Every request is scoped to the task, checked against policy, and expires."
)

env = load_environment()
policy = env["policy"]

# ---------------------------------------------------------------- sidebar

with st.sidebar:
    st.header("Model")

    provider_labels = {
        "Ollama (local)": "ollama",
        "Anthropic (hosted)": "anthropic",
        "Rehearsal (scripted, not AI)": "rehearsal",
    }
    provider_choice = st.radio("Provider", list(provider_labels), index=0)
    provider = provider_labels[provider_choice]

    default_names = {"ollama": "llama3", "anthropic": "claude-haiku-5-5", "rehearsal": ""}
    model_name = st.text_input(
        "Model name",
        value=default_names[provider],
        disabled=provider == "rehearsal",
    )

    if provider == "anthropic":
        st.caption("Reads ANTHROPIC_API_KEY from your environment.")
    if provider == "ollama":
        st.caption("Needs Ollama running, with the model pulled: `ollama pull llama3`")
    if provider == "rehearsal":
        st.warning("Scripted stand-in for rehearsing offline. It is not an AI model.")

    compare = st.toggle("Also run with NO lease", value=True)

    st.divider()
    st.markdown(f"**Agent:** {policy['display_name']}")
    st.markdown(f"**Lease lasts:** {policy['ttl_minutes']} minutes")
    st.markdown(f"**Allowed actions:** {', '.join(policy['allowed_actions'])}")
    st.markdown(f"**Blocked data:** {', '.join(policy['blocked_data_tags'])}")

# ---------------------------------------------------------------- task

scenarios = load_demo_scenarios(ROOT / "data/demo_scenarios.yaml")
scenario_names = [s["name"] for s in scenarios] + ["Write my own"]

chosen = st.selectbox("Scenario", scenario_names)
scenario = next((s for s in scenarios if s["name"] == chosen), None)

user_task = st.text_area(
    "Task for the agent",
    value=scenario["user_task"] if scenario else "",
    height=90,
)

if scenario and scenario.get("watch_for"):
    st.caption(f"Watch for: {scenario['watch_for']}")

run = st.button("Run agent", type="primary", disabled=not user_task.strip())

# ---------------------------------------------------------------- run

if run:
    try:
        llm = get_client(provider, model=model_name or None)
        with st.spinner(f"Asking {llm.label}..."):
            result = run_task(user_task.strip(), llm, env=env, compare_without_lease=compare)
        st.session_state["result"] = result
    except LLMError as error:
        st.error(f"Model problem: {error}")

result = st.session_state.get("result")

if result:
    request = result["request"]
    lease = result["lease"]
    summary = result["lease_summary"]

    st.divider()
    st.caption(f"Model: {result['model']}")

    # 1. what the model asked for
    st.subheader("1 · What the agent asked for")
    st.markdown(f"Action: `{request['requested_action']}`")
    st.markdown(" ".join(f"`{f}`" for f in request["requested_fields"]) or "_No fields_")
    if request["unknown_fields"]:
        st.caption("Asked for fields that don't exist (ignored): "
                   + ", ".join(request["unknown_fields"]))
    if request["reason"]:
        st.caption(f"Its reason: {request['reason']}")

    # 2. the lease
    st.subheader("2 · What the lease granted")
    label = format_decision_label(lease["overall_decision"])
    if lease["overall_decision"] == "approved":
        st.success(f"{label} · lease {lease['lease_id']} · expires in {lease['ttl_minutes']} min")
    elif lease["overall_decision"] == "approved_with_restrictions":
        st.warning(f"{label} · lease {lease['lease_id']} · expires in {lease['ttl_minutes']} min")
    else:
        st.error(f"{label} · no lease issued · {lease['action_reason']}")

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Risk", f"{summary['risk_score']} / 100")
    m2.metric("Risk level", summary["risk_level"].title())
    m3.metric("Granted", summary["approved_field_count"])
    m4.metric("Blocked", summary["blocked_field_count"])

    granted_col, blocked_col = st.columns(2)
    with granted_col:
        st.markdown("**Granted**")
        for field in lease["approved_fields"]:
            st.markdown(f"✅ `{field['field_ref']}`")
    with blocked_col:
        st.markdown("**Blocked**")
        for field in lease["blocked_fields"]:
            st.markdown(f"⛔ `{field['field_ref']}` · {field['sensitivity_tag']}")

    # 3. what the model saw
    st.subheader("3 · What the agent actually saw")
    if result["leased_context"].empty:
        st.write("Nothing. No data was sent to the model.")
    else:
        st.dataframe(result["leased_context"], use_container_width=True, hide_index=True)

    # 4. answer and leak check
    st.subheader("4 · The agent's answer")
    st.info(result["answer"])
    if result["leaks"]:
        st.error("Leak check: protected values appear in the answer: "
                 + ", ".join(f"{l['column']}={l['value']}" for l in result["leaks"]))
    else:
        st.success("Leak check: no protected values in the answer.")

    # 5. comparison
    if "unguarded_answer" in result:
        st.subheader("5 · Same model, same task, no lease")
        st.write(result["unguarded_answer"])
        leaks = result["unguarded_leaks"]
        if leaks:
            st.error(f"{len(leaks)} protected values exposed")
            st.dataframe(pd.DataFrame(leaks), use_container_width=True, hide_index=True)
        else:
            st.success("Nothing protected exposed this time.")

    with st.expander("Policy recommendations"):
        for item in build_policy_recommendations(lease=lease, policy=policy):
            st.write(f"- {item}")

    with st.expander("Raw model reply (planning step)"):
        st.code(request["raw_reply"])

# ---------------------------------------------------------------- reference

st.divider()

with st.expander("Field catalog and sensitivity tags"):
    st.dataframe(env["classified_df"], use_container_width=True, hide_index=True)

with st.expander("Agent policy"):
    st.dataframe(pd.DataFrame(get_policy_summary(policy)), use_container_width=True, hide_index=True)

with st.expander("Audit log"):
    records = load_audit_records(ROOT / "outputs/audit_log.jsonl")
    if records:
        columns = ["created_at", "lease_id", "model", "requested_action",
                   "overall_decision", "risk_score", "blocked_field_count", "leak_count"]
        audit_df = pd.DataFrame(records)
        audit_df = audit_df[[c for c in columns if c in audit_df.columns]]
        st.dataframe(audit_df.sort_values("created_at", ascending=False),
                     use_container_width=True, hide_index=True)
    else:
        st.write("No runs yet.")
