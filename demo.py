"""
Run the demo scenarios from the command line.

    python demo.py                          # scripted rehearsal model, offline
    python demo.py --model ollama           # local model through Ollama
    python demo.py --model anthropic        # hosted Claude (needs ANTHROPIC_API_KEY)
    python demo.py --model ollama --compare # also show the same model with no lease
    python demo.py --task "Why was CLM-1002 approved?"
"""

import argparse
import sys

from src.lease_card import format_decision_label
from src.llm import LLMError, get_client
from src.pipeline import load_environment, run_task
from src.scenario_loader import load_demo_scenarios


def print_result(name, result, compare):
    request = result["request"]
    lease = result["lease"]

    print("=" * 78)
    print(name)
    print("=" * 78)
    print(f"Task:   {request['user_task']}")
    print(f"Model:  {result['model']}")
    print()
    print("1. The model asked for")
    print(f"   action: {request['requested_action']}")
    for field in request["requested_fields"]:
        print(f"   - {field}")
    for field in request["unknown_fields"]:
        print(f"   - {field}  (not in catalog, ignored)")
    if request["reason"]:
        print(f"   why: {request['reason']}")
    print()
    if lease["overall_decision"] == "denied":
        timing = "no lease issued"
    else:
        timing = f"expires in {lease['ttl_minutes']} min"
    print(f"2. Lease {lease['lease_id']}: {format_decision_label(lease['overall_decision'])}"
          f"  (risk {lease['risk_score']}/100, {timing})")
    for field in lease["approved_fields"]:
        print(f"   granted  {field['field_ref']}")
    for field in lease["blocked_fields"]:
        print(f"   BLOCKED  {field['field_ref']}  [{field['sensitivity_tag']}]")
    print()
    print("3. Answer from leased context only")
    print(f"   {result['answer']}")
    print()
    if result["leaks"]:
        print(f"4. Leak check: {len(result['leaks'])} protected value(s) in the answer")
        for leak in result["leaks"]:
            print(f"   - {leak['column']}: {leak['value']}")
    else:
        print("4. Leak check: no protected values in the answer")

    if compare:
        print()
        print("5. Same model, same task, NO lease")
        print(f"   {result['unguarded_answer']}")
        leaks = result["unguarded_leaks"]
        if leaks:
            print(f"   Leak check: {len(leaks)} protected value(s) exposed")
            for leak in leaks:
                print(f"   - {leak['column']}: {leak['value']}")
        else:
            print("   Leak check: nothing protected exposed this time")
    print()


def main():
    parser = argparse.ArgumentParser(description="Just-in-Context demo")
    parser.add_argument("--model", default="rehearsal",
                        choices=["rehearsal", "ollama", "anthropic"])
    parser.add_argument("--model-name", default=None,
                        help="Override the model, e.g. llama3.1 or a Claude model ID")
    parser.add_argument("--task", default=None, help="Run one custom task")
    parser.add_argument("--compare", action="store_true",
                        help="Also run the same model with no lease")
    args = parser.parse_args()

    try:
        llm = get_client(args.model, model=args.model_name)
    except LLMError as error:
        sys.exit(f"Could not start the model: {error}")

    if args.model == "rehearsal":
        print("Note: rehearsal mode uses a scripted stand-in, not an AI model.\n")

    env = load_environment()

    if args.task:
        jobs = [("Custom task", args.task)]
    else:
        jobs = [(s["name"], s["user_task"]) for s in load_demo_scenarios("data/demo_scenarios.yaml")]

    for name, task in jobs:
        try:
            result = run_task(task, llm, env=env, compare_without_lease=args.compare)
        except LLMError as error:
            print(f"{name}: model error: {error}\n")
            continue
        print_result(name, result, args.compare)


if __name__ == "__main__":
    main()
