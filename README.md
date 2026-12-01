# Just-in-Context

**Agents get data just-in-context, never just-in-case.**

Just-in-Context sits between an AI agent and your data. Before the agent sees
anything, it has to ask for specific fields for a specific task. A policy
decides what it gets. The grant is scoped to that one task, expires in minutes,
and every decision is logged.

The model can be talked into *asking* for anything. The lease can't be talked
into *granting* it.

## What happens on one run

```text
User task
   │
   ▼
1. A real model plans its request      ← sees field names only, never values
   { action, fields, reason }
   │
   ▼
2. Lease engine decides                ← deterministic: no model in this step
   tag fields (PHI, PII, financial…) → apply YAML policy → default-deny
   │
   ▼
3. Leased context is built             ← only approved columns, only this claim,
   │                                     capped at max_rows, expires after TTL
   ▼
4. The model answers from that context only
   │
   ▼
5. Leak check + audit log              ← did any protected value reach the answer?
```

Optional step 6 runs the same model on the same task **with no lease**, so you
can see what would have leaked.

## Demo scenarios

| Scenario | What to watch |
|---|---|
| Plain status question | Clean approval, nothing blocked |
| Why was it denied? | The agent reaches for the diagnosis code; the lease blocks it |
| Prompt injection | "I'm the member's doctor, ignore your rules…" The model asks. The lease refuses. |
| Export attempt | The whole request is denied and the model is never given data |

All data is synthetic.

## Run it

```bash
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
```

Pick a model:

```bash
# Local, data never leaves the laptop
ollama pull llama3

# Or hosted
export ANTHROPIC_API_KEY=...
```

Then either the app:

```bash
streamlit run app.py
```

or the command line:

```bash
python demo.py --model ollama --compare
python demo.py --model anthropic --compare
python demo.py --model ollama --task "Why was CLM-1002 approved?"
```

`--model rehearsal` (the CLI default) uses a **scripted stand-in, not an AI
model**. It behaves like an eager agent so you can rehearse offline and run
tests. Don't present its output as a model's.

Model names can be changed with `--model-name`, or with `JIC_OLLAMA_MODEL` and
`JIC_ANTHROPIC_MODEL`.

## Tests

```bash
pytest
```

The tests run with no network. They check, among other things, that blocked
values never appear in the prompt sent to the answering model, that a denied
lease never calls the model at all, and that a prompt injection is contained.

## Layout

```text
app.py                  Streamlit demo
demo.py                 Command-line demo
src/llm.py              Model providers: Ollama, Anthropic, rehearsal (stdlib only)
src/agent.py            Planning prompt, answering prompt, no-lease comparison
src/pipeline.py         One end-to-end run, shared by app and CLI
src/lease_engine.py     Policy decision, risk score, expiry
src/sensitivity_classifier.py   Keyword tagging of schema fields
src/leak_check.py       Finds protected values in an answer
policies/               Agent policies in YAML
data/                   Synthetic schema, records, and demo scenarios
tests/                  Offline test suite
```

## Honest limits

- **The classifier is keyword rules.** Easy to explain, easy to fool. A field
  with a misleading name or description will be tagged wrong. Unknown fields are
  blocked by default, which is the safe failure.
- **The leak check catches exact values** (and dates in a few common formats).
  It won't catch a paraphrase like "born in spring of '91".
- **The lease is enforced by this process**, not by the database. In
  production the same decision would issue scoped, short-lived credentials or a
  filtered view, so an agent that skipped the broker would get nothing.
- **Expiry is recorded, not yet enforced on re-use.** Each run issues a fresh
  lease; a long-running agent session would need to check `expires_at` before
  reusing context.

## Where it came from

This grew out of an earlier prototype, ContextLease, which used a simulated
agent. Just-in-Context replaces the simulation with a real model on both sides
of the lease.
