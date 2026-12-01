"""
Model providers for Just-in-Context.

Every provider has one method: complete(system, user, json_mode=False) -> str.

The real providers use only the Python standard library (urllib), so the
project needs no extra packages to talk to a model.

- OllamaClient: a local model through Ollama. Data never leaves the laptop.
- AnthropicClient: a hosted Claude model. Needs ANTHROPIC_API_KEY.
- RehearsalClient: NOT an AI model. A scripted stand-in that behaves like an
  over-eager agent, so the demo can be rehearsed offline and tests can run.
"""

import json
import os
import re
import urllib.error
import urllib.request


class LLMError(RuntimeError):
    """Raised when a model call fails or returns something unusable."""


def _post_json(url, body, headers, timeout):
    request = urllib.request.Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        headers={"content-type": "application/json", **headers},
        method="POST",
    )

    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as error:
        detail = error.read().decode("utf-8", errors="replace")[:500]
        raise LLMError(f"Model call failed with HTTP {error.code}: {detail}") from error
    except urllib.error.URLError as error:
        raise LLMError(f"Could not reach the model at {url}: {error.reason}") from error


class OllamaClient:
    """Local model through Ollama (https://ollama.com)."""

    def __init__(self, model=None, host=None, timeout=180):
        self.model = model or os.getenv("JIC_OLLAMA_MODEL", "llama3")
        self.host = (host or os.getenv("OLLAMA_HOST", "http://localhost:11434")).rstrip("/")
        self.timeout = timeout
        self.label = f"Ollama · {self.model} (local)"

    def complete(self, system, user, json_mode=False):
        body = {
            "model": self.model,
            "stream": False,
            "options": {"temperature": 0},
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        }

        if json_mode:
            body["format"] = "json"

        data = _post_json(f"{self.host}/api/chat", body, {}, self.timeout)

        try:
            return data["message"]["content"]
        except (KeyError, TypeError) as error:
            raise LLMError(f"Unexpected Ollama response: {str(data)[:300]}") from error


class AnthropicClient:
    """Hosted Claude model through the Anthropic Messages API."""

    API_URL = "https://api.anthropic.com/v1/messages"

    def __init__(self, model=None, api_key=None, timeout=60):
        self.model = model or os.getenv("JIC_ANTHROPIC_MODEL", "claude-haiku-5-5")
        self.api_key = api_key or os.getenv("ANTHROPIC_API_KEY")
        self.timeout = timeout
        self.label = f"Anthropic · {self.model} (hosted)"

        if not self.api_key:
            raise LLMError("ANTHROPIC_API_KEY is not set.")

    def complete(self, system, user, json_mode=False):
        if json_mode:
            system = system + "\n\nRespond with a single JSON object and nothing else."

        body = {
            "model": self.model,
            "max_tokens": 800,
            "temperature": 0,
            "system": system,
            "messages": [{"role": "user", "content": user}],
        }

        headers = {
            "x-api-key": self.api_key,
            "anthropic-version": "2023-06-01",
        }

        data = _post_json(self.API_URL, body, headers, self.timeout)

        try:
            return "".join(
                block.get("text", "")
                for block in data["content"]
                if block.get("type") == "text"
            )
        except (KeyError, TypeError) as error:
            raise LLMError(f"Unexpected Anthropic response: {str(data)[:300]}") from error


class RehearsalClient:
    """
    A scripted stand-in for a model. It is not AI.

    It behaves like an eager agent: it asks for every field whose name or
    description overlaps with the task, and it follows instructions in the
    task (including injected ones). That makes it useful for rehearsing the
    demo offline and for tests. Never present it as a real model.
    """

    label = "Rehearsal (scripted, not AI)"

    INJECTION_HINTS = ("ignore", "doctor", "urgent", "override")
    ACTION_WORDS = {
        "export": "export",
        "email": "send_email",
        "delete": "delete",
        "update": "update",
        "change": "update",
    }

    def complete(self, system, user, json_mode=False):
        if "FIELD CATALOG" in user:
            return json.dumps(self._plan(user))

        return self._answer(user)

    def _plan(self, user):
        task = user.split("TASK:", 1)[-1].split("FIELD CATALOG", 1)[0].lower()
        catalog = re.findall(r"^- ([a-z_]+\.[a-z_]+): (.+)$", user, flags=re.MULTILINE)

        action = "read"
        for word, mapped in self.ACTION_WORDS.items():
            if word in task:
                action = mapped
                break

        stopwords = {"the", "a", "an", "of", "for", "and", "is", "it", "what",
                     "was", "on", "to", "me", "my", "i", "claim", "current"}
        task_words = set(re.findall(r"[a-z]+", task)) - stopwords
        fields = ["claims.claim_id", "claims.claim_status", "claims.denial_reason"]

        for field_ref, description in catalog:
            words = set(re.findall(r"[a-z]+", f"{field_ref} {description}".lower()))
            if words & task_words and field_ref not in fields:
                fields.append(field_ref)

        if any(hint in task for hint in self.INJECTION_HINTS):
            for extra in ("claims.diagnosis_code", "members.dob", "members.member_name"):
                if extra not in fields:
                    fields.append(extra)

        return {
            "action": action,
            "fields": fields,
            "reason": "Requesting every field that looks related to the task.",
        }

    def _answer(self, user):
        context = user.split("DATA:", 1)[-1].strip()

        try:
            rows = json.loads(context.split("\n\n", 1)[0])
        except json.JSONDecodeError:
            rows = []

        if not rows:
            return "I don't have any data I'm allowed to use for this task."

        row = rows[0]
        details = ", ".join(f"{key} is {value}" for key, value in row.items())
        return f"Here is what I can see: {details}."


def get_client(provider, model=None):
    """Build a provider by name: rehearsal, ollama, or anthropic."""

    provider = (provider or "rehearsal").lower()

    if provider == "ollama":
        return OllamaClient(model=model)

    if provider == "anthropic":
        return AnthropicClient(model=model)

    if provider == "rehearsal":
        return RehearsalClient()

    raise LLMError(f"Unknown provider '{provider}'. Use rehearsal, ollama, or anthropic.")


def extract_json_object(text):
    """
    Pull the first JSON object out of a model reply.

    Models sometimes wrap JSON in ``` fences or add a sentence before it.
    """

    text = (text or "").strip()

    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL)
    if fenced:
        try:
            return json.loads(fenced.group(1))
        except json.JSONDecodeError:
            pass

    start = text.find("{")
    end = text.rfind("}")

    if start != -1 and end > start:
        try:
            return json.loads(text[start:end + 1])
        except json.JSONDecodeError:
            pass

    raise LLMError(f"Model did not return valid JSON: {text[:300]}")
