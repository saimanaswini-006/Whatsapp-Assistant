"""The language model behind the assistant.

Every model class has the same method:  chat(system, messages, tools) -> dict
and returns {"text": str or None, "tool_call": {"id", "name", "args"} or None}.

- RuleBasedLLM  : a simple offline stand-in so the tests and demo run with no internet or key.
                  It is NOT a language model. It only recognises a few fixed phrasings.
- AnthropicLLM  : calls a real model over HTTP. NOT TESTED in this project (needs an API key
                  and internet). Only its message conversion is unit-tested.
"""
import json
import os
import re
import urllib.request
import uuid

DATE_RE = re.compile(r"(\d{4}-\d{2}-\d{2})")
TIME_RE = re.compile(r"\b(\d{1,2}:\d{2})\b")
NAME_RE = re.compile(r"(?:my name is|i am|i'm|name:|for)\s+([A-Za-z]+)", re.I)
HANDOFF = "Sorry, I don't have that information. I'll pass your question to the owner, who will get back to you."


class RuleBasedLLM:
    def chat(self, system, messages, tools=None):
        last = messages[-1]
        if last["role"] == "tool":
            return {"text": self._describe(last), "tool_call": None}

        text = last["content"]
        date, time_, name = DATE_RE.search(text), TIME_RE.search(text), NAME_RE.search(text)
        wants_booking = re.search(r"\b(book|appointment|reserve)\b", text, re.I)
        wants_slots = re.search(r"\b(available|availability|free|slots)\b", text, re.I)

        if wants_booking and date and time_ and name:
            return self._call("book_appointment",
                              {"name": name.group(1), "date": date.group(1), "time": time_.group(1)})
        if wants_slots and date:
            return self._call("check_availability", {"date": date.group(1)})
        if wants_booking:
            return {"text": "To book, please tell me your name, the date (YYYY-MM-DD) and the time (HH:MM).",
                    "tool_call": None}

        context = system.split("CONTEXT:\n", 1)[-1].strip()
        if context == "NONE" or not context:
            return {"text": HANDOFF, "tool_call": None}
        first = re.search(r"\[1\] (.+)", context)
        return {"text": "Here's what I know: " + first.group(1), "tool_call": None}

    @staticmethod
    def _call(name, args):
        return {"text": None, "tool_call": {"id": "call_" + uuid.uuid4().hex[:8], "name": name, "args": args}}

    @staticmethod
    def _describe(tool_message):
        result = tool_message["content"]
        if not result.get("ok"):
            return "Sorry, I couldn't do that: " + result["error"]
        if tool_message["tool_name"] == "book_appointment":
            return (f"Done! Booked {result['name']} on {result['date']} at {result['time']}. "
                    f"Booking id: {result['booking_id']}.")
        slots = result["free_slots"]
        return (f"Free times on {result['date']}: " + ", ".join(slots)) if slots else f"No free times on {result['date']}."


class AnthropicLLM:
    """Real model over HTTP (Anthropic Messages API format). Not tested here: check the current
    API docs for the model name and version header before relying on it."""

    URL = "https://api.anthropic.com/v1/messages"

    def __init__(self, api_key=None, model=None, max_tokens=500, timeout=30):
        self.api_key = api_key or os.environ["ANTHROPIC_API_KEY"]
        self.model = model or os.environ["ANTHROPIC_MODEL"]
        self.max_tokens = max_tokens
        self.timeout = timeout

    @staticmethod
    def convert_messages(messages):
        """Our simple history format -> the API's message format."""
        out = []
        for m in messages:
            if m["role"] == "user":
                out.append({"role": "user", "content": m["content"]})
            elif m["role"] == "assistant":
                blocks = []
                if m.get("text"):
                    blocks.append({"type": "text", "text": m["text"]})
                if m.get("tool_call"):
                    call = m["tool_call"]
                    blocks.append({"type": "tool_use", "id": call["id"], "name": call["name"], "input": call["args"]})
                out.append({"role": "assistant", "content": blocks})
            elif m["role"] == "tool":
                out.append({"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": m["tool_call_id"], "content": json.dumps(m["content"])}]})
        return out

    def chat(self, system, messages, tools=None):
        body = {"model": self.model, "max_tokens": self.max_tokens, "system": system,
                "messages": self.convert_messages(messages), "tools": tools or []}
        request = urllib.request.Request(
            self.URL, data=json.dumps(body).encode(), method="POST",
            headers={"x-api-key": self.api_key, "anthropic-version": "2023-06-01",
                     "content-type": "application/json"})
        with urllib.request.urlopen(request, timeout=self.timeout) as response:
            data = json.load(response)
        text = "".join(b.get("text", "") for b in data["content"] if b["type"] == "text") or None
        call = next((b for b in data["content"] if b["type"] == "tool_use"), None)
        return {"text": text,
                "tool_call": {"id": call["id"], "name": call["name"], "args": call["input"]} if call else None}
