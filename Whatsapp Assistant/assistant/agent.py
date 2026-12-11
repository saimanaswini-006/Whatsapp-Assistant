from .tools import TOOL_SCHEMAS, run_tool

BASE_PROMPT = (
    "You are the WhatsApp assistant of Glow Salon. Answer ONLY from the CONTEXT below. "
    "If the answer is not in the CONTEXT, say you don't know and offer to pass the question to the owner. "
    "Use the tools to check availability and to book appointments. Never guess availability."
)
FALLBACK = "Sorry, something went wrong on my side. Please try again in a moment."


class Assistant:
    def __init__(self, llm, kb, store, min_score=0.05, max_history=12, max_tool_rounds=3):
        self.llm, self.kb, self.store = llm, kb, store
        self.min_score = min_score
        self.max_history = max_history
        self.max_tool_rounds = max_tool_rounds
        self.sessions = {}          # one conversation history per customer

    def _system_prompt(self, question):
        hits = [(s, c) for s, c in self.kb.search(question, k=3) if s >= self.min_score]
        context = "\n".join(f"[{i}] {c['text']}" for i, (_, c) in enumerate(hits, 1)) or "NONE"
        return BASE_PROMPT + "\n\nCONTEXT:\n" + context

    def _window(self, history):
        """The last few messages, never starting in the middle of a tool call."""
        recent = history[-self.max_history:]
        while recent and recent[0]["role"] != "user":
            recent = recent[1:]
        return recent

    def handle(self, user_id, text):
        history = self.sessions.setdefault(user_id, [])
        history.append({"role": "user", "content": text})
        system = self._system_prompt(text)

        for _ in range(self.max_tool_rounds + 1):
            response = self.llm.chat(system, self._window(history), TOOL_SCHEMAS)
            call = response.get("tool_call")
            if not call:
                reply = response.get("text") or FALLBACK
                history.append({"role": "assistant", "text": reply})
                return reply
            history.append({"role": "assistant", "text": response.get("text"), "tool_call": call})
            result = run_tool(self.store, call["name"], call["args"])
            history.append({"role": "tool", "tool_call_id": call["id"], "tool_name": call["name"], "content": result})
        return FALLBACK
