import hashlib
import hmac
import os
import sys
import unittest

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

from assistant.agent import Assistant
from assistant.kb import KnowledgeBase
from assistant.llm import AnthropicLLM, RuleBasedLLM
from assistant.tools import BookingStore
from assistant.whatsapp import build_reply_payload, parse_incoming, verify_signature, verify_webhook


def make_assistant():
    kb = KnowledgeBase()
    with open(os.path.join(ROOT, "docs", "faq.txt")) as f:
        kb.add_document("faq", f.read())
    return Assistant(RuleBasedLLM(), kb, BookingStore())


class TestRetrieval(unittest.TestCase):
    def test_finds_the_right_chunk(self):
        kb = make_assistant().kb
        top = lambda q: kb.search(q, k=1)[0][1]["text"]
        self.assertIn("10:00", top("What are your opening hours?"))
        self.assertIn("400", top("How much is a haircut?"))
        self.assertIn("Parking", top("Do you have parking?"))

    def test_unrelated_question_finds_nothing(self):
        self.assertEqual(make_assistant().kb.search("Do you sell cars?"), [])


class TestAssistant(unittest.TestCase):
    def test_answers_from_the_knowledge_base(self):
        reply = make_assistant().handle("u1", "How much is a haircut?")
        self.assertIn("400", reply)

    def test_says_it_does_not_know_instead_of_guessing(self):
        reply = make_assistant().handle("u1", "Do you sell cars?")
        self.assertIn("don't have that information", reply)

    def test_books_an_appointment_with_a_tool_call(self):
        bot = make_assistant()
        reply = bot.handle("u1", "Please book for Asha on 2026-12-01 at 10:00")
        self.assertIn("Booked Asha on 2026-12-01 at 10:00", reply)
        self.assertNotIn("10:00", bot.store.free_slots("2026-12-01"))

    def test_double_booking_is_refused(self):
        bot = make_assistant()
        bot.handle("u1", "Book for Asha on 2026-12-01 at 10:00")
        reply = bot.handle("u2", "Book for Ravi on 2026-12-01 at 10:00")
        self.assertIn("already taken", reply)

    def test_asks_for_missing_details(self):
        reply = make_assistant().handle("u1", "I want to book an appointment")
        self.assertIn("name", reply)

    def test_checks_availability(self):
        bot = make_assistant()
        bot.handle("u1", "Book for Asha on 2026-12-01 at 10:00")
        reply = bot.handle("u2", "Is 2026-12-01 available?")
        self.assertIn("11:00", reply)
        self.assertNotIn("10:00", reply)

    def test_history_window_never_starts_mid_tool_call(self):
        bot = make_assistant()
        history = [{"role": "assistant", "text": "x"}, {"role": "tool", "content": {}},
                   {"role": "user", "content": "hi"}, {"role": "assistant", "text": "yo"}]
        bot.max_history = 3
        self.assertEqual(bot._window(history)[0]["role"], "user")


class TestWhatsApp(unittest.TestCase):
    PAYLOAD = {"entry": [{"changes": [{"value": {"messages": [
        {"from": "919800000000", "id": "wamid.1", "type": "text", "text": {"body": "hello"}},
        {"from": "919800000000", "id": "wamid.2", "type": "image"},
    ]}}]}]}

    def test_parse_keeps_only_text_messages(self):
        self.assertEqual(parse_incoming(self.PAYLOAD),
                         [{"from": "919800000000", "id": "wamid.1", "text": "hello"}])

    def test_parse_handles_empty_payloads(self):
        self.assertEqual(parse_incoming({}), [])
        self.assertEqual(parse_incoming({"entry": [{"changes": [{"value": {"statuses": []}}]}]}), [])

    def test_webhook_verification(self):
        ok = {"hub.mode": "subscribe", "hub.verify_token": "secret", "hub.challenge": "123"}
        self.assertEqual(verify_webhook(ok, "secret"), (200, "123"))
        self.assertEqual(verify_webhook(ok, "wrong")[0], 403)

    def test_signature_check(self):
        body = b'{"a": 1}'
        good = "sha256=" + hmac.new(b"appsecret", body, hashlib.sha256).hexdigest()
        self.assertTrue(verify_signature(body, good, "appsecret"))
        self.assertFalse(verify_signature(body, good, "other"))
        self.assertFalse(verify_signature(body, None, "appsecret"))

    def test_reply_payload_shape(self):
        payload = build_reply_payload("9198", "hi")
        self.assertEqual((payload["to"], payload["text"]["body"]), ("9198", "hi"))


class TestRealModelAdapterConversion(unittest.TestCase):
    def test_history_is_converted_to_api_format(self):
        llm = AnthropicLLM(api_key="x", model="y")
        history = [
            {"role": "user", "content": "book me"},
            {"role": "assistant", "text": None, "tool_call": {"id": "t1", "name": "book_appointment", "args": {"a": 1}}},
            {"role": "tool", "tool_call_id": "t1", "tool_name": "book_appointment", "content": {"ok": True}},
        ]
        converted = llm.convert_messages(history)
        self.assertEqual(converted[1]["content"][0]["type"], "tool_use")
        self.assertEqual(converted[2]["content"][0]["type"], "tool_result")
        self.assertEqual(converted[2]["content"][0]["tool_use_id"], "t1")


if __name__ == "__main__":
    unittest.main()
