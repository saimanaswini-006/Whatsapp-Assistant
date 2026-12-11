"""Tiny webhook server. NOT TESTED: it needs a real WhatsApp Business account and a public URL.
Meta expects a quick 200 reply; a production version should answer asynchronously."""
import json
from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.parse import parse_qs, urlparse

from .whatsapp import parse_incoming, send_message, verify_signature, verify_webhook


def make_handler(assistant, verify_token, app_secret, phone_number_id, access_token):
    class Handler(BaseHTTPRequestHandler):
        def _reply(self, status, body=""):
            self.send_response(status)
            self.end_headers()
            self.wfile.write(body.encode())

        def do_GET(self):
            params = {k: v[0] for k, v in parse_qs(urlparse(self.path).query).items()}
            status, body = verify_webhook(params, verify_token)
            self._reply(status, body)

        def do_POST(self):
            body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
            if not verify_signature(body, self.headers.get("X-Hub-Signature-256"), app_secret):
                return self._reply(403, "bad signature")
            for message in parse_incoming(json.loads(body)):
                reply = assistant.handle(message["from"], message["text"])
                send_message(phone_number_id, access_token, message["from"], reply)
            self._reply(200, "ok")

    return Handler


def serve(assistant, verify_token, app_secret, phone_number_id, access_token, port=8080):
    handler = make_handler(assistant, verify_token, app_secret, phone_number_id, access_token)
    HTTPServer(("", port), handler).serve_forever()
