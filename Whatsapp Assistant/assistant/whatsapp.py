"""WhatsApp Cloud API helpers. The pure functions are unit-tested; send_message is NOT tested
(it needs a real WhatsApp Business account). Check Meta's docs for the current API version."""
import hashlib
import hmac
import json
import urllib.request


def verify_webhook(params, verify_token):
    """Meta calls GET /webhook once to check you own it. Returns (status_code, body)."""
    if params.get("hub.mode") == "subscribe" and params.get("hub.verify_token") == verify_token:
        return 200, params.get("hub.challenge", "")
    return 403, "forbidden"


def verify_signature(body, header, app_secret):
    """Check the X-Hub-Signature-256 header so only Meta can send you messages."""
    if not header or not header.startswith("sha256="):
        return False
    expected = hmac.new(app_secret.encode(), body, hashlib.sha256).hexdigest()
    return hmac.compare_digest(expected, header[len("sha256="):])


def parse_incoming(payload):
    """Pull (sender, text) out of a webhook payload. Ignores anything that is not a text message."""
    messages = []
    for entry in payload.get("entry", []):
        for change in entry.get("changes", []):
            for message in change.get("value", {}).get("messages", []):
                if message.get("type") == "text":
                    messages.append({"from": message["from"], "id": message.get("id"),
                                     "text": message["text"]["body"]})
    return messages


def build_reply_payload(to, text):
    return {"messaging_product": "whatsapp", "to": to, "type": "text", "text": {"body": text}}


def send_message(phone_number_id, access_token, to, text, version="v21.0", timeout=15):
    url = f"https://graph.facebook.com/{version}/{phone_number_id}/messages"
    request = urllib.request.Request(
        url, data=json.dumps(build_reply_payload(to, text)).encode(), method="POST",
        headers={"Authorization": f"Bearer {access_token}", "Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.load(response)
