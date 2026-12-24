"""Telegram messages to the app owner.

Needs [telegram] bot_token and chat_id in the Streamlit secrets; without them nothing is sent.
"""

import requests

TIMEOUT = 8  # seconds; the user is waiting while the message is sent
MAX_CHARS = 4000  # Telegram refuses messages over 4096


def notify(settings, text):
    """Send a plain-text message to the owner. Returns True if sent; never raises.

    Errors are printed without details, because the address contains the bot token.
    """
    token, chat_id = settings.get("bot_token"), settings.get("chat_id")
    if not token or not chat_id:
        return False
    try:
        response = requests.post(
            f"https://api.telegram.org/bot{token}/sendMessage",
            json={"chat_id": chat_id, "text": text[:MAX_CHARS], "link_preview_options": {"is_disabled": True}},
            timeout=TIMEOUT,
        )
    except requests.RequestException as e:
        print(f"Telegram message failed: {type(e).__name__}")
        return False
    if not response.ok:
        print(f"Telegram message refused: HTTP {response.status_code}")
    return response.ok
