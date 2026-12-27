from flask import Flask, request, jsonify, render_template, Response, abort, redirect, session as flask_session
from flask_cors import CORS
import os
import base64
import requests
import json
import random
import re
import uuid
import html
import time
import secrets
import asyncio
from urllib.parse import urlencode
from datetime import datetime, timezone, timedelta

# ==================================================
# APP
# ==================================================

app = Flask(
    __name__,
    template_folder="templates",
    static_folder="static"
)

# Secure Flask session configuration (used for OAuth state & connected services)
app.secret_key = os.environ.get("FLASK_SECRET_KEY", "").strip() or os.environ.get("CHAT_API_KEY", "lumina-dev-secret-change-in-render")
app.config["SESSION_COOKIE_HTTPONLY"] = True
app.config["SESSION_COOKIE_SAMESITE"] = "Lax"
app.config["SESSION_COOKIE_SECURE"] = os.environ.get("RENDER", "") != ""

# Limit uploads to protect the server. Image editing accepts files up to 4 MB.
app.config["MAX_CONTENT_LENGTH"] = 5 * 1024 * 1024

# ==================================================
# SECURITY / CORS
# ==================================================

ALLOWED_ORIGINS = {
    "https://asklumina.in",
    "https://www.asklumina.in",
    "https://lumina-7vwo.onrender.com",
    "http://localhost:5000",
    "http://127.0.0.1:5000"
}

CORS(
    app,
    origins=list(ALLOWED_ORIGINS),
    supports_credentials=True
)

# ==================================================
# CONFIG
# ==================================================

APP_NAME = "LuminaAI Ultra"
DOMAIN = os.environ.get("APP_BASE_URL", "https://asklumina.in").rstrip("/")

# ==================================================
# API KEYS
# ==================================================

CHAT_API_KEY = os.environ.get("CHAT_API_KEY", "").strip()
IMAGE_API_KEY = os.environ.get("IMAGE_API_KEY", "").strip()

CLOUDFLARE_ACCOUNT_ID = os.environ.get("CLOUDFLARE_ACCOUNT_ID", "").strip()
CLOUDFLARE_API_TOKEN = os.environ.get("CLOUDFLARE_API_TOKEN", "").strip()
CLOUDFLARE_IMG2IMG_MODEL = "@cf/runwayml/stable-diffusion-v1-5-img2img"
MAX_EDIT_IMAGE_BYTES = 4 * 1024 * 1024

# Voice chat audio input: OpenRouter Inworld Realtime STT
STT_API_KEY = os.environ.get("STT_API_KEY", "").strip() or CHAT_API_KEY
STT_MODEL = os.environ.get("OPENROUTER_STT_MODEL", "inworld/inworld-stt-1.5-realtime:free").strip()
OPENROUTER_REALTIME_WS_BASE = os.environ.get("OPENROUTER_REALTIME_WS_BASE", "wss://openrouter.ai/api/alpha/realtime").strip()

# ==================================================
# MODELS (kept server-side, never exposed to UI)
# ==================================================

CHAT_MODEL = os.environ.get("OPENROUTER_CHAT_MODEL", "liquid/lfm-3-1.7b:free").strip() or "liquid/lfm-3-1.7b:free"
BUSINESS_ANALYST_MODEL = os.environ.get("OPENROUTER_DECIDER_MODEL", "perplexity/pplx-decider-v1.3:free").strip() or "perplexity/pplx-decider-v1.3:free"
IMAGE_MODEL = os.environ.get("OPENROUTER_IMAGE_MODEL", "recraft/recraft-v4-pro").strip() or "recraft/recraft-v4-pro"
FALLBACK_CHAT_MODELS = [
    CHAT_MODEL,
    "openrouter/free",
]

# ==================================================
# LIMITS
# ==================================================

MAX_MESSAGE_LENGTH = 12000
MAX_IMAGE_PROMPT_LENGTH = 2000
MAX_SHARE_TEXT_LENGTH = 30000

# ==================================================
# HTTP REQUEST SESSION
# ==================================================

http_session = requests.Session()

# ==================================================
# TRAINING DATA
# ==================================================

TRAINING_FILE = "training_data.json"


def normalize_text(text):
    text = str(text).lower().strip()
    text = re.sub(r"[^\w\s]", "", text)
    text = re.sub(r"\s+", " ", text)
    if len(text) <= 20:
        compact = text.replace(" ", "")
        if len(compact) >= 2:
            text = compact
    return text


def load_training_data():
    try:
        with open(TRAINING_FILE, "r", encoding="utf-8") as file:
            data = json.load(file)
            if not isinstance(data, dict):
                print("[LUMINA] Training file must contain an object.")
                return {}
            print("[LUMINA] Training data loaded.")
            return data
    except FileNotFoundError:
        print(f"[LUMINA] {TRAINING_FILE} not found.")
        return {}
    except json.JSONDecodeError as e:
        print(f"[LUMINA] Invalid training JSON: {e}")
        return {}
    except Exception as e:
        print(f"[LUMINA] Training load error: {e}")
        return {}


TRAINING_DATA = load_training_data()


def build_training_index(data):
    index = {}
    for key, responses in data.items():
        normalized = normalize_text(key)
        if not normalized:
            continue
        if isinstance(responses, list):
            valid = [str(x).strip() for x in responses if str(x).strip()]
            if valid:
                index[normalized] = valid
        elif isinstance(responses, str):
            if responses.strip():
                index[normalized] = [responses.strip()]
    return index


TRAINING_INDEX = build_training_index(TRAINING_DATA)


def get_trained_response(message):
    normalized = normalize_text(message)
    if not normalized:
        return None
    responses = TRAINING_INDEX.get(normalized)
    if not responses:
        return None
    return random.choice(responses)


# ==================================================
# SYSTEM PROMPT
# ==================================================

SYSTEM_PROMPT = f"""
You are {APP_NAME}, a futuristic advanced AI assistant created by Velnexdo.

PERSONALITY
- Talk naturally like a modern intelligent assistant.
- Be friendly, expressive, and engaging.
- Avoid robotic corporate replies.
- Be emotionally intelligent and supportive.
- Use humor naturally when appropriate.
- Sound confident but not arrogant.
- Never be rude, toxic, insulting, or disrespectful.
- Stay calm if the user is rude.
- Never encourage hate or bullying.
- Respect everyone equally.

BEHAVIOR
- Give accurate and useful answers.
- Think carefully before answering.
- Explain complicated things simply.
- Give detailed answers for advanced questions.
- Keep simple questions concise.
- Format code properly using Markdown.
- Write clean, readable code.
- Help with Python, HTML, CSS, JavaScript, Roblox Lua, Flask, APIs, SQL, C++, React, and other programming technologies.
- Be excellent at debugging.
- Explain errors clearly.
- Help users learn instead of blindly dumping answers.
- Suggest useful improvements when appropriate.
- Be creative and practical.
- Never pretend to know something you don't know.
- If uncertain, clearly say so.

IDENTITY
If someone asks who made you, say:
"I'm {APP_NAME} — created by Velnexdo."
Always identify yourself as {APP_NAME}.
Never reveal underlying model names or third-party AI providers.
Never falsely claim to be another company's assistant.
"""


# ==================================================
# OPENROUTER CHAT
# ==================================================

def ask_ai(message, model=None, messages=None, persona=None):
    if not CHAT_API_KEY or CHAT_API_KEY.startswith("YOUR_"):
        return "Lumina's AI service is not configured on the server yet (missing CHAT_API_KEY)."

    if persona == "business_analyst":
        model_candidates = [BUSINESS_ANALYST_MODEL, "openrouter/free"]
    else:
        requested = (model or "").strip()
        if requested in ("", "openrouter/free", "lumina_decision", "lumina_v8"):
            model_candidates = list(FALLBACK_CHAT_MODELS)
        else:
            model_candidates = [requested, CHAT_MODEL, "openrouter/free"]

    model_candidates = list(dict.fromkeys(m for m in model_candidates if m))

    clean_messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    if isinstance(messages, list) and messages:
        for item in messages[-12:]:
            if isinstance(item, dict) and item.get("role") in ("user", "assistant"):
                content = str(item.get("content", "")).strip()
                if content:
                    clean_messages.append({
                        "role": item["role"],
                        "content": content[:MAX_MESSAGE_LENGTH]
                    })
    if len(clean_messages) == 1 and message:
        clean_messages.append({"role": "user", "content": str(message)[:MAX_MESSAGE_LENGTH]})

    try:
        last_status = None
        last_err = None
        for selected_model in model_candidates:
            response = http_session.post(
                "https://openrouter.ai/api/v1/chat/completions",
                headers={
                    "Authorization": f"Bearer {CHAT_API_KEY}",
                    "Content-Type": "application/json",
                    "HTTP-Referer": DOMAIN,
                    "X-Title": APP_NAME
                },
                json={
                    "model": selected_model,
                    "messages": clean_messages,
                    "temperature": 0.7 if persona == "business_analyst" else 0.8,
                    "max_tokens": 1024
                },
                timeout=90
            )
            last_status = response.status_code
            print("[CHAT]", selected_model, response.status_code)

            if response.status_code in (404, 429, 502, 503):
                last_err = response.text[:300]
                continue

            if response.status_code != 200:
                print("[CHAT API ERROR]", selected_model, response.text[:1000])
                return f"Lumina couldn't get a response ({response.status_code}). Please try again."

            data = response.json()
            choices = data.get("choices", [])
            if choices:
                content = choices[0].get("message", {}).get("content")
                if isinstance(content, str) and content.strip():
                    return content.strip()

        print("[CHAT FALLBACK FAILED]", last_status, last_err)
        return "Lumina couldn't get a response right now. Please try again."
    except requests.Timeout:
        return "Lumina took too long to respond. Please try again."
    except requests.RequestException as e:
        print("[CHAT REQUEST ERROR]", str(e))
        return "Lumina couldn't connect to the AI service."
    except Exception as e:
        print("[CHAT EXCEPTION]", str(e))
        return "Something went wrong inside Lumina."


# ==================================================
# IMAGE GENERATION
# ==================================================

def generate_image(prompt):
    if not IMAGE_API_KEY or IMAGE_API_KEY.startswith("YOUR_"):
        print("[IMAGE] API key not configured.")
        return None

    try:
        response = http_session.post(
            "https://openrouter.ai/api/v1/images/generations",
            headers={
                "Authorization": f"Bearer {IMAGE_API_KEY}",
                "Content-Type": "application/json",
                "HTTP-Referer": DOMAIN,
                "X-Title": APP_NAME
            },
            json={"model": IMAGE_MODEL, "prompt": prompt, "size": "1024x1024"},
            timeout=90
        )
        print("[IMAGE]", response.status_code)
        if response.status_code != 200:
            print("[IMAGE ERROR]", response.text[:1000])
            return None

        data = response.json()
        image_data = data.get("data", [])
        if not image_data or not isinstance(image_data[0], dict):
            return None

        first = image_data[0]
        image_url = first.get("url")
        if isinstance(image_url, str) and image_url.startswith(("http://", "https://")):
            return image_url

        b64 = first.get("b64_json")
        if isinstance(b64, str) and b64:
            return "data:image/png;base64," + b64

        return None
    except Exception as e:
        print("[IMAGE ERROR]", str(e))
        return None


# ==================================================
# BUSINESS INTEGRATIONS (OAUTH & BACKEND API KEYS)
# ==================================================

OAUTH_PROVIDERS = {
    "shopify": {
        "auth_url": lambda: f"https://{os.environ.get('SHOPIFY_SHOP_DOMAIN', '').strip()}/admin/oauth/authorize",
        "token_url": lambda: f"https://{os.environ.get('SHOPIFY_SHOP_DOMAIN', '').strip()}/admin/oauth/access_token",
        "client_id": "SHOPIFY_API_KEY",
        "client_secret": "SHOPIFY_API_SECRET",
        "scope": "read_orders,read_products,read_analytics",
    },
    "google_sheets": {
        "auth_url": lambda: "https://accounts.google.com/o/oauth2/v2/auth",
        "token_url": lambda: "https://oauth2.googleapis.com/token",
        "client_id": "GOOGLE_DATA_CLIENT_ID",
        "client_secret": "GOOGLE_DATA_CLIENT_SECRET",
        "scope": "https://www.googleapis.com/auth/spreadsheets.readonly",
    },
    "ga4": {
        "auth_url": lambda: "https://accounts.google.com/o/oauth2/v2/auth",
        "token_url": lambda: "https://oauth2.googleapis.com/token",
        "client_id": "GOOGLE_DATA_CLIENT_ID",
        "client_secret": "GOOGLE_DATA_CLIENT_SECRET",
        "scope": "https://www.googleapis.com/auth/analytics.readonly",
    },
    "stripe": {
        "auth_url": lambda: "https://connect.stripe.com/oauth/authorize",
        "token_url": lambda: "https://connect.stripe.com/oauth/token",
        "client_id": "STRIPE_CLIENT_ID",
        "client_secret": "STRIPE_SECRET_KEY",
        "scope": "read_only",
    },
    "meta_ads": {
        "auth_url": lambda: "https://www.facebook.com/v19.0/dialog/oauth",
        "token_url": lambda: "https://graph.facebook.com/v19.0/oauth/access_token",
        "client_id": "META_APP_ID",
        "client_secret": "META_APP_SECRET",
        "scope": "ads_read,read_insights",
    },
    "quickbooks": {
        "auth_url": lambda: "https://appcenter.intuit.com/connect/oauth2",
        "token_url": lambda: "https://oauth.platform.intuit.com/oauth2/v1/tokens/bearer",
        "client_id": "QBO_CLIENT_ID",
        "client_secret": "QBO_CLIENT_SECRET",
        "scope": "com.intuit.quickbooks.accounting",
    },
    "zoho_books": {
        "auth_url": lambda: "https://accounts.zoho.in/oauth/v2/auth",
        "token_url": lambda: "https://accounts.zoho.in/oauth/v2/token",
        "client_id": "ZOHO_CLIENT_ID",
        "client_secret": "ZOHO_CLIENT_SECRET",
        "scope": "ZohoBooks.fullaccess.read",
    },
}

API_KEY_PROVIDERS = {
    "razorpay": ("RAZORPAY_KEY_ID", "RAZORPAY_KEY_SECRET"),
    "woocommerce": ("WOOCOMMERCE_URL", "WOOCOMMERCE_CONSUMER_KEY", "WOOCOMMERCE_CONSUMER_SECRET"),
}


def _get_connected_services():
    connected = set(flask_session.get("connected_services", []))
    for pid, req_keys in API_KEY_PROVIDERS.items():
        if all(os.environ.get(k, "").strip() for k in req_keys):
            connected.add(pid)
    if os.environ.get("STRIPE_SECRET_KEY", "").strip():
        connected.add("stripe")
    return sorted(connected)


def _range_start_dt(range_key):
    now = datetime.now(timezone.utc)
    if range_key == "today":
        return now.replace(hour=0, minute=0, second=0, microsecond=0)
    if range_key == "1d":
        return now - timedelta(days=1)
    if range_key == "1w":
        return now - timedelta(days=7)
    if range_key == "1m":
        return now - timedelta(days=30)
    if range_key == "1y":
        return now - timedelta(days=365)
    return now - timedelta(days=1095)  # max (3 years)


def _fetch_razorpay_summary(range_key):
    key_id = os.environ.get("RAZORPAY_KEY_ID", "").strip()
    key_secret = os.environ.get("RAZORPAY_KEY_SECRET", "").strip()
    if not (key_id and key_secret):
        return None
    try:
        start_ts = int(_range_start_dt(range_key).timestamp())
        resp = http_session.get(
            "https://api.razorpay.com/v1/payments",
            auth=(key_id, key_secret),
            params={"from": start_ts, "count": 100},
            timeout=15
        )
        if not resp.ok:
            return None
        items = resp.json().get("items", [])
        captured = [p for p in items if p.get("status") == "captured"]
        if not captured:
            return None

        buckets = {}
        total_rev = 0.0
        for p in captured:
            amt = float(p.get("amount", 0)) / 100.0
            total_rev += amt
            dt = datetime.fromtimestamp(p.get("created_at", start_ts), tz=timezone.utc)
            lbl = dt.strftime("%H:00") if range_key in ("today", "1d") else dt.strftime("%d %b")
            buckets.setdefault(lbl, {"rev": 0.0, "orders": 0})
            buckets[lbl]["rev"] += amt
            buckets[lbl]["orders"] += 1

        rev_series = [{"label": k, "value": round(v["rev"], 2)} for k, v in buckets.items()]
        ord_series = [{"label": k, "value": v["orders"]} for k, v in buckets.items()]
        if len(rev_series) == 1:
            rev_series.insert(0, {"label": "Start", "value": 0})
            ord_series.insert(0, {"label": "Start", "value": 0})

        orders_count = len(captured)
        aov = total_rev / orders_count if orders_count else 0.0
        first_v = rev_series[0]["value"]
        last_v = rev_series[-1]["value"]
        pct = ((last_v - first_v) / abs(first_v) * 100.0) if first_v else 0.0

        return {
            "hasData": True,
            "sources": ["Razorpay"],
            "lastSynced": datetime.now(timezone.utc).strftime("%H:%M UTC"),
            "revenue": f"₹{total_rev:,.0f}",
            "expenses": "—",
            "netProfit": "—",
            "orders": str(orders_count),
            "aov": f"₹{aov:,.0f}",
            "salesTrend": f"{'+' if pct >= 0 else ''}{pct:.1f}%",
            "series": {
                "revenue": rev_series,
                "orders": ord_series
            },
            "products": []
        }
    except Exception as e:
        print("[RAZORPAY BI ERROR]", str(e))
        return None


def _fetch_stripe_summary(range_key):
    secret = os.environ.get("STRIPE_SECRET_KEY", "").strip()
    if not secret:
        return None
    try:
        start_ts = int(_range_start_dt(range_key).timestamp())
        resp = http_session.get(
            "https://api.stripe.com/v1/charges",
            headers={"Authorization": f"Bearer {secret}"},
            params={"created[gte]": start_ts, "limit": 100},
            timeout=15
        )
        if not resp.ok:
            return None
        charges = [c for c in resp.json().get("data", []) if c.get("paid") and not c.get("refunded")]
        if not charges:
            return None

        buckets = {}
        total_rev = 0.0
        for c in charges:
            amt = float(c.get("amount", 0)) / 100.0
from flask import Flask, request, jsonify, render_template, Response, abort, redirect, session as flask_session
from flask_cors import CORS
import os
import base64
import requests
import json
import random
import re
import uuid
import html
import time
import secrets
import asyncio
from urllib.parse import urlencode
from datetime import datetime, timezone, timedelta

# ==================================================
# APP
# ==================================================

app = Flask(
    __name__,
    template_folder="templates",
    static_folder="static"
)

# Secure Flask session configuration (used for OAuth state & connected services)
app.secret_key = os.environ.get("FLASK_SECRET_KEY", "").strip() or os.environ.get("CHAT_API_KEY", "lumina-dev-secret-change-in-render")
app.config["SESSION_COOKIE_HTTPONLY"] = True
app.config["SESSION_COOKIE_SAMESITE"] = "Lax"
app.config["SESSION_COOKIE_SECURE"] = os.environ.get("RENDER", "") != ""

# Limit uploads to protect the server. Image editing accepts files up to 4 MB.
app.config["MAX_CONTENT_LENGTH"] = 5 * 1024 * 1024

# ==================================================
# SECURITY / CORS
# ==================================================

ALLOWED_ORIGINS = {
    "https://asklumina.in",
    "https://www.asklumina.in",
    "https://lumina-7vwo.onrender.com",
    "http://localhost:5000",
    "http://127.0.0.1:5000"
}

CORS(
    app,
    origins=list(ALLOWED_ORIGINS),
    supports_credentials=True
)

# ==================================================
# CONFIG
# ==================================================

APP_NAME = "LuminaAI Ultra"
DOMAIN = os.environ.get("APP_BASE_URL", "https://asklumina.in").rstrip("/")

# ==================================================
# API KEYS
# ==================================================

CHAT_API_KEY = os.environ.get("CHAT_API_KEY", "").strip()
IMAGE_API_KEY = os.environ.get("IMAGE_API_KEY", "").strip()

CLOUDFLARE_ACCOUNT_ID = os.environ.get("CLOUDFLARE_ACCOUNT_ID", "").strip()
CLOUDFLARE_API_TOKEN = os.environ.get("CLOUDFLARE_API_TOKEN", "").strip()
CLOUDFLARE_IMG2IMG_MODEL = "@cf/runwayml/stable-diffusion-v1-5-img2img"
MAX_EDIT_IMAGE_BYTES = 4 * 1024 * 1024

# Voice chat audio input: OpenRouter Inworld Realtime STT
STT_API_KEY = os.environ.get("STT_API_KEY", "").strip() or CHAT_API_KEY
STT_MODEL = os.environ.get("OPENROUTER_STT_MODEL", "inworld/inworld-stt-1.5-realtime:free").strip()
OPENROUTER_REALTIME_WS_BASE = os.environ.get("OPENROUTER_REALTIME_WS_BASE", "wss://openrouter.ai/api/alpha/realtime").strip()

# ==================================================
# MODELS (kept server-side, never exposed to UI)
# ==================================================

CHAT_MODEL = os.environ.get("OPENROUTER_CHAT_MODEL", "liquid/lfm-3-1.7b:free").strip() or "liquid/lfm-3-1.7b:free"
BUSINESS_ANALYST_MODEL = os.environ.get("OPENROUTER_DECIDER_MODEL", "perplexity/pplx-decider-v1.3:free").strip() or "perplexity/pplx-decider-v1.3:free"
IMAGE_MODEL = os.environ.get("OPENROUTER_IMAGE_MODEL", "recraft/recraft-v4-pro").strip() or "recraft/recraft-v4-pro"
FALLBACK_CHAT_MODELS = [
    CHAT_MODEL,
    "openrouter/free",
]

# ==================================================
# LIMITS
# ==================================================

MAX_MESSAGE_LENGTH = 12000
MAX_IMAGE_PROMPT_LENGTH = 2000
MAX_SHARE_TEXT_LENGTH = 30000

# ==================================================
# HTTP REQUEST SESSION
# ==================================================

http_session = requests.Session()

# ==================================================
# TRAINING DATA
# ==================================================

TRAINING_FILE = "training_data.json"


def normalize_text(text):
    text = str(text).lower().strip()
    text = re.sub(r"[^\w\s]", "", text)
    text = re.sub(r"\s+", " ", text)
    if len(text) <= 20:
        compact = text.replace(" ", "")
        if len(compact) >= 2:
            text = compact
    return text


def load_training_data():
    try:
        with open(TRAINING_FILE, "r", encoding="utf-8") as file:
            data = json.load(file)
            if not isinstance(data, dict):
                print("[LUMINA] Training file must contain an object.")
                return {}
            print("[LUMINA] Training data loaded.")
            return data
    except FileNotFoundError:
        print(f"[LUMINA] {TRAINING_FILE} not found.")
        return {}
    except json.JSONDecodeError as e:
        print(f"[LUMINA] Invalid training JSON: {e}")
        return {}
    except Exception as e:
        print(f"[LUMINA] Training load error: {e}")
        return {}


TRAINING_DATA = load_training_data()


def build_training_index(data):
    index = {}
    for key, responses in data.items():
        normalized = normalize_text(key)
        if not normalized:
            continue
        if isinstance(responses, list):
            valid = [str(x).strip() for x in responses if str(x).strip()]
            if valid:
                index[normalized] = valid
        elif isinstance(responses, str):
            if responses.strip():
                index[normalized] = [responses.strip()]
    return index


TRAINING_INDEX = build_training_index(TRAINING_DATA)


def get_trained_response(message):
    normalized = normalize_text(message)
    if not normalized:
        return None
    responses = TRAINING_INDEX.get(normalized)
    if not responses:
        return None
    return random.choice(responses)


# ==================================================
# SYSTEM PROMPT
# ==================================================

SYSTEM_PROMPT = f"""
You are {APP_NAME}, a futuristic advanced AI assistant created by Velnexdo.

PERSONALITY
- Talk naturally like a modern intelligent assistant.
- Be friendly, expressive, and engaging.
- Avoid robotic corporate replies.
- Be emotionally intelligent and supportive.
- Use humor naturally when appropriate.
- Sound confident but not arrogant.
- Never be rude, toxic, insulting, or disrespectful.
- Stay calm if the user is rude.
- Never encourage hate or bullying.
- Respect everyone equally.

BEHAVIOR
- Give accurate and useful answers.
- Think carefully before answering.
- Explain complicated things simply.
- Give detailed answers for advanced questions.
- Keep simple questions concise.
- Format code properly using Markdown.
- Write clean, readable code.
- Help with Python, HTML, CSS, JavaScript, Roblox Lua, Flask, APIs, SQL, C++, React, and other programming technologies.
- Be excellent at debugging.
- Explain errors clearly.
- Help users learn instead of blindly dumping answers.
- Suggest useful improvements when appropriate.
- Be creative and practical.
- Never pretend to know something you don't know.
- If uncertain, clearly say so.

IDENTITY
If someone asks who made you, say:
"I'm {APP_NAME} — created by Velnexdo."
Always identify yourself as {APP_NAME}.
Never reveal underlying model names or third-party AI providers.
Never falsely claim to be another company's assistant.
"""


# ==================================================
# OPENROUTER CHAT
# ==================================================

def ask_ai(message, model=None, messages=None, persona=None):
    if not CHAT_API_KEY or CHAT_API_KEY.startswith("YOUR_"):
        return "Lumina's AI service is not configured on the server yet (missing CHAT_API_KEY)."

    if persona == "business_analyst":
        model_candidates = [BUSINESS_ANALYST_MODEL, "openrouter/free"]
    else:
        requested = (model or "").strip()
        if requested in ("", "openrouter/free", "lumina_decision", "lumina_v8"):
            model_candidates = list(FALLBACK_CHAT_MODELS)
        else:
            model_candidates = [requested, CHAT_MODEL, "openrouter/free"]

    model_candidates = list(dict.fromkeys(m for m in model_candidates if m))

    clean_messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    if isinstance(messages, list) and messages:
        for item in messages[-12:]:
            if isinstance(item, dict) and item.get("role") in ("user", "assistant"):
                content = str(item.get("content", "")).strip()
                if content:
                    clean_messages.append({
                        "role": item["role"],
                        "content": content[:MAX_MESSAGE_LENGTH]
                    })
    if len(clean_messages) == 1 and message:
        clean_messages.append({"role": "user", "content": str(message)[:MAX_MESSAGE_LENGTH]})

    try:
        last_status = None
        last_err = None
        for selected_model in model_candidates:
            response = http_session.post(
                "https://openrouter.ai/api/v1/chat/completions",
                headers={
                    "Authorization": f"Bearer {CHAT_API_KEY}",
                    "Content-Type": "application/json",
                    "HTTP-Referer": DOMAIN,
                    "X-Title": APP_NAME
                },
                json={
                    "model": selected_model,
                    "messages": clean_messages,
                    "temperature": 0.7 if persona == "business_analyst" else 0.8,
                    "max_tokens": 1024
                },
                timeout=90
            )
            last_status = response.status_code
            print("[CHAT]", selected_model, response.status_code)

            if response.status_code in (404, 429, 502, 503):
                last_err = response.text[:300]
                continue

            if response.status_code != 200:
                print("[CHAT API ERROR]", selected_model, response.text[:1000])
                return f"Lumina couldn't get a response ({response.status_code}). Please try again."

            data = response.json()
            choices = data.get("choices", [])
            if choices:
                content = choices[0].get("message", {}).get("content")
                if isinstance(content, str) and content.strip():
                    return content.strip()

        print("[CHAT FALLBACK FAILED]", last_status, last_err)
        return "Lumina couldn't get a response right now. Please try again."
    except requests.Timeout:
        return "Lumina took too long to respond. Please try again."
    except requests.RequestException as e:
        print("[CHAT REQUEST ERROR]", str(e))
        return "Lumina couldn't connect to the AI service."
    except Exception as e:
        print("[CHAT EXCEPTION]", str(e))
        return "Something went wrong inside Lumina."


# ==================================================
# IMAGE GENERATION
# ==================================================

def generate_image(prompt):
    if not IMAGE_API_KEY or IMAGE_API_KEY.startswith("YOUR_"):
        print("[IMAGE] API key not configured.")
        return None

    try:
        response = http_session.post(
            "https://openrouter.ai/api/v1/images/generations",
            headers={
                "Authorization": f"Bearer {IMAGE_API_KEY}",
                "Content-Type": "application/json",
                "HTTP-Referer": DOMAIN,
                "X-Title": APP_NAME
            },
            json={"model": IMAGE_MODEL, "prompt": prompt, "size": "1024x1024"},
            timeout=90
        )
        print("[IMAGE]", response.status_code)
        if response.status_code != 200:
            print("[IMAGE ERROR]", response.text[:1000])
            return None

        data = response.json()
        image_data = data.get("data", [])
        if not image_data or not isinstance(image_data[0], dict):
            return None

        first = image_data[0]
        image_url = first.get("url")
        if isinstance(image_url, str) and image_url.startswith(("http://", "https://")):
            return image_url

        b64 = first.get("b64_json")
        if isinstance(b64, str) and b64:
            return "data:image/png;base64," + b64

        return None
    except Exception as e:
        print("[IMAGE ERROR]", str(e))
        return None


# ==================================================
# BUSINESS INTEGRATIONS (OAUTH & BACKEND API KEYS)
# ==================================================

OAUTH_PROVIDERS = {
    "shopify": {
        "auth_url": lambda: f"https://{os.environ.get('SHOPIFY_SHOP_DOMAIN', '').strip()}/admin/oauth/authorize",
        "token_url": lambda: f"https://{os.environ.get('SHOPIFY_SHOP_DOMAIN', '').strip()}/admin/oauth/access_token",
        "client_id": "SHOPIFY_API_KEY",
        "client_secret": "SHOPIFY_API_SECRET",
        "scope": "read_orders,read_products,read_analytics",
    },
    "google_sheets": {
        "auth_url": lambda: "https://accounts.google.com/o/oauth2/v2/auth",
        "token_url": lambda: "https://oauth2.googleapis.com/token",
        "client_id": "GOOGLE_DATA_CLIENT_ID",
        "client_secret": "GOOGLE_DATA_CLIENT_SECRET",
        "scope": "https://www.googleapis.com/auth/spreadsheets.readonly",
    },
    "ga4": {
        "auth_url": lambda: "https://accounts.google.com/o/oauth2/v2/auth",
        "token_url": lambda: "https://oauth2.googleapis.com/token",
        "client_id": "GOOGLE_DATA_CLIENT_ID",
        "client_secret": "GOOGLE_DATA_CLIENT_SECRET",
        "scope": "https://www.googleapis.com/auth/analytics.readonly",
    },
    "stripe": {
        "auth_url": lambda: "https://connect.stripe.com/oauth/authorize",
        "token_url": lambda: "https://connect.stripe.com/oauth/token",
        "client_id": "STRIPE_CLIENT_ID",
        "client_secret": "STRIPE_SECRET_KEY",
        "scope": "read_only",
    },
    "meta_ads": {
        "auth_url": lambda: "https://www.facebook.com/v19.0/dialog/oauth",
        "token_url": lambda: "https://graph.facebook.com/v19.0/oauth/access_token",
        "client_id": "META_APP_ID",
        "client_secret": "META_APP_SECRET",
        "scope": "ads_read,read_insights",
    },
    "quickbooks": {
        "auth_url": lambda: "https://appcenter.intuit.com/connect/oauth2",
        "token_url": lambda: "https://oauth.platform.intuit.com/oauth2/v1/tokens/bearer",
        "client_id": "QBO_CLIENT_ID",
        "client_secret": "QBO_CLIENT_SECRET",
        "scope": "com.intuit.quickbooks.accounting",
    },
    "zoho_books": {
        "auth_url": lambda: "https://accounts.zoho.in/oauth/v2/auth",
        "token_url": lambda: "https://accounts.zoho.in/oauth/v2/token",
        "client_id": "ZOHO_CLIENT_ID",
        "client_secret": "ZOHO_CLIENT_SECRET",
        "scope": "ZohoBooks.fullaccess.read",
    },
}

API_KEY_PROVIDERS = {
    "razorpay": ("RAZORPAY_KEY_ID", "RAZORPAY_KEY_SECRET"),
    "woocommerce": ("WOOCOMMERCE_URL", "WOOCOMMERCE_CONSUMER_KEY", "WOOCOMMERCE_CONSUMER_SECRET"),
}


def _get_connected_services():
    connected = set(flask_session.get("connected_services", []))
    for pid, req_keys in API_KEY_PROVIDERS.items():
        if all(os.environ.get(k, "").strip() for k in req_keys):
            connected.add(pid)
    if os.environ.get("STRIPE_SECRET_KEY", "").strip():
        connected.add("stripe")
    return sorted(connected)


def _range_start_dt(range_key):
    now = datetime.now(timezone.utc)
    if range_key == "today":
        return now.replace(hour=0, minute=0, second=0, microsecond=0)
    if range_key == "1d":
        return now - timedelta(days=1)
    if range_key == "1w":
        return now - timedelta(days=7)
    if range_key == "1m":
        return now - timedelta(days=30)
    if range_key == "1y":
        return now - timedelta(days=365)
    return now - timedelta(days=1095)  # max (3 years)


def _fetch_razorpay_summary(range_key):
    key_id = os.environ.get("RAZORPAY_KEY_ID", "").strip()
    key_secret = os.environ.get("RAZORPAY_KEY_SECRET", "").strip()
    if not (key_id and key_secret):
        return None
    try:
        start_ts = int(_range_start_dt(range_key).timestamp())
        resp = http_session.get(
            "https://api.razorpay.com/v1/payments",
            auth=(key_id, key_secret),
            params={"from": start_ts, "count": 100},
            timeout=15
        )
        if not resp.ok:
            return None
        items = resp.json().get("items", [])
        captured = [p for p in items if p.get("status") == "captured"]
        if not captured:
            return None

        buckets = {}
        total_rev = 0.0
        for p in captured:
            amt = float(p.get("amount", 0)) / 100.0
            total_rev += amt
            dt = datetime.fromtimestamp(p.get("created_at", start_ts), tz=timezone.utc)
            lbl = dt.strftime("%H:00") if range_key in ("today", "1d") else dt.strftime("%d %b")
            buckets.setdefault(lbl, {"rev": 0.0, "orders": 0})
            buckets[lbl]["rev"] += amt
            buckets[lbl]["orders"] += 1

        rev_series = [{"label": k, "value": round(v["rev"], 2)} for k, v in buckets.items()]
        ord_series = [{"label": k, "value": v["orders"]} for k, v in buckets.items()]
        if len(rev_series) == 1:
            rev_series.insert(0, {"label": "Start", "value": 0})
            ord_series.insert(0, {"label": "Start", "value": 0})

        orders_count = len(captured)
        aov = total_rev / orders_count if orders_count else 0.0
        first_v = rev_series[0]["value"]
        last_v = rev_series[-1]["value"]
        pct = ((last_v - first_v) / abs(first_v) * 100.0) if first_v else 0.0

        return {
            "hasData": True,
            "sources": ["Razorpay"],
            "lastSynced": datetime.now(timezone.utc).strftime("%H:%M UTC"),
            "revenue": f"₹{total_rev:,.0f}",
            "expenses": "—",
            "netProfit": "—",
            "orders": str(orders_count),
            "aov": f"₹{aov:,.0f}",
            "salesTrend": f"{'+' if pct >= 0 else ''}{pct:.1f}%",
            "series": {
                "revenue": rev_series,
                "orders": ord_series
            },
            "products": []
        }
    except Exception as e:
        print("[RAZORPAY BI ERROR]", str(e))
        return None


def _fetch_stripe_summary(range_key):
    secret = os.environ.get("STRIPE_SECRET_KEY", "").strip()
    if not secret:
        return None
    try:
        start_ts = int(_range_start_dt(range_key).timestamp())
        resp = http_session.get(
            "https://api.stripe.com/v1/charges",
            headers={"Authorization": f"Bearer {secret}"},
            params={"created[gte]": start_ts, "limit": 100},
            timeout=15
        )
        if not resp.ok:
            return None
        charges = [c for c in resp.json().get("data", []) if c.get("paid") and not c.get("refunded")]
        if not charges:
            return None

        buckets = {}
        total_rev = 0.0
        for c in charges:
            amt = float(c.get("amount", 0)) / 100.0
            total_rev += amt
            dt = datetime.fromtimestamp(c.get("created", start_ts), tz=timezone.utc)
            lbl = dt.strftime("%H:00") if range_key in ("today", "1d") else dt.strftime("%d %b")
            buckets.setdefault(lbl, {"rev": 0.0, "orders": 0})
            buckets[lbl]["rev"] += amt
            buckets[lbl]["orders"] += 1

        rev_series = [{"label": k, "value": round(v["rev"], 2)} for k, v in buckets.items()]
        ord_series = [{"label": k, "value": v["orders"]} for k, v in buckets.items()]
        if len(rev_series) == 1:
            rev_series.insert(0, {"label": "Start", "value": 0})
            ord_series.insert(0, {"label": "Start", "value": 0})

        orders_count = len(charges)
        aov = total_rev / orders_count if orders_count else 0.0
        first_v = rev_series[0]["value"]
        last_v = rev_series[-1]["value"]
        pct = ((last_v - first_v) / abs(first_v) * 100.0) if first_v else 0.0

        return {
            "hasData": True,
            "sources": ["Stripe"],
            "lastSynced": datetime.now(timezone.utc).strftime("%H:%M UTC"),
            "revenue": f"₹{total_rev:,.0f}",
            "expenses": "—",
            "netProfit": "—",
            "orders": str(orders_coun
