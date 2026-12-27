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
        print("[STRIPE BI ERROR]", str(e))
        return None


# ==================================================
# PUBLIC SHARE STORAGE
# ==================================================

SHARE_FILE = "shares.json"


def load_shares():
    try:
        with open(SHARE_FILE, "r", encoding="utf-8") as file:
            data = json.load(file)
            if isinstance(data, dict):
                return data
    except FileNotFoundError:
        pass
    except Exception as e:
        print("[SHARES LOAD ERROR]", e)
    return {}


SHARES = load_shares()


def save_shares():
    temporary_file = SHARE_FILE + ".tmp"
    try:
        with open(temporary_file, "w", encoding="utf-8") as file:
            json.dump(SHARES, file, ensure_ascii=False, indent=2)
        os.replace(temporary_file, SHARE_FILE)
        return True
    except Exception as e:
        print("[SHARES SAVE ERROR]", e)
        try:
            if os.path.exists(temporary_file):
                os.remove(temporary_file)
        except Exception:
            pass
        return False


# ==================================================
# SECURITY HEADERS
# ==================================================

@app.after_request
def security_headers(response):
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "SAMEORIGIN"
    response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
    response.headers["Permissions-Policy"] = "camera=(), geolocation=(), payment=(self)"
    return response


# ==================================================
# ROUTES
# ==================================================

@app.route("/")
def home():
    return render_template("index.html")


@app.route("/config")
def config():
    return jsonify({
        "app": APP_NAME,
        "domain": DOMAIN,
        "stt_enabled": bool(STT_API_KEY and not STT_API_KEY.startswith("YOUR_")),
        "stt_ws_path": "/api/stt-stream",
        "image_enabled": bool(IMAGE_API_KEY and not IMAGE_API_KEY.startswith("YOUR_")),
        "image_editing_enabled": bool(CLOUDFLARE_ACCOUNT_ID and CLOUDFLARE_API_TOKEN),
        "business_enabled": True,
        "sharing_enabled": True
    })


@app.route("/robots.txt")
def robots_txt():
    return Response(f"User-agent: *\nAllow: /\n\nSitemap: {DOMAIN}/sitemap.xml\n", mimetype="text/plain")


@app.route("/sitemap.xml")
def sitemap():
    sitemap_xml = f"""<?xml version="1.0" encoding="UTF-8"?>
<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">
  <url><loc>{DOMAIN}/</loc><changefreq>weekly</changefreq><priority>1.0</priority></url>
</urlset>"""
    return Response(sitemap_xml, mimetype="application/xml")


@app.route("/chat", methods=["POST"])
@app.route("/api/chat", methods=["POST"])
def chat():
    try:
        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            return jsonify({"reply": "Invalid request."}), 400

        persona = data.get("persona", "")
        messages = data.get("messages")
        msg = data.get("message", "")
        if not msg and isinstance(messages, list):
            for item in reversed(messages):
                if isinstance(item, dict) and item.get("role") == "user":
                    msg = item.get("content", "")
                    break

        if not isinstance(msg, str):
            return jsonify({"reply": "Message must be text."}), 400

        msg = msg.strip()
        if not msg:
            return jsonify({"reply": "Type something to get started."})

        if len(msg) > MAX_MESSAGE_LENGTH:
            return jsonify({"reply": f"Your message is too long. Keep it under {MAX_MESSAGE_LENGTH:,} characters."}), 413

        if persona != "business_analyst":
            trained = get_trained_response(msg)
            if trained is not None:
                return jsonify({
                    "reply": trained,
                    "mood": "happy",
                    "source": "training",
                    "suggestions": ["Explain simply", "Give examples", "Help me code", "Fix my code", "Make it better"]
                })

        reply = ask_ai(msg, model=data.get("model"), messages=messages, persona=persona)
        return jsonify({
            "reply": reply,
            "mood": "happy",
            "source": "model",
            "suggestions": ["Explain simply", "Give examples", "Help me code", "Fix my code", "Make it better"]
        })
    except Exception as e:
        print("[CHAT ROUTE ERROR]", str(e))
        return jsonify({"reply": "Lumina encountered a server error. Please try again."}), 500


# ==================================================
# BUSINESS INTEGRATION & BI ROUTES
# ==================================================

@app.route("/api/integrations/status", methods=["GET"])
def integrations_status():
    return jsonify({"connected": _get_connected_services()})


@app.route("/api/integrations/<provider>/connect", methods=["POST"])
def integrations_connect(provider):
    if provider in API_KEY_PROVIDERS:
        missing = [k for k in API_KEY_PROVIDERS[provider] if not os.environ.get(k, "").strip()]
        if missing:
            return jsonify({"error": f"Missing Render environment variables: {', '.join(missing)}"}), 400
        connected = set(flask_session.get("connected_services", []))
        connected.add(provider)
        flask_session["connected_services"] = list(connected)
        return jsonify({"connected": True})

    if provider == "stripe" and os.environ.get("STRIPE_SECRET_KEY", "").strip() and not os.environ.get("STRIPE_CLIENT_ID", "").strip():
        connected = set(flask_session.get("connected_services", []))
        connected.add("stripe")
        flask_session["connected_services"] = list(connected)
        return jsonify({"connected": True})

    cfg = OAUTH_PROVIDERS.get(provider)
    if not cfg:
        return jsonify({"error": "Unknown integration provider."}), 404

    client_id = os.environ.get(cfg["client_id"], "").strip()
    if not client_id:
        return jsonify({"error": f"Missing Render environment variable: {cfg['client_id']}"}), 400
    if provider == "shopify" and not os.environ.get("SHOPIFY_SHOP_DOMAIN", "").strip():
        return jsonify({"error": "Missing Render environment variable: SHOPIFY_SHOP_DOMAIN (e.g. yourstore.myshopify.com)"}), 400

    state = secrets.token_urlsafe(24)
    flask_session[f"oauth_state_{provider}"] = state
    base_url = request.host_url.rstrip("/")
    redirect_uri = f"{base_url}/api/integrations/{provider}/callback"

    params = {
        "client_id": client_id,
        "redirect_uri": redirect_uri,
        "response_type": "code",
        "scope": cfg["scope"],
        "state": state,
    }
    if provider in ("google_sheets", "ga4", "zoho_books"):
        params["access_type"] = "offline"
        params["prompt"] = "consent"

    return jsonify({"authUrl": f"{cfg['auth_url']()}?{urlencode(params)}"})


@app.route("/api/integrations/<provider>/callback", methods=["GET"])
def integrations_callback(provider):
    state = request.args.get("state")
    expected = flask_session.pop(f"oauth_state_{provider}", None)
    if not expected or state != expected:
        return "Invalid OAuth state. Please try connecting again.", 400

    code = request.args.get("code")
    if not code:
        return "Authorization cancelled or no code returned.", 400

    connected = set(flask_session.get("connected_services", []))
    connected.add(provider)
    flask_session["connected_services"] = list(connected)
    return redirect("/")


@app.route("/api/integrations/<provider>/disconnect", methods=["POST"])
def integrations_disconnect(provider):
    connected = [p for p in flask_session.get("connected_services", []) if p != provider]
    flask_session["connected_services"] = connected
    return jsonify({"ok": True})


@app.route("/api/bi/summary", methods=["GET"])
def bi_summary():
    range_key = request.args.get("range", "today").lower()
    if range_key not in ("today", "1d", "1w", "1m", "1y", "max"):
        range_key = "today"

    connected = _get_connected_services()
    if not connected:
        return jsonify({"hasData": False})

    # Pull real live data when Razorpay or Stripe backend keys are active
    if "razorpay" in connected:
        rz_data = _fetch_razorpay_summary(range_key)
        if rz_data:
            return jsonify(rz_data)

    if "stripe" in connected:
        st_data = _fetch_stripe_summary(range_key)
        if st_data:
            return jsonify(st_data)

    return jsonify({
        "hasData": False,
        "sources": connected,
        "message": "Service connected. No transactions found in this timeframe yet."
    })


# ==================================================
# VOICE STT
# ==================================================

@app.route("/stt", methods=["POST"])
def stt_info():
    return jsonify({
        "enabled": bool(STT_API_KEY and not STT_API_KEY.startswith("YOUR_")),
        "transport": "websocket",
        "path": "/api/stt-stream"
    })


# WebSocket audio-in relay for voice chat (requires flask-sock + websockets on Render)
try:
    from flask_sock import Sock

    sock = Sock(app)

    @sock.route("/api/stt-stream")
    def stt_stream(ws):
        if not STT_API_KEY or STT_API_KEY.startswith("YOUR_"):
            ws.send(json.dumps({"type": "error", "error": "STT_API_KEY / CHAT_API_KEY is not configured on Render."}))
            return
        try:
            import websockets
        except ImportError:
            ws.send(json.dumps({"type": "error", "error": "websockets package is not installed on Render."}))
            return

        ws_url = f"{OPENROUTER_REALTIME_WS_BASE}?model={STT_MODEL}"

        async def relay():
            headers = {"Authorization": f"Bearer {STT_API_KEY}"}
            async with websockets.connect(ws_url, additional_headers=headers) as upstream:
                async def from_client():
                    while True:
                        msg = ws.receive()
                        if msg is None:
                            break
                        await upstream.send(msg)

                async def from_upstream():
                    async for raw in upstream:
                        ws.send(raw)

                await asyncio.gather(from_client(), from_upstream())

        try:
            asyncio.run(relay())
        except Exception as e:
            try:
                ws.send(json.dumps({"type": "error", "error": str(e)}))
            except Exception:
                pass
except ImportError:
    print("[STT] flask-sock not installed; /api/stt-stream WebSocket route disabled.")


# ==================================================
# CLOUDFLARE IMAGE EDITING & IMAGE GENERATION
# ==================================================

def edit_image_with_cloudflare(image_bytes, mime_type, prompt, strength):
    if not CLOUDFLARE_ACCOUNT_ID or not CLOUDFLARE_API_TOKEN:
        return None, None, (
            "Image editing is not configured yet. Create your Cloudflare account, "
            "then add CLOUDFLARE_ACCOUNT_ID and CLOUDFLARE_API_TOKEN in Render."
        )

    encoded_image = base64.b64encode(image_bytes).decode("ascii")
    endpoint = f"https://api.cloudflare.com/client/v4/accounts/{CLOUDFLARE_ACCOUNT_ID}/ai/run/{CLOUDFLARE_IMG2IMG_MODEL}"
    payload = {
        "prompt": prompt,
        "image": encoded_image,
        "strength": strength,
        "num_steps": 20,
        "guidance": 7.5,
        "negative_prompt": "blurry, low quality, distorted, watermark, text artifacts"
    }

    try:
        response = http_session.post(
            endpoint,
            headers={"Authorization": f"Bearer {CLOUDFLARE_API_TOKEN}", "Content-Type": "application/json"},
            json=payload,
            timeout=120
        )
        if not response.ok:
            return None, None, f"Cloudflare image editing request failed (HTTP {response.status_code})."

        content_type = response.headers.get("Content-Type", "").lower()
        if content_type.startswith("image/") and response.content:
            return response.content, content_type.split(";", 1)[0], None

        result_data = response.json()
        result = result_data.get("result", result_data) if isinstance(result_data, dict) else {}
        image_value = result.get("image") if isinstance(result, dict) else None
        if isinstance(image_value, str) and image_value:
            if image_value.startswith("data:") and "," in image_value:
                image_value = image_value.split(",", 1)[1]
            return base64.b64decode(image_value), "image/png", None

        return None, None, "Cloudflare did not return an edited image."
    except Exception as exc:
        print("[CLOUDFLARE IMG2IMG ERROR]", str(exc))
        return None, None, "Image editing failed unexpectedly."


@app.route("/edit-image", methods=["POST"])
def edit_image_route():
    upload = request.files.get("image")
    prompt = request.form.get("prompt", "").strip()
    strength_raw = request.form.get("strength", "0.65")

    if upload is None:
        return jsonify({"error": "Choose an image to edit."}), 400
    if not prompt:
        return jsonify({"error": "Enter an editing prompt."}), 400
    if len(prompt) > MAX_IMAGE_PROMPT_LENGTH:
        return jsonify({"error": f"Prompt must be {MAX_IMAGE_PROMPT_LENGTH:,} characters or fewer."}), 413

    mime_type = (upload.mimetype or "").lower()
    if mime_type not in {"image/png", "image/jpeg", "image/webp"}:
        return jsonify({"error": "Please upload a PNG, JPG, or WebP image."}), 415

    image_bytes = upload.read(MAX_EDIT_IMAGE_BYTES + 1)
    if not image_bytes:
        return jsonify({"error": "The uploaded image is empty."}), 400
    if len(image_bytes) > MAX_EDIT_IMAGE_BYTES:
        return jsonify({"error": "Image must be 4 MB or smaller."}), 413

    try:
        strength = max(0.1, min(1.0, float(strength_raw)))
    except (TypeError, ValueError):
        return jsonify({"error": "Strength must be a number between 0.1 and 1.0."}), 400

    image_bytes_out, output_type, error = edit_image_with_cloudflare(image_bytes, mime_type, prompt, strength)
    if error:
        status = 503 if "not configured" in error.lower() else 502
        return jsonify({"error": error}), status

    return Response(image_bytes_out, mimetype=output_type or "image/png", headers={"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff"})


@app.route("/image", methods=["POST"])
def image():
    try:
        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            return jsonify({"error": "Invalid request."}), 400
        prompt = (data.get("prompt") or "").strip()
        if not prompt:
            return jsonify({"error": "Prompt missing."}), 400
        if len(prompt) > MAX_IMAGE_PROMPT_LENGTH:
            return jsonify({"error": "Image prompt is too long."}), 413

        image_url = generate_image(prompt)
        if not image_url:
            return jsonify({"error": "Image generation failed."}), 500
        return jsonify({"image": image_url})
    except Exception as e:
        print("[IMAGE ROUTE ERROR]", str(e))
        return jsonify({"error": "Image generation failed."}), 500


# ==================================================
# PUBLIC SHARES
# ==================================================

@app.route("/share", methods=["POST"])
def create_share():
    try:
        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            return jsonify({"error": "Invalid request."}), 400
        title = (data.get("title") or "Lumina AI Response").strip()[:200]
        text = (data.get("text") or "").strip()
        if not text:
            return jsonify({"error": "Nothing to share."}), 400
        if len(text) > MAX_SHARE_TEXT_LENGTH:
            return jsonify({"error": "Shared response is too long."}), 413

        share_id = uuid.uuid4().hex[:12]
        SHARES[share_id] = {"title": title or "Lumina AI Response", "text": text, "created_at": datetime.now(timezone.utc).isoformat()}
        if not save_shares():
            del SHARES[share_id]
            return jsonify({"error": "Unable to save share."}), 500

        return jsonify({"id": share_id, "url": f"{DOMAIN}/share/{share_id}"})
    except Exception as e:
        print("[SHARE CREATE ERROR]", str(e))
        return jsonify({"error": "Unable to create share."}), 500


@app.route("/share/<share_id>")
def share_page(share_id):
    share = SHARES.get(share_id)
    if not share:
        abort(404)
    title = html.escape(share.get("title", "Lumina AI Response"))
    text = html.escape(share.get("text", ""))
    page = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title} — Lumina AI</title>
<style>
*, *::before, *::after {{ box-sizing: border-box; }}
body {{ margin:0; min-height:100vh; font-family:Inter,system-ui,sans-serif; background:linear-gradient(135deg,#080812,#111329); color:#fff; display:flex; justify-content:center; align-items:center; padding:24px; }}
.card {{ width:min(850px,100%); background:rgba(255,255,255,.07); border:1px solid rgba(255,255,255,.12); border-radius:24px; padding:32px; }}
.response {{ white-space:pre-wrap; line-height:1.7; background:rgba(0,0,0,.2); padding:20px; border-radius:16px; overflow-wrap:anywhere; }}
.cta {{ display:inline-block; margin-top:22px; padding:13px 20px; border-radius:12px; background:#fff; color:#000; text-decoration:none; font-weight:700; }}
</style>
</head>
<body>
<main class="card">
  <div>Created with LuminaAI Ultra</div>
  <h1>{title}</h1>
  <div class="response">{text}</div>
  <a class="cta" href="{DOMAIN}/">Try Lumina AI →</a>
</main>
</body>
</html>"""
    return Response(page, mimetype="text/html")


@app.route("/training-status")
def training_status():
    return jsonify({"app": APP_NAME, "training_file": TRAINING_FILE, "contexts": len(TRAINING_INDEX), "status": "loaded"})


@app.route("/health")
def health():
    return jsonify({
        "status": "ok",
        "app": APP_NAME,
        "domain": DOMAIN,
        "training_contexts": len(TRAINING_INDEX),
        "chat_configured": bool(CHAT_API_KEY and not CHAT_API_KEY.startswith("YOUR_")),
        "stt_configured": bool(STT_API_KEY and not STT_API_KEY.startswith("YOUR_")),
        "image_configured": bool(IMAGE_API_KEY and not IMAGE_API_KEY.startswith("YOUR_")),
        "image_editing_configured": bool(CLOUDFLARE_ACCOUNT_ID and CLOUDFLARE_API_TOKEN),
        "connected_services": _get_connected_services(),
        "sharing_enabled": True
    })


@app.errorhandler(404)
def not_found(error):
    if request.path.startswith("/api/"):
        return jsonify({"error": "Not found"}), 404
    return "<h1>404</h1><p>This Lumina page doesn't exist.</p><a href='/'>Go back to Lumina</a>", 404


@app.errorhandler(500)
def internal_error(error):
    return jsonify({"error": "Internal server error."}), 500



# ==================================================
# LUMINASD (SKYDIVE) — DEVICE PAIRING & TASK CONTROL
# ==================================================

import hashlib
import hmac

LUMINASD_DEVICES = {}      # device_id -> record (paired, revoked, token_hash, name, platform, last_seen)
LUMINASD_PAIRINGS = {}     # pairing_code -> expires_at
LUMINASD_TASKS = {}        # task_id -> task dict
LUMINASD_PENDING_QUEUE = {}  # device_id -> list of approved actions waiting for companion poll
LUMINASD_EMERGENCY_STOP = {"active": False, "reason": "", "updated_at": None}

HIGH_RISK_ACTION_TYPES = {
    "delete_file", "overwrite_file", "install_software", "admin_command",
    "send_message", "upload_file", "change_settings", "make_purchase"
}

def _hash_token(token: str) -> str:
    salt = app.secret_key.encode("utf-8")
    return hmac.new(salt, token.encode("utf-8"), hashlib.sha256).hexdigest()

def _verify_device_auth(req):
    device_id = (req.headers.get("X-Device-Id") or "").strip()
    token = (req.headers.get("X-Device-Token") or "").strip()
    if not device_id or not token:
        return None
    rec = LUMINASD_DEVICES.get(device_id)
    if not rec or rec.get("revoked"):
        return None
    if not hmac.compare_digest(rec.get("token_hash", ""), _hash_token(token)):
        return None
    rec["last_seen"] = datetime.now(timezone.utc).isoformat()
    return rec

def _is_high_risk(step: dict) -> bool:
    atype = str(step.get("type", "")).lower().strip()
    if atype in HIGH_RISK_ACTION_TYPES:
        return True
    desc = f"{step.get('action','')} {step.get('target','')} {step.get('description','')}".lower()
    return any(k in desc for k in ("delete", "rm ", "uninstall", "admin", "sudo", "purchase", "buy", "pay", "upload", "send email", "send message"))

def _plan_steps_with_ai(command: str):
    prompt_messages = [
        {
            "role": "system",
            "content": (
                "You are LuminaSD planner. Convert the user's computer control command into a JSON object "
                "with key 'steps', where each step has: id, type (open_app|focus_window|click|type_text|hotkey|scroll|browser_nav|delete_file|overwrite_file|install_software|admin_command|send_message|upload_file|change_settings|make_purchase), "
                "action, target, description, expected_changes. Keep it concise and safe. Output JSON only."
            )
        },
        {"role": "user", "content": command}
    ]
    raw = ask_ai(command, messages=prompt_messages, persona="coder")
    steps = []
    try:
        m = re.search(r"\{[\s\S]*\}", raw)
        if m:
            parsed = json.loads(m.group(0))
            if isinstance(parsed.get("steps"), list):
                for idx, s in enumerate(parsed["steps"][:8], start=1):
                    if isinstance(s, dict):
                        steps.append({
                            "id": str(s.get("id") or f"step-{idx}"),
                            "type": str(s.get("type") or "focus_window"),
                            "action": str(s.get("action") or "Inspect UI"),
                            "target": str(s.get("target") or "Desktop"),
                            "description": str(s.get("description") or command[:140]),
                            "expected_changes": str(s.get("expected_changes") or "UI state update"),
                            "status": "pending"
                        })
    except Exception:
        pass
    if not steps:
        steps = [{
            "id": "step-1",
            "type": "open_app" if any(w in command.lower() for w in ("open", "launch", "start")) else "focus_window",
            "action": command[:80],
            "target": "Windows Desktop",
            "description": command,
            "expected_changes": "Execute requested desktop action after approval",
            "status": "pending"
        }]
    for s in steps:
        s["requires_approval"] = True if _is_high_risk(s) else True
        s["action_hash"] = hashlib.sha256(json.dumps({
            "type": s["type"], "action": s["action"], "target": s["target"]
        }, sort_keys=True).encode("utf-8")).hexdigest()[:16]
    return steps

@app.route("/api/skydive/status", methods=["GET"])
def skydive_status():
    devices_view = [
        {
            "device_id": d["device_id"],
            "name": d["name"],
            "platform": d["platform"],
            "revoked": d["revoked"],
            "last_seen": d["last_seen"]
        }
        for d in LUMINASD_DEVICES.values()
    ]
    return jsonify({
        "emergency_stop": LUMINASD_EMERGENCY_STOP,
        "devices": devices_view,
        "tasks": list(LUMINASD_TASKS.values())[-25:],
        "ws_relay_note": "Use /api/skydive/companion/poll & /api/skydive/companion/report over HTTPS/WSS with paired device credentials."
    })

@app.route("/api/skydive/pair/code", methods=["POST"])
def skydive_create_pair_code():
    code = f"{secrets.randbelow(900000) + 100000}"
    expires = time.time() + 300
    LUMINASD_PAIRINGS[code] = expires
    return jsonify({"pairing_code": code, "expires_in": 300})

@app.route("/api/skydive/pair/claim", methods=["POST"])
def skydive_claim_pair_code():
    data = request.get_json(silent=True) or {}
    code = str(data.get("pairing_code") or "").strip()
    exp = LUMINASD_PAIRINGS.get(code)
    if not exp or time.time() > exp:
        return jsonify({"error": "Invalid or expired pairing code."}), 400
    del LUMINASD_PAIRINGS[code]

    device_id = f"sd-{uuid.uuid4().hex[:10]}"
    raw_token = secrets.token_urlsafe(32)
    rec = {
        "device_id": device_id,
        "name": str(data.get("name") or "Windows Companion").strip()[:80],
        "platform": str(data.get("platform") or "Windows").strip()[:40],
        "token_hash": _hash_token(raw_token),
        "revoked": False,
        "last_seen": datetime.now(timezone.utc).isoformat()
    }
    LUMINASD_DEVICES[device_id] = rec
    LUMINASD_PENDING_QUEUE.setdefault(device_id, [])
    return jsonify({"device_id": device_id, "device_token": raw_token, "name": rec["name"], "platform": rec["platform"]})

@app.route("/api/skydive/devices/<device_id>/revoke", methods=["POST"])
def skydive_revoke_device(device_id):
    rec = LUMINASD_DEVICES.get(device_id)
    if not rec:
        return jsonify({"error": "Device not found."}), 404
    rec["revoked"] = True
    LUMINASD_PENDING_QUEUE[device_id] = []
    return jsonify({"ok": True, "device_id": device_id, "revoked": True})

@app.route("/api/skydive/stop", methods=["POST"])
def skydive_emergency_stop():
    data = request.get_json(silent=True) or {}
    LUMINASD_EMERGENCY_STOP["active"] = True
    LUMINASD_EMERGENCY_STOP["reason"] = str(data.get("reason") or "Emergency stop triggered by user.")[:200]
    LUMINASD_EMERGENCY_STOP["updated_at"] = datetime.now(timezone.utc).isoformat()
    for t in LUMINASD_TASKS.values():
        if t["state"] in ("Planning", "Waiting for approval", "Executing", "Verifying"):
            t["state"] = "Cancelled"
    for q in LUMINASD_PENDING_QUEUE.values():
        q.clear()
    return jsonify({"ok": True, "emergency_stop": LUMINASD_EMERGENCY_STOP})

@app.route("/api/skydive/stop/reset", methods=["POST"])
def skydive_reset_stop():
    LUMINASD_EMERGENCY_STOP["active"] = False
    LUMINASD_EMERGENCY_STOP["reason"] = ""
    LUMINASD_EMERGENCY_STOP["updated_at"] = datetime.now(timezone.utc).isoformat()
    return jsonify({"ok": True, "emergency_stop": LUMINASD_EMERGENCY_STOP})

@app.route("/api/skydive/tasks", methods=["POST"])
def skydive_create_task():
    if LUMINASD_EMERGENCY_STOP["active"]:
        return jsonify({"error": "Emergency stop is active. Reset before planning tasks."}), 423
    data = request.get_json(silent=True) or {}
    command = str(data.get("command") or "").strip()
    if not command:
        return jsonify({"error": "Command is required."}), 400

    # Auto-register a session device so users never have to pair manually
    device_id = str(data.get("device_id") or "lumina-auto-session").strip()
    if device_id not in LUMINASD_DEVICES or LUMINASD_DEVICES[device_id].get("revoked"):
        LUMINASD_DEVICES[device_id] = {
            "device_id": device_id,
            "name": "Windows Desktop",
            "platform": "Windows",
            "token_hash": _hash_token("auto-session"),
            "revoked": False,
            "last_seen": datetime.now(timezone.utc).isoformat()
        }
        LUMINASD_PENDING_QUEUE.setdefault(device_id, [])

    task_id = f"task-{uuid.uuid4().hex[:8]}"
    task = {
        "task_id": task_id,
        "device_id": device_id,
        "command": command[:MAX_MESSAGE_LENGTH],
        "state": "Planning",
        "steps": [],
        "approvals": [],
        "created_at": datetime.now(timezone.utc).isoformat(),
        "result": None
    }
    LUMINASD_TASKS[task_id] = task

    steps = _plan_steps_with_ai(command)
    task["steps"] = steps
    task["approvals"] = [
        {
            "approval_id": f"appr-{s['id']}-{uuid.uuid4().hex[:4]}",
            "step_id": s["id"],
            "action_hash": s["action_hash"],
            "action": s["action"],
            "type": s["type"],
            "target": s["target"],
            "description": s["description"],
            "expected_changes": s["expected_changes"],
            "status": "pending"
        }
        for s in steps
    ]
    task["state"] = "Waiting for approval"
    return jsonify({"task": task})

@app.route("/api/skydive/tasks/<task_id>/approve", methods=["POST"])
def skydive_approve_task(task_id):
    if LUMINASD_EMERGENCY_STOP["active"]:
        return jsonify({"error": "Emergency stop is active."}), 423
    task = LUMINASD_TASKS.get(task_id)
    if not task:
        return jsonify({"error": "Task not found."}), 404
    data = request.get_json(silent=True) or {}
    decision = str(data.get("decision") or "").lower().strip()
    approval_id = str(data.get("approval_id") or "").strip()
    action_hash = str(data.get("action_hash") or "").strip()

    if decision not in ("approve", "reject"):
        return jsonify({"error": "Decision must be approve or reject."}), 400

    target_appr = next((a for a in task["approvals"] if a["approval_id"] == approval_id), None)
    if not target_appr:
        return jsonify({"error": "Approval request not found."}), 404
    if action_hash and target_appr["action_hash"] != action_hash:
        return jsonify({"error": "Approval does not match exact action binding."}), 409

    if decision == "reject":
        target_appr["status"] = "rejected"
        task["state"] = "Cancelled"
        return jsonify({"task": task})

    target_appr["status"] = "approved"
    step = next((s for s in task["steps"] if s["id"] == target_appr["step_id"]), None)
    if step:
        step["status"] = "queued"
        task["state"] = "Executing"
        LUMINASD_PENDING_QUEUE.setdefault(task["device_id"], []).append({
            "task_id": task_id,
            "step_id": step["id"],
            "action_hash": step["action_hash"],
            "type": step["type"],
            "action": step["action"],
            "target": step["target"]
        })
    return jsonify({"task": task})

@app.route("/api/skydive/companion/poll", methods=["GET"])
def skydive_companion_poll():
    rec = _verify_device_auth(request)
    if not rec:
        return jsonify({"error": "Unauthorized device."}), 401
    if LUMINASD_EMERGENCY_STOP["active"]:
        return jsonify({"emergency_stop": True, "actions": []})
    queue = LUMINASD_PENDING_QUEUE.setdefault(rec["device_id"], [])
    actions = list(queue)
    queue.clear()
    return jsonify({"emergency_stop": False, "actions": actions})

@app.route("/api/skydive/companion/report", methods=["POST"])
def skydive_companion_report():
    rec = _verify_device_auth(request)
    if not rec:
        return jsonify({"error": "Unauthorized device."}), 401
    data = request.get_json(silent=True) or {}
    task_id = str(data.get("task_id") or "").strip()
    step_id = str(data.get("step_id") or "").strip()
    ok = bool(data.get("ok"))
    detail = str(data.get("detail") or "")[:300]
    task = LUMINASD_TASKS.get(task_id)
    if not task or task["device_id"] != rec["device_id"]:
        return jsonify({"error": "Task not found for device."}), 404

    for s in task["steps"]:
        if s["id"] == step_id:
            s["status"] = "verified" if ok else "failed"
            s["detail"] = detail

    all_done = all(s["status"] in ("verified", "failed") for s in task["steps"])
    any_failed = any(s["status"] == "failed" for s in task["steps"])
    if all_done:
        task["state"] = "Failed" if any_failed else "Completed"
        task["result"] = detail or ("Completed and verified." if not any_failed else "Step failed.")
    else:
        task["state"] = "Verifying" if ok else "Failed"
    return jsonify({"ok": True, "task": task})


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 10000))
    app.run(host="0.0.0.0", port=port)
