from flask import Flask, request, jsonify, render_template, Response, abort
from flask_cors import CORS
import os
import base64
import requests
import json
import random
import re
import uuid
import html
from datetime import datetime, timezone

# ==================================================
# APP
# ==================================================

app = Flask(
    __name__,
    template_folder="templates",
    static_folder="static"
)

# Limit uploads to protect the server. Image editing accepts files up to 4 MB.
app.config["MAX_CONTENT_LENGTH"] = 5 * 1024 * 1024

# ==================================================
# SECURITY / CORS
# ==================================================

ALLOWED_ORIGINS = {
    "https://asklumina.in",
    "https://www.asklumina.in",
    "http://localhost:5000",
    "http://127.0.0.1:5000"
}

CORS(
    app,
    origins=list(ALLOWED_ORIGINS),
    supports_credentials=False
)

# ==================================================
# CONFIG
# ==================================================

APP_NAME = "LuminaAI Ultra"
DOMAIN = "https://asklumina.in"

# ==================================================
# API KEYS
# ==================================================

CHAT_API_KEY = os.environ.get("CHAT_API_KEY", "").strip()
IMAGE_API_KEY = os.environ.get("IMAGE_API_KEY", "").strip()

CLOUDFLARE_ACCOUNT_ID = os.environ.get("CLOUDFLARE_ACCOUNT_ID", "").strip()
CLOUDFLARE_API_TOKEN = os.environ.get("CLOUDFLARE_API_TOKEN", "").strip()
CLOUDFLARE_IMG2IMG_MODEL = "@cf/runwayml/stable-diffusion-v1-5-img2img"
MAX_EDIT_IMAGE_BYTES = 4 * 1024 * 1024

# Primary STT model on Render: OpenRouter Inworld Realtime STT (replaces Fish Audio)
STT_API_KEY = os.environ.get("STT_API_KEY", "").strip() or CHAT_API_KEY
STT_MODEL = os.environ.get("OPENROUTER_STT_MODEL", "inworld/inworld-stt-1.5-realtime:free").strip()
OPENROUTER_REALTIME_WS_BASE = os.environ.get("OPENROUTER_REALTIME_WS_BASE", "wss://openrouter.ai/api/alpha/realtime").strip()

# JSON2VIDEO
JSON2VIDEO_API_KEY = os.environ.get("JSON2VIDEO_API_KEY", "").strip()
JSON2VIDEO_BASE_URL = "https://api.json2video.com/v2"

# ==================================================
# MODELS
# ==================================================

CHAT_MODEL = "poolside/laguna-xs-2.1:free"
IMAGE_MODEL = "recraft/recraft-v4-pro"

# ==================================================
# LIMITS
# ==================================================

MAX_MESSAGE_LENGTH = 12000
MAX_IMAGE_PROMPT_LENGTH = 2000
MAX_TTS_LENGTH = 5000
MAX_SHARE_TEXT_LENGTH = 30000

# ==================================================
# REQUEST SESSION
# ==================================================

session = requests.Session()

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
"I'm {APP_NAME} ✨ — created by Velnexdo."
Always identify yourself as {APP_NAME}.
Never falsely claim to be another company's assistant.
"""


# ==================================================
# OPENROUTER CHAT
# ==================================================

def ask_ai(message, model=None):
    if not CHAT_API_KEY or CHAT_API_KEY.startswith("YOUR_"):
        return "⚠️ Lumina's OpenRouter API key is not configured."

    selected_model = (model or CHAT_MODEL).strip() or CHAT_MODEL

    try:
        response = session.post(
            "https://openrouter.ai/api/v1/chat/completions",
            headers={
                "Authorization": f"Bearer {CHAT_API_KEY}",
                "Content-Type": "application/json",
                "HTTP-Referer": DOMAIN,
                "X-Title": APP_NAME
            },
            json={
                "model": selected_model,
                "provider": {"allow_fallbacks": True},
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": message}
                ],
                "temperature": 0.8,
                "top_p": 0.9,
                "max_tokens": 2048
            },
            timeout=90
        )
        print("[CHAT]", response.status_code)

        if response.status_code != 200:
            try:
                error_data = response.json()
            except Exception:
                error_data = {}
            error_message = error_data.get("error", {}).get("message") if isinstance(error_data.get("error"), dict) else None
            print("[CHAT API ERROR]", error_message or response.text[:1000])
            return "⚠️ Lumina couldn't get a response from the AI service right now. Please try again."

        data = response.json()
        choices = data.get("choices", [])
        if choices:
            content = choices[0].get("message", {}).get("content")
            if isinstance(content, str) and content.strip():
                return content.strip()

        return "⚠️ Lumina couldn't understand the AI response."
    except requests.Timeout:
        return "⚠️ Lumina took too long to respond. Please try again."
    except requests.RequestException as e:
        print("[CHAT REQUEST ERROR]", str(e))
        return "⚠️ Lumina couldn't connect to the AI service."
    except Exception as e:
        print("[CHAT EXCEPTION]", str(e))
        return "⚠️ Something went wrong inside Lumina."


# ==================================================
# JSON2VIDEO VIDEO GENERATION
# ==================================================

def _extract_project_id(data):
    if not isinstance(data, dict):
        return None
    for key in ("project", "project_id", "projectId", "id"):
        value = data.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    movie = data.get("movie")
    if isinstance(movie, dict):
        for key in ("project", "project_id", "projectId", "id"):
            value = movie.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()
    return None


def _extract_video_url(data):
    if not isinstance(data, dict):
        return None
    for key in ("url", "video_url", "videoUrl"):
        value = data.get(key)
        if isinstance(value, str) and value.startswith(("http://", "https://")):
            return value
    movie = data.get("movie")
    if isinstance(movie, dict):
        for key in ("url", "video_url", "videoUrl"):
            value = movie.get(key)
            if isinstance(value, str) and value.startswith(("http://", "https://")):
                return value
    return None


def generate_video(prompt):
    if not JSON2VIDEO_API_KEY or JSON2VIDEO_API_KEY.startswith(("YOUR_", "PASTE_", "REPLACE_")):
        return None, "JSON2Video API key is not configured on the server. Add JSON2VIDEO_API_KEY to your server environment."

    prompt = str(prompt).strip()
    if not prompt:
        return None, "Video prompt is missing."

    script_prompt = f"""Create a short 3-scene vertical video script for this topic: {prompt}
Return ONLY 3 short lines, one scene per line. No numbering, no markdown, no quotes.
Each line must be suitable as on-screen text and under 140 characters."""
    script_text = ask_ai(script_prompt)
    lines = [
        re.sub(r"^[-*\d.)\s]+", "", line).strip()
        for line in str(script_text).splitlines()
        if line.strip()
    ][:3]
    if not lines:
        lines = [prompt[:140]]

    scenes = [{"duration": 4, "elements": [{"type": "text", "text": line[:140], "style": "001"}]} for line in lines]
    movie = {"resolution": "full-hd", "scenes": scenes}
    headers = {"x-api-key": JSON2VIDEO_API_KEY, "Content-Type": "application/json"}

    try:
        response = session.post(f"{JSON2VIDEO_BASE_URL}/movies", headers=headers, json=movie, timeout=30)
        if response.status_code not in (200, 201, 202):
            print("[JSON2VIDEO CREATE ERROR]", response.status_code, response.text[:1000])
            return None, "JSON2Video could not create the video. Check your API key and quota."

        created = response.json()
        video_url = _extract_video_url(created)
        if video_url:
            return video_url, None

        project_id = _extract_project_id(created)
        if not project_id:
            return None, "JSON2Video did not return a project ID."

        for _ in range(60):
            response = session.get(
                f"{JSON2VIDEO_BASE_URL}/movies",
                headers={"x-api-key": JSON2VIDEO_API_KEY},
                params={"project": project_id},
                timeout=20
            )
            if response.status_code != 200:
                return None, f"JSON2Video status check failed (HTTP {response.status_code})."

            status_data = response.json()
            if isinstance(status_data, list):
                matching_movie = next(
                    (
                        item for item in status_data
                        if isinstance(item, dict)
                        and str(item.get("project") or item.get("project_id") or item.get("projectId") or item.get("id") or "") == str(project_id)
                    ),
                    None
                )
                status_data = matching_movie if matching_movie is not None else (status_data[0] if len(status_data) == 1 else {})

            video_url = _extract_video_url(status_data)
            if video_url:
                return video_url, None

            status_value = str(status_data.get("status") or status_data.get("movie", {}).get("status", "")).lower()
            if status_value in {"error", "failed", "failure", "cancelled", "canceled"}:
                return None, "JSON2Video failed while rendering the video."

            import time
            time.sleep(2)

        return None, "Video rendering is taking longer than expected. Please try again."
    except requests.Timeout:
        return None, "JSON2Video request timed out."
    except requests.RequestException as e:
        print("[JSON2VIDEO REQUEST ERROR]", str(e))
        return None, "Could not connect to JSON2Video."
    except Exception as e:
        print("[JSON2VIDEO ERROR]", str(e))
        return None, "Video generation failed."


# ==================================================
# IMAGE GENERATION
# ==================================================

def generate_image(prompt):
    if not IMAGE_API_KEY or IMAGE_API_KEY.startswith("YOUR_"):
        print("[IMAGE] API key not configured.")
        return None

    try:
        response = session.post(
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
        "chat_model": CHAT_MODEL,
        "stt_model": STT_MODEL,
        "stt_enabled": bool(STT_API_KEY and not STT_API_KEY.startswith("YOUR_")),
        "stt_ws_path": "/api/stt-stream",
        "image_enabled": bool(IMAGE_API_KEY and not IMAGE_API_KEY.startswith("YOUR_")),
        "image_editing_enabled": bool(CLOUDFLARE_ACCOUNT_ID and CLOUDFLARE_API_TOKEN),
        "video_enabled": bool(JSON2VIDEO_API_KEY and not JSON2VIDEO_API_KEY.startswith(("YOUR_", "PASTE_", "REPLACE_"))),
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
            return jsonify({"reply": "⚠️ Invalid request."}), 400

        msg = data.get("message", "")
        if not msg and isinstance(data.get("messages"), list):
            for item in reversed(data["messages"]):
                if isinstance(item, dict) and item.get("role") == "user":
                    msg = item.get("content", "")
                    break

        if not isinstance(msg, str):
            return jsonify({"reply": "⚠️ Message must be text."}), 400

        msg = msg.strip()
        if not msg:
            return jsonify({"reply": "Type something 😄"})

        if len(msg) > MAX_MESSAGE_LENGTH:
            return jsonify({"reply": f"⚠️ Your message is too long. Keep it under {MAX_MESSAGE_LENGTH:,} characters."}), 413

        trained = get_trained_response(msg)
        if trained is not None:
            reply = trained
            source = "training"
        else:
            reply = ask_ai(msg, model=data.get("model"))
            source = "model"

        return jsonify({
            "reply": reply,
            "mood": "happy",
            "source": source,
            "suggestions": ["Explain simply", "Give examples", "Help me code", "Fix my code", "Make it better"]
        })
    except Exception as e:
        print("[CHAT ROUTE ERROR]", str(e))
        return jsonify({"reply": "⚠️ Lumina encountered a server error. Please try again."}), 500


@app.route("/stt", methods=["POST"])
def stt_health_or_info():
    """Informational endpoint for clients checking Inworld Realtime STT configuration."""
    return jsonify({
        "model": STT_MODEL,
        "enabled": bool(STT_API_KEY and not STT_API_KEY.startswith("YOUR_")),
        "transport": "websocket",
        "path": "/api/stt-stream"
    })


# Optional WebSocket bridge if flask-sock is installed in the Render environment.
try:
    from flask_sock import Sock
    import asyncio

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


@app.route("/video", methods=["POST"])
def video():
    try:
        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            return jsonify({"error": "Invalid request."}), 400
        prompt = (data.get("prompt") or "").strip()
        if not prompt:
            return jsonify({"error": "Video prompt missing."}), 400
        if len(prompt) > MAX_MESSAGE_LENGTH:
            return jsonify({"error": "Video prompt is too long."}), 413

        video_url, error = generate_video(prompt)
        if error:
            return jsonify({"error": error}), 500

        return jsonify({"video": video_url, "download": video_url, "title": "Lumina Video"})
    except Exception as e:
        print("[VIDEO ROUTE ERROR]", str(e))
        return jsonify({"error": "Video generation failed."}), 500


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
        response = session.post(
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
  <div>✨ Created with LuminaAI Ultra</div>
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
        "video_configured": bool(JSON2VIDEO_API_KEY and not JSON2VIDEO_API_KEY.startswith(("YOUR_", "PASTE_", "REPLACE_"))),
        "sharing_enabled": True
    })


@app.errorhandler(404)
def not_found(error):
    if request.path.startswith("/api/"):
        return jsonify({"error": "Not found"}), 404
    return "<h1>404 ✨</h1><p>This Lumina page doesn't exist.</p><a href='/'>Go back to Lumina</a>", 404


@app.errorhandler(500)
def internal_error(error):
    return jsonify({"error": "Internal server error."}), 500


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 10000))
    app.run(host="0.0.0.0", port=port)
