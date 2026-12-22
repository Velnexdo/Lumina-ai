import csv
import io
import os
from decimal import Decimal, InvalidOperation
from flask import Blueprint, jsonify, request

bi_bp = Blueprint("lumina_bi", __name__)

BI_OAUTH_CONFIG = {
    "google_business_profile": {
        "env_client_id": "GOOGLE_CLIENT_ID",
        "scope": "https://www.googleapis.com/auth/business.manage",
        "auth_base": "https://accounts.google.com/o/oauth2/v2/auth",
    },
    "google_analytics": {
        "env_client_id": "GOOGLE_CLIENT_ID",
        "scope": "https://www.googleapis.com/auth/analytics.readonly",
        "auth_base": "https://accounts.google.com/o/oauth2/v2/auth",
    },
    "google_search_console": {
        "env_client_id": "GOOGLE_CLIENT_ID",
        "scope": "https://www.googleapis.com/auth/webmasters.readonly",
        "auth_base": "https://accounts.google.com/o/oauth2/v2/auth",
    },
    "shopify": {
        "env_client_id": "SHOPIFY_API_KEY",
        "scope": "read_orders,read_products,read_customers",
        "auth_base": None,
    },
    "woocommerce": {
        "env_client_id": "WOOCOMMERCE_CLIENT_ID",
        "scope": "read",
        "auth_base": None,
    },
}


@bi_bp.route("/api/integrations", methods=["GET"])
def bi_integrations():
    return jsonify({"connections": {}})


@bi_bp.route("/api/oauth/start/<provider_id>", methods=["GET"])
def bi_oauth_start(provider_id):
    cfg = BI_OAUTH_CONFIG.get(provider_id)
    if not cfg:
        return jsonify({"error": f"Unknown integration: {provider_id}"}), 404
    client_id = os.getenv(cfg["env_client_id"], "").strip()
    redirect_uri = os.getenv("LUMINA_OAUTH_REDIRECT_URI", "").strip()
    if not client_id or not redirect_uri or not cfg["auth_base"]:
        return jsonify({
            "error": (
                f"{provider_id} OAuth is not configured on Render yet. "
                f"Set {cfg['env_client_id']} and LUMINA_OAUTH_REDIRECT_URI."
            )
        }), 400
    auth_url = (
        f"{cfg['auth_base']}?client_id={client_id}"
        f"&redirect_uri={redirect_uri}&response_type=code"
        f"&scope={cfg['scope']}&access_type=offline&prompt=consent"
    )
    return jsonify({"auth_url": auth_url})


@bi_bp.route("/api/integrations/<provider_id>", methods=["DELETE"])
def bi_disconnect(provider_id):
    return jsonify({"ok": True, "disconnected": provider_id})


@bi_bp.route("/api/bi/summary", methods=["GET"])
def bi_summary():
    return jsonify({"has_live_data": False, "period": request.args.get("period", "monthly")})


@bi_bp.route("/api/bi/analyze", methods=["POST"])
def bi_analyze():
    file = request.files.get("file")
    if not file or not file.filename:
        return jsonify({"error": "No file uploaded."}), 400

    filename = file.filename.lower()
    raw = file.read()

    if filename.endswith(".csv"):
        text = raw.decode("utf-8", errors="replace")
        rows = list(csv.DictReader(io.StringIO(text)))
        total_rev = Decimal("0")
        total_exp = Decimal("0")
        for row in rows:
            for k, v in row.items():
                kl = (k or "").strip().lower()
                if not v:
                    continue
                clean = str(v).replace(",", "").replace("₹", "").strip()
                try:
                    val = Decimal(clean)
                except InvalidOperation:
                    continue
                if "rev" in kl or "sale" in kl or "income" in kl:
                    total_rev += val
                elif "exp" in kl or "cost" in kl or "spend" in kl:
                    total_exp += val
        net = total_rev - total_exp
        return jsonify({
            "has_live_data": False,
            "summary": (
                f"Parsed {len(rows)} row(s) from {file.filename}. "
                f"Revenue: ₹{total_rev:,.2f}, Expenses: ₹{total_exp:,.2f}, Net: ₹{net:,.2f}."
            ),
        })

    return jsonify({
        "has_live_data": False,
        "summary": f"Received {file.filename} ({len(raw)} bytes).",
    })


@bi_bp.route("/api/approvals", methods=["GET"])
def bi_approvals():
    return jsonify({"approvals": []})


@bi_bp.route("/api/approvals/<approval_id>", methods=["POST"])
def bi_decide_approval(approval_id):
    body = request.get_json(silent=True) or {}
    status = body.get("status", "pending")
    if status not in ("approved", "rejected"):
        return jsonify({"error": "Invalid status."}), 400
    return jsonify({"ok": True, "id": approval_id, "status": status})
