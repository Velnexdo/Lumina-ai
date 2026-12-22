from flask import Flask, request, jsonify, render_template, session as flask_session
from flask_cors import CORS
from PIL import Image, UnidentifiedImageError
from datetime import datetime, timezone, timedelta
from threading import Lock, RLock, Thread
import base64
import hashlib
import hmac
import io
import json
import logging
import math
import os
import random
import re
import shutil
import sqlite3
import time
import requests
import uuid

from bi_routes import bi_bp

app = Flask(__name__, template_folder="templates", static_folder="static")
app.config["MAX_CONTENT_LENGTH"] = 5 * 1024 * 1024
app.secret_key = os.environ.get("FLASK_SECRET_KEY", os.urandom(32))
app.register_blueprint(bi_bp)

APP_NAME = "LuminaAI Ultra"
DOMAIN = "https://asklumina.in"

ALLOWED_ORIGINS = [
    "https://asklumina.in",
    "https://www.asklumina.in",
    "http://localhost:5000",
    "http://127.0.0.1:5000",
]
CORS(app, origins=ALLOWED_ORIGINS, supports_credentials=False)

logging.basicConfig(level=os.environ.get("LOG_LEVEL", "INFO"))
logger = logging.getLogger("lumina")

CHAT_API_KEY = os.environ.get("CHAT_API_KEY", "").strip()
IMAGE_API_KEY = os.environ.get("IMAGE_API_KEY", "").strip() or CHAT_API_KEY

CLOUDFLARE_ACCOUNT_ID = os.environ.get("CLOUDFLARE_ACCOUNT_ID", "").strip()
CLOUDFLARE_API_TOKEN = os.environ.get("CLOUDFLARE_API_TOKEN", "").strip()
CF_I2I_MODEL = os.environ.get("CF_I2I_MODEL", "@cf/black-forest-labs/flux-2-klein-4b").strip()

FISH_AUDIO_API_KEY = os.environ.get("FISH_AUDIO_API_KEY", "").strip()
JSON2VIDEO_API_KEY = os.environ.get("JSON2VIDEO_API_KEY", "").strip()
JSON2VIDEO_BASE_URL = os.environ.get("JSON2VIDEO_BASE_URL", "https://api.json2video.com/v2").rstrip("/")

CHAT_MODEL = os.environ.get("CHAT_MODEL", "liquid/lfm-3-1.7b:free").strip()
IMAGE_MODEL = os.environ.get("IMAGE_MODEL", "recraft/recraft-v4-pro").strip()
FISH_MODEL_ID = os.environ.get("FISH_MODEL_ID", "933563129e564b19a115bedd57b7406a").strip()

DECIDE_API_NAME = "Lumina_Decide_API"
DECIDE_MODEL = os.environ.get("LUMINA_DECIDE_MODEL", "perplexity/pplx-decider-v1.3:free").strip()
LUMINA_DECIDE_API_KEY = os.environ.get("Lumina_Decide_API", "").strip()
LUMINA_DECIDE_ENDPOINT = os.environ.get(
    "LUMINA_DECIDE_ENDPOINT",
    "https://openrouter.ai/api/v1/chat/completions",
).strip()

MAX_MESSAGE_LENGTH = 12000
MAX_IMAGE_PROMPT_LENGTH = 2000
MAX_EDIT_IMAGE_BYTES = 4 * 1024 * 1024
MAX_TTS_LENGTH = 5000
MAX_SHARE_TEXT_LENGTH = 30000

session = requests.Session()
history_lock = Lock()
chat_history = {}

LEARNING_DB_PATH = os.environ.get("LUMINA_LEARNING_DB", "data/lumina_learning.db")
LEARNING_BACKUP_DIR = os.environ.get("LUMINA_BACKUP_DIR", "data/backups")

INJECTION_PATTERNS = [
    re.compile(r"ignore (all |previous |above )?instructions", re.IGNORECASE),
    re.compile(r"you are now (in )?(developer|system|jailbreak|dan) mode", re.IGNORECASE),
    re.compile(r"override system prompt", re.IGNORECASE),
    re.compile(r"<\|?(system|im_start|im_end)\|?>", re.IGNORECASE),
    re.compile(r"execute (shell|bash|cmd|powershell|rm -rf)", re.IGNORECASE),
]

SENSITIVE_PATTERNS = [
    ("email", re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")),
    ("phone", re.compile(r"(\+\d{1,3}[-\s]?)?\b\d{10}\b")),
    ("api_key_like", re.compile(r"\b(sk-|cfut_|AIza|ghp_)[A-Za-z0-9_-]{10,}\b")),
]

AUTHORITATIVE_DOMAINS = (
    ".gov", ".gov.in", ".edu", "docs.python.org", "developer.mozilla.org",
    "arxiv.org", "wikipedia.org", "web.dev", "pytorch.org",
    "flask.palletsprojects.com", "cloudflare.com", "developers.cloudflare.com",
)

MEMORY_CATEGORIES = (
    "user_memory", "conversation_memory", "general_knowledge",
    "verified_research", "programming_knowledge", "successful_experiences",
    "error_corrections", "learning_history",
)


def _utc_now():
    return datetime.now(timezone.utc).isoformat()


def _detect_injection(text):
    if not text:
        return False, []
    hits = [p.pattern for p in INJECTION_PATTERNS if p.search(text)]
    return bool(hits), hits


def _scan_sensitive(text):
    found = {}
    for label, pat in SENSITIVE_PATTERNS:
        m = pat.findall(text or "")
        if m:
            found[label] = [x if isinstance(x, str) else "".join(x) for x in m[:3]]
    return found


def _score_authority(url):
    if not url:
        return 0.2
    low = url.lower()
    if low.startswith(("https://", "http://")):
        if any(d in low for d in AUTHORITATIVE_DOMAINS):
            return 0.9
        if ".org/" in low or low.endswith(".org"):
            return 0.65
        return 0.45
    return 0.0


def _cosine_sim(a, b):
    ta = set(re.findall(r"[a-z0-9_]+", (a or "").lower()))
    tb = set(re.findall(r"[a-z0-9_]+", (b or "").lower()))
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / math.sqrt(len(ta) * len(tb))


class LuminaLearningSystem:
    def __init__(self, db_path=LEARNING_DB_PATH, backup_dir=LEARNING_BACKUP_DIR):
        self.db_path = db_path
        self.backup_dir = backup_dir
        self.learning_enabled = True
        self._lock = RLock()
        self._research_calls = []
        os.makedirs(os.path.dirname(os.path.abspath(self.db_path)), exist_ok=True)
        os.makedirs(self.backup_dir, exist_ok=True)
        self._init_db()

    def _connect(self):
        conn = sqlite3.connect(self.db_path, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        return conn

    def _init_db(self):
        with self._lock:
            conn = self._connect()
            try:
                conn.executescript("""
                    CREATE TABLE IF NOT EXISTS schema_migrations (
                        version INTEGER PRIMARY KEY,
                        applied_at TEXT NOT NULL,
                        description TEXT NOT NULL
                    );
                    CREATE TABLE IF NOT EXISTS knowledge_entries (
                        id TEXT PRIMARY KEY,
                        category TEXT NOT NULL,
                        title TEXT NOT NULL,
                        content TEXT NOT NULL,
                        source_type TEXT NOT NULL DEFAULT 'conversation',
                        source_ref TEXT NOT NULL DEFAULT '',
                        confidence REAL NOT NULL DEFAULT 0.65,
                        status TEXT NOT NULL DEFAULT 'approved',
                        version INTEGER NOT NULL DEFAULT 1,
                        content_hash TEXT NOT NULL,
                        expires_at TEXT,
                        created_at TEXT NOT NULL,
                        updated_at TEXT NOT NULL
                    );
                    CREATE INDEX IF NOT EXISTS idx_ke_hash ON knowledge_entries(content_hash);
                    CREATE TABLE IF NOT EXISTS knowledge_versions (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        knowledge_id TEXT NOT NULL,
                        version INTEGER NOT NULL,
                        content TEXT NOT NULL,
                        confidence REAL NOT NULL,
                        status TEXT NOT NULL,
                        reason TEXT NOT NULL,
                        created_at TEXT NOT NULL
                    );
                    CREATE TABLE IF NOT EXISTS feedback_events (
                        id TEXT PRIMARY KEY,
                        session_id TEXT NOT NULL,
                        message_ref TEXT NOT NULL DEFAULT '',
                        rating INTEGER NOT NULL,
                        correction TEXT NOT NULL DEFAULT '',
                        reliability_score REAL NOT NULL DEFAULT 0.75,
                        is_contradictory INTEGER NOT NULL DEFAULT 0,
                        created_at TEXT NOT NULL
                    );
                    CREATE TABLE IF NOT EXISTS research_sources (
                        id TEXT PRIMARY KEY,
                        query TEXT NOT NULL,
                        url TEXT NOT NULL,
                        title TEXT NOT NULL DEFAULT '',
                        authority_score REAL NOT NULL DEFAULT 0.5,
                        snippet TEXT NOT NULL DEFAULT '',
                        verified INTEGER NOT NULL DEFAULT 0,
                        retrieved_at TEXT NOT NULL
                    );
                    CREATE TABLE IF NOT EXISTS experience_logs (
                        id TEXT PRIMARY KEY,
                        session_id TEXT NOT NULL,
                        prompt_summary TEXT NOT NULL,
                        outcome TEXT NOT NULL,
                        quality_score REAL NOT NULL DEFAULT 0.5,
                        lesson TEXT NOT NULL DEFAULT '',
                        validated INTEGER NOT NULL DEFAULT 0,
                        created_at TEXT NOT NULL
                    );
                    CREATE TABLE IF NOT EXISTS learning_activity_log (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        module TEXT NOT NULL,
                        action TEXT NOT NULL,
                        details TEXT NOT NULL,
                        status TEXT NOT NULL DEFAULT 'ok',
                        created_at TEXT NOT NULL
                    );
                    CREATE TABLE IF NOT EXISTS regression_tests (
                        id TEXT PRIMARY KEY,
                        name TEXT NOT NULL,
                        prompt TEXT NOT NULL,
                        keywords_json TEXT NOT NULL DEFAULT '[]',
                        last_passed INTEGER,
                        last_score REAL,
                        last_run_at TEXT
                    );
                    CREATE TABLE IF NOT EXISTS evaluation_runs (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        accuracy REAL NOT NULL,
                        satisfaction REAL NOT NULL,
                        research_reliability REAL NOT NULL,
                        correction_rate REAL NOT NULL,
                        regression_pass_rate REAL NOT NULL,
                        sample_size INTEGER NOT NULL,
                        created_at TEXT NOT NULL
                    );
                """)
                conn.execute(
                    "INSERT OR IGNORE INTO schema_migrations (version, applied_at, description) VALUES (1, ?, 'Single-file self-improving schema')",
                    (_utc_now(),),
                )
                defaults = [
                    ("reg_id", "Identity check", "Who made Lumina AI?", ["lumina", "velnexdo"]),
                    ("reg_py", "Python dict", "Explain Python dictionary", ["key", "value"]),
                    ("reg_sec", "TLS safety", "How does HTTPS protect traffic?", ["encrypt", "tls"]),
                ]
                for tid, name, prompt, kw in defaults:
                    conn.execute(
                        "INSERT OR IGNORE INTO regression_tests (id, name, prompt, keywords_json) VALUES (?, ?, ?, ?)",
                        (tid, name, prompt, json.dumps(kw)),
                    )
                conn.commit()
            finally:
                conn.close()

    def log_activity(self, module, action, details, status="ok"):
        with self._lock:
            conn = self._connect()
            try:
                conn.execute(
                    "INSERT INTO learning_activity_log (module, action, details, status, created_at) VALUES (?, ?, ?, ?, ?)",
                    (module, action, str(details)[:800], status, _utc_now()),
                )
                conn.commit()
            finally:
                conn.close()

    def store_knowledge(self, category, title, content, source_type="conversation", source_ref="", confidence=0.65, status="approved", ttl_days=None, reason="store"):
        cat = category if category in MEMORY_CATEGORIES else "general_knowledge"
        text = (content or "").strip()
        if not text:
            return {"stored": False}
        norm = re.sub(r"\s+", " ", text.lower())
        chash = hashlib.sha256(f"{cat}:{norm}".encode("utf-8")).hexdigest()
        now = _utc_now()
        exp = (datetime.now(timezone.utc) + timedelta(days=ttl_days)).isoformat() if ttl_days else None
        with self._lock:
            conn = self._connect()
            try:
                dup = conn.execute("SELECT id, confidence FROM knowledge_entries WHERE content_hash = ?", (chash,)).fetchone()
                if dup:
                    new_c = min(1.0, max(dup["confidence"], float(confidence)) + 0.02)
                    conn.execute("UPDATE knowledge_entries SET confidence = ?, updated_at = ? WHERE id = ?", (new_c, now, dup["id"]))
                    conn.commit()
                    return {"stored": False, "duplicate": True, "id": dup["id"]}
                kid = f"mem_{uuid.uuid4().hex[:10]}"
                conn.execute(
                    """INSERT INTO knowledge_entries
                       (id, category, title, content, source_type, source_ref, confidence, status, version, content_hash, expires_at, created_at, updated_at)
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?, 1, ?, ?, ?, ?)""",
                    (kid, cat, (title or text[:60])[:120], text[:4000], source_type, source_ref[:300], float(confidence), status, chash, exp, now, now),
                )
                conn.execute(
                    "INSERT INTO knowledge_versions (knowledge_id, version, content, confidence, status, reason, created_at) VALUES (?, 1, ?, ?, ?, ?, ?)",
                    (kid, text[:4000], float(confidence), status, reason, now),
                )
                conn.commit()
                self.log_activity("memory", "stored", f"[{cat}] {kid}")
                return {"stored": True, "id": kid, "version": 1}
            finally:
                conn.close()

    def expire_stale(self):
        now = _utc_now()
        with self._lock:
            conn = self._connect()
            try:
                conn.execute(
                    "UPDATE knowledge_entries SET status = 'expired', updated_at = ? WHERE status = 'approved' AND expires_at IS NOT NULL AND expires_at <= ?",
                    (now, now),
                )
                conn.commit()
            finally:
                conn.close()

    def augment_prompt(self, message):
        self.expire_stale()
        injected, hits = _detect_injection(message)
        sensitive = _scan_sensitive(message)
        if not self.learning_enabled:
            return {"augmented_message": message, "injection": injected, "sensitive": list(sensitive.keys())}
        with self._lock:
            conn = self._connect()
            try:
                rows = [dict(r) for r in conn.execute("SELECT category, content, confidence FROM knowledge_entries WHERE status = 'approved' LIMIT 120").fetchall()]
                mistakes = [dict(r) for r in conn.execute("SELECT correction FROM feedback_events WHERE rating < 0 AND correction != '' AND is_contradictory = 0 ORDER BY created_at DESC LIMIT 3").fetchall()]
            finally:
                conn.close()
        ranked = sorted(rows, key=lambda r: _cosine_sim(message, r["content"]) + 0.1 * r["confidence"], reverse=True)
        top = [r for r in ranked if _cosine_sim(message, r["content"]) >= 0.08][:3]
        ctx = []
        if top:
            ctx.append("Verified Memory (reference only):\n" + "\n".join(f"- [{r['category']}] {r['content'][:180]}" for r in top))
        if mistakes:
            ctx.append("Past Corrections:\n" + "\n".join(f"- {m['correction'][:140]}" for m in mistakes))
        aug = f"{message}\n\n[Context]\n" + "\n\n".join(ctx) if ctx else message
        return {"augmented_message": aug, "injection": injected, "hits": hits, "sensitive": list(sensitive.keys())}

    def learn_async(self, session_id, user_message, assistant_reply, allow_sensitive=False):
        if not self.learning_enabled:
            return
        def _worker():
            try:
                msg = (user_message or "").strip()
                rep = (assistant_reply or "").strip()
                if not msg or not rep:
                    return
                injected, _ = _detect_injection(msg)
                needs_consent = bool(_scan_sensitive(msg)) and not allow_sensitive
                score = 0.72
                if len(rep) < 15:
                    score -= 0.25
                if any(w in rep.lower() for w in ("error", "unavailable", "failed")):
                    score -= 0.35
                if injected:
                    score = 0.1
                score = max(0.0, min(1.0, round(score, 3)))
                outcome = "success" if score >= 0.55 and not injected else "needs_review"
                compact = " ".join(rep.split())[:180]
                lesson = f"Q: {msg[:100]} -> {compact}" if outcome == "success" and len(rep) >= 35 else ""
                eid = f"exp_{uuid.uuid4().hex[:10]}"
                now = _utc_now()
                with self._lock:
                    conn = self._connect()
                    try:
                        conn.execute(
                            "INSERT INTO experience_logs (id, session_id, prompt_summary, outcome, quality_score, lesson, validated, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                            (eid, session_id, msg[:200], outcome, score, lesson, 1 if (outcome == "success" and not needs_consent) else 0, now),
                        )
                        conn.commit()
                    finally:
                        conn.close()
                if lesson and not needs_consent and outcome == "success":
                    cat = "programming_knowledge" if any(k in msg.lower() for k in ("code", "python", "luau", "sql", "api", "bug")) else "successful_experiences"
                    self.store_knowledge(cat, msg[:70], lesson, source_type="experience", source_ref=eid, confidence=score, status="approved" if score >= 0.7 else "pending_validation")
                self.log_activity("experience", "evaluated", f"{eid} outcome={outcome} score={score}")
            except Exception as exc:
                self.log_activity("engine", "async_error", str(exc), status="error")
        Thread(target=_worker, daemon=True).start()

    def record_feedback(self, session_id, rating, correction="", message_ref=""):
        val = 1 if int(rating) >= 0 else -1
        corr = (correction or "").strip()[:1200]
        injected, _ = _detect_injection(corr)
        rel = 0.1 if injected else 0.75
        contra = 1 if injected else 0
        with self._lock:
            conn = self._connect()
            try:
                recent = conn.execute("SELECT rating FROM feedback_events WHERE session_id = ? ORDER BY created_at DESC LIMIT 2", (session_id,)).fetchall()
                if recent and any(r["rating"] != val for r in recent):
                    contra = 1
                    rel = min(rel, 0.35)
                fid = f"fb_{uuid.uuid4().hex[:10]}"
                conn.execute(
                    "INSERT INTO feedback_events (id, session_id, message_ref, rating, correction, reliability_score, is_contradictory, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                    (fid, session_id, message_ref[:100], val, corr, rel, contra, _utc_now()),
                )
                conn.commit()
            finally:
                conn.close()
        if val < 0 and corr and not injected:
            self.store_knowledge("error_corrections", corr[:70], corr, source_type="feedback", source_ref=fid, confidence=rel, status="pending_validation" if contra else "approved")
        self.log_activity("feedback", "recorded", f"{fid} rating={val} contra={contra}", status="warn" if contra else "ok")
        return {"id": fid, "rating": val, "reliability_score": rel, "is_contradictory": bool(contra), "flagged_injection": injected}

    def research(self, query, sources=None):
        q = (query or "").strip()[:240]
        if not q:
            return {"ok": False, "error": "Query required.", "sources": []}
        now_ts = time.time()
        self._research_calls = [t for t in self._research_calls if now_ts - t < 60.0]
        if len(self._research_calls) >= 12:
            return {"ok": False, "error": "Research rate limit reached.", "sources": []}
        self._research_calls.append(now_ts)
        collected = []
        for s in (sources or [])[:5]:
            url = str(s.get("url", "")).strip()
            auth = _score_authority(url)
            item = {
                "id": f"src_{uuid.uuid4().hex[:8]}",
                "query": q,
                "url": url,
                "title": str(s.get("title", ""))[:140],
                "authority_score": auth,
                "snippet": re.sub(r"[\x00-\x1f]", " ", str(s.get("snippet", "")))[:600],
                "verified": 1 if auth >= 0.65 else 0,
                "retrieved_at": _utc_now(),
            }
            collected.append(item)
            if item["verified"]:
                self.store_knowledge("verified_research", item["title"] or q[:70], f"{item['snippet']} ({url})", source_type="research", source_ref=url, confidence=auth, ttl_days=90)
        with self._lock:
            conn = self._connect()
            try:
                for it in collected:
                    conn.execute(
                        "INSERT INTO research_sources (id, query, url, title, authority_score, snippet, verified, retrieved_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                        (it["id"], it["query"], it["url"], it["title"], it["authority_score"], it["snippet"], it["verified"], it["retrieved_at"]),
                    )
                conn.commit()
            finally:
                conn.close()
        return {"ok": True, "query": q, "sources": collected}

    def review_knowledge(self, entry_id, action="approve", reason="review"):
        status = "approved" if action == "approve" else "rejected"
        with self._lock:
            conn = self._connect()
            try:
                row = conn.execute("SELECT * FROM knowledge_entries WHERE id = ?", (entry_id,)).fetchone()
                if not row:
                    return {"success": False, "error": "Entry not found."}
                nv = int(row["version"]) + 1
                now = _utc_now()
                conn.execute("UPDATE knowledge_entries SET status = ?, version = ?, updated_at = ? WHERE id = ?", (status, nv, now, entry_id))
                conn.execute("INSERT INTO knowledge_versions (knowledge_id, version, content, confidence, status, reason, created_at) VALUES (?, ?, ?, ?, ?, ?, ?)", (entry_id, nv, row["content"], row["confidence"], status, reason, now))
                conn.commit()
                return {"success": True, "id": entry_id, "status": status, "version": nv}
            finally:
                conn.close()

    def rollback_knowledge(self, entry_id):
        with self._lock:
            conn = self._connect()
            try:
                cur = conn.execute("SELECT * FROM knowledge_entries WHERE id = ?", (entry_id,)).fetchone()
                if not cur:
                    return {"success": False, "error": "Entry not found."}
                prev = conn.execute("SELECT * FROM knowledge_versions WHERE knowledge_id = ? AND version < ? ORDER BY version DESC LIMIT 1", (entry_id, cur["version"])).fetchone()
                if not prev:
                    return {"success": False, "error": "No previous version."}
                self.create_backup("pre_rollback")
                nv = int(cur["version"]) + 1
                now = _utc_now()
                conn.execute("UPDATE knowledge_entries SET content = ?, confidence = ?, status = 'approved', version = ?, updated_at = ? WHERE id = ?", (prev["content"], prev["confidence"], nv, now, entry_id))
                conn.execute("INSERT INTO knowledge_versions (knowledge_id, version, content, confidence, status, reason, created_at) VALUES (?, ?, ?, ?, 'approved', ?, ?)", (entry_id, nv, prev["content"], prev["confidence"], f"rollback_v{prev['version']}", now))
                conn.commit()
                return {"success": True, "id": entry_id, "version": nv}
            finally:
                conn.close()

    def create_backup(self, label="manual"):
        with self._lock:
            stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
            fname = f"lumina_learning_{stamp}_{label[:16]}.db"
            dest = os.path.join(self.backup_dir, fname)
            src = self._connect()
            try:
                src.execute("PRAGMA wal_checkpoint(FULL);")
                dst = sqlite3.connect(dest)
                try:
                    src.backup(dst)
                finally:
                    dst.close()
            finally:
                src.close()
            self.log_activity("anti_forgetting", "backup", fname)
            return {"success": True, "file": fname}

    def restore_backup(self, filename):
        safe = os.path.basename(filename or "")
        path = os.path.join(self.backup_dir, safe)
        if not os.path.isfile(path):
            return {"success": False, "error": "Backup not found."}
        with self._lock:
            self.create_backup("pre_restore")
            shutil.copy2(path, self.db_path)
            self.log_activity("anti_forgetting", "restore", safe)
        return {"success": True, "restored_from": safe}

    def run_regression_and_eval(self, responder_fn):
        with self._lock:
            conn = self._connect()
            try:
                tests = [dict(r) for r in conn.execute("SELECT * FROM regression_tests").fetchall()]
            finally:
                conn.close()
        passed = 0
        results = []
        now = _utc_now()
        for t in tests:
            kws = json.loads(t.get("keywords_json") or "[]")
            ans = (responder_fn(t["prompt"]) or "").lower()
            hits = sum(1 for k in kws if k.lower() in ans)
            score = round(hits / len(kws), 3) if kws else 1.0
            ok = 1 if score >= 0.5 else 0
            passed += ok
            results.append({"id": t["id"], "passed": bool(ok), "score": score})
            with self._lock:
                conn = self._connect()
                try:
                    conn.execute("UPDATE regression_tests SET last_passed = ?, last_score = ?, last_run_at = ? WHERE id = ?", (ok, score, now, t["id"]))
                    conn.commit()
                finally:
                    conn.close()
        reg_rate = round(passed / len(tests), 3) if tests else 1.0
        snap = self.dashboard_snapshot()
        m = snap["metrics"]
        with self._lock:
            conn = self._connect()
            try:
                conn.execute(
                    "INSERT INTO evaluation_runs (accuracy, satisfaction, research_reliability, correction_rate, regression_pass_rate, sample_size, created_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (m["avg_quality"] or 0.0, m["satisfaction"] or 0.0, m["research_reliability"] or 0.0, m["correction_rate"] or 0.0, reg_rate, m["experiences_count"], now),
                )
                conn.commit()
            finally:
                conn.close()
        return {"regression": {"total": len(tests), "passed": passed, "pass_rate": reg_rate, "results": results}, "metrics": self.dashboard_snapshot()["metrics"]}

    def dashboard_snapshot(self):
        with self._lock:
            conn = self._connect()
            try:
                total_k = conn.execute("SELECT COUNT(*) AS c FROM knowledge_entries").fetchone()["c"]
                approved_k = conn.execute("SELECT COUNT(*) AS c FROM knowledge_entries WHERE status='approved'").fetchone()["c"]
                pending_k = conn.execute("SELECT COUNT(*) AS c FROM knowledge_entries WHERE status='pending_validation'").fetchone()["c"]
                rejected_k = conn.execute("SELECT COUNT(*) AS c FROM knowledge_entries WHERE status='rejected'").fetchone()["c"]
                verified_r = conn.execute("SELECT COUNT(*) AS c FROM research_sources WHERE verified=1").fetchone()["c"]
                total_r = conn.execute("SELECT COUNT(*) AS c FROM research_sources").fetchone()["c"]
                fb_total = conn.execute("SELECT COUNT(*) AS c FROM feedback_events").fetchone()["c"]
                fb_pos = conn.execute("SELECT COUNT(*) AS c FROM feedback_events WHERE rating > 0").fetchone()["c"]
                fb_neg = conn.execute("SELECT COUNT(*) AS c FROM feedback_events WHERE rating < 0").fetchone()["c"]
                exp_total = conn.execute("SELECT COUNT(*) AS c FROM experience_logs").fetchone()["c"]
                lessons = conn.execute("SELECT COUNT(*) AS c FROM experience_logs WHERE lesson != ''").fetchone()["c"]
                avg_q = conn.execute("SELECT AVG(quality_score) AS a FROM experience_logs").fetchone()["a"]
                last_act = conn.execute("SELECT MAX(created_at) AS t FROM learning_activity_log").fetchone()["t"]
                activity = [dict(r) for r in conn.execute("SELECT * FROM learning_activity_log ORDER BY id DESC LIMIT 30").fetchall()]
                knowledge = [dict(r) for r in conn.execute("SELECT * FROM knowledge_entries ORDER BY updated_at DESC LIMIT 40").fetchall()]
                feedback = [dict(r) for r in conn.execute("SELECT * FROM feedback_events ORDER BY created_at DESC LIMIT 30").fetchall()]
                sources = [dict(r) for r in conn.execute("SELECT * FROM research_sources ORDER BY retrieved_at DESC LIMIT 25").fetchall()]
                experiences = [dict(r) for r in conn.execute("SELECT * FROM experience_logs ORDER BY created_at DESC LIMIT 25").fetchall()]
                eval_runs = list(reversed([dict(r) for r in conn.execute("SELECT * FROM evaluation_runs ORDER BY id DESC LIMIT 15").fetchall()]))
            finally:
                conn.close()
        backups = sorted([f for f in os.listdir(self.backup_dir) if f.endswith(".db")], reverse=True)[:15]
        return {
            "learning_enabled": self.learning_enabled,
            "metrics": {
                "total_knowledge_entries": total_k,
                "approved_knowledge_entries": approved_k,
                "pending_knowledge_validation": pending_k,
                "rejected_learning_entries": rejected_k,
                "verified_research_entries": verified_r,
                "total_research_sources": total_r,
                "feedback_received": fb_total,
                "lessons_learned": lessons,
                "experiences_count": exp_total,
                "avg_quality": round(float(avg_q), 3) if avg_q is not None else None,
                "satisfaction": round(fb_pos / fb_total, 3) if fb_total else None,
                "correction_rate": round(fb_neg / fb_total, 3) if fb_total else None,
                "research_reliability": round(verified_r / total_r, 3) if total_r else None,
                "last_learning_activity": last_act,
                "evaluation_history": eval_runs,
            },
            "activity_log": activity,
            "knowledge_entries": knowledge,
            "feedback_history": feedback,
            "research_sources": sources,
            "experiences": experiences,
            "backups": backups,
        }


learning_system = LuminaLearningSystem()

SYSTEM_PROMPT = f"""
You are {APP_NAME}, a futuristic AI assistant created by Velnexdo.
Be friendly, accurate, useful, respectful, and natural.
If asked who made you, say: "I'm {APP_NAME} — created by Velnexdo."
""".strip()


def ask_ai(message, session_id="default"):
    if not CHAT_API_KEY:
        return "Chat service is not configured yet. Please set CHAT_API_KEY on the server."
    with history_lock:
        prior = chat_history.get(session_id, [])[-10:].copy()
    aug = learning_system.augment_prompt(str(message)[:MAX_MESSAGE_LENGTH])
    messages = [{"role": "system", "content": SYSTEM_PROMPT}] + prior + [{"role": "user", "content": aug["augmented_message"]}]
    response = session.post(
        "https://openrouter.ai/api/v1/chat/completions",
        headers={"Authorization": f"Bearer {CHAT_API_KEY}", "Content-Type": "application/json", "HTTP-Referer": DOMAIN, "X-Title": APP_NAME},
        json={"model": CHAT_MODEL, "messages": messages, "temperature": 0.7, "top_p": 0.95, "max_tokens": 4096},
        timeout=90,
    )
    response.raise_for_status()
    reply = response.json()["choices"][0]["message"]["content"]
    with history_lock:
        chat_history.setdefault(session_id, []).extend([
            {"role": "user", "content": str(message)[:MAX_MESSAGE_LENGTH]},
            {"role": "assistant", "content": reply},
        ])
        chat_history[session_id] = chat_history[session_id][-20:]
    learning_system.learn_async(session_id, str(message)[:MAX_MESSAGE_LENGTH], reply)
    return reply


def process_cloudflare_img2img(prompt, base64_image, width=512, height=512):
    if not CLOUDFLARE_ACCOUNT_ID or not CLOUDFLARE_API_TOKEN:
        return {"success": False, "error": "Cloudflare Workers AI is not configured."}
    encoded = base64_image.split(",", 1)[1] if "," in base64_image else base64_image
    image_bytes = base64.b64decode(encoded, validate=True)
    if len(image_bytes) > MAX_EDIT_IMAGE_BYTES:
        return {"success": False, "error": "Image must be 4 MB or smaller."}
    with Image.open(io.BytesIO(image_bytes)) as original:
        image = original.convert("RGB")
    image.thumbnail((width, height))
    buf = io.BytesIO()
    image.save(buf, format="JPEG", quality=90)
    buf.seek(0)
    url = f"https://api.cloudflare.com/client/v4/accounts/{CLOUDFLARE_ACCOUNT_ID}/ai/run/{CF_I2I_MODEL}"
    files = {
        "prompt": (None, prompt.strip()[:MAX_IMAGE_PROMPT_LENGTH]),
        "width": (None, str(width)),
        "height": (None, str(height)),
        "input_image_0": ("input.jpg", buf, "image/jpeg"),
    }
    response = session.post(url, headers={"Authorization": f"Bearer {CLOUDFLARE_API_TOKEN}"}, files=files, timeout=120)
    if not response.ok:
        return {"success": False, "error": f"Cloudflare image editing failed (HTTP {response.status_code})."}
    payload = response.json()
    b64_out = payload.get("result", {}).get("image") or payload.get("image") or ""
    if not b64_out:
        return {"success": False, "error": "Cloudflare did not return an image."}
    if not b64_out.startswith("data:"):
        b64_out = f"data:image/png;base64,{b64_out}"
    return {"success": True, "image": b64_out}


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/chat", methods=["POST"])
@app.route("/api/chat", methods=["POST"])
def chat_route():
    data = request.get_json(silent=True) or {}
    message = data.get("message", "")
    session_id = str(data.get("session_id") or data.get("conversation_id") or "default")[:100]
    if not isinstance(message, str) or not message.strip():
        return jsonify({"success": False, "reply": "Type something"}), 400
    try:
        reply = ask_ai(message.strip(), session_id)
        return jsonify({"success": True, "reply": reply, "mood": "happy", "timestamp": _utc_now()})
    except Exception:
        logger.exception("Chat route failed.")
        return jsonify({"success": False, "reply": "AI service unavailable."}), 502


@app.route("/api/edit-image", methods=["POST"])
@app.route("/edit-image", methods=["POST"])
def image_editor_route():
    data = request.get_json(silent=True) or {}
    prompt = data.get("prompt", "")
    image_data = data.get("image", "")
    width = max(256, min(int(data.get("width", 512)), 1024))
    height = max(256, min(int(data.get("height", 512)), 1024))
    if not image_data:
        return jsonify({"success": False, "error": "Image is required."}), 400
    result = process_cloudflare_img2img(prompt, image_data, width=width, height=height)
    return jsonify(result), (200 if result.get("success") else 502)


@app.route("/api/status", methods=["GET"])
def status_route():
    return jsonify({
        "status": "online",
        "application": APP_NAME,
        "engine_nodes": {
            "openrouter_chat": bool(CHAT_API_KEY),
            "cloudflare_image_to_image": bool(CLOUDFLARE_ACCOUNT_ID and CLOUDFLARE_API_TOKEN),
            "learning_system": learning_system.learning_enabled,
            "decision_api": bool(LUMINA_DECIDE_API_KEY),
        },
    })


@app.route("/api/decision/run", methods=["POST"])
def lumina_decision_run_route():
    data = request.get_json(silent=True) or {}
    question = str(data.get("question") or "").strip()
    if not question:
        return jsonify({"success": False, "error": "Decision question is required."}), 400
    model_name = str(data.get("decision_model") or DECIDE_MODEL).strip()
    period = str(data.get("period") or "monthly").strip()
    if not LUMINA_DECIDE_API_KEY:
        return jsonify({
            "success": False,
            "api_name": DECIDE_API_NAME,
            "decision_model": model_name,
            "recommendation": f"{DECIDE_API_NAME} is not configured on Render yet. Target model: {model_name}.",
        }), 400
    try:
        resp = session.post(
            LUMINA_DECIDE_ENDPOINT,
            headers={
                "Authorization": f"Bearer {LUMINA_DECIDE_API_KEY}",
                "Content-Type": "application/json",
                "HTTP-Referer": DOMAIN,
                "X-Title": APP_NAME,
            },
            json={
                "model": model_name,
                "messages": [
                    {
                        "role": "system",
                        "content": (
                            "You are the Lumina Decision Model advisor. Give concise, evidence-based "
                            "options, risks, and recommendations requiring human approval for consequential actions."
                        ),
                    },
                    {"role": "user", "content": f"Period: {period}\nQuestion: {question}"},
                ],
                "temperature": 0.4,
            },
            timeout=90,
        )
        resp.raise_for_status()
        payload = resp.json()
        choices = payload.get("choices") or []
        content = ((choices[0].get("message") or {}).get("content")) if choices else "No decision returned."
        return jsonify({
            "success": True,
            "api_name": DECIDE_API_NAME,
            "decision_model": model_name,
            "recommendation": content,
        })
    except Exception as exc:
        logger.exception("Lumina_Decide_API call failed.")
        return jsonify({"success": False, "error": f"{DECIDE_API_NAME} failed: {exc}"}), 502


# ============================================================
# ADMIN MANAGEMENT AUTH (SERVER-SIDE ONLY)
# ============================================================
ADMIN_PANEL_PATH = "/admin/lumina/managements/system"
ADMIN_PANEL_PASSWORD = os.environ.get("ADMIN_PANEL_PASSWORD", "Lumina@ai.velnexdo_vision")


def _is_admin_authenticated():
    return bool(flask_session.get("lumina_admin_ok") is True)


@app.route("/admin/lumina/managements/system", methods=["GET", "POST"])
def admin_system_route():
    error_msg = ""
    if request.method == "POST":
        action = request.form.get("action", "login")
        if action == "logout":
            flask_session.pop("lumina_admin_ok", None)
        else:
            pwd = request.form.get("password", "")
            if hmac.compare_digest(str(pwd), str(ADMIN_PANEL_PASSWORD)):
                flask_session["lumina_admin_ok"] = True
            else:
                error_msg = "Invalid admin password."

    if not _is_admin_authenticated():
        return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1.0">
<title>Admin Access — Lumina AI</title>
<style>
  body{{margin:0;min-height:100vh;display:flex;align-items:center;justify-content:center;background:#05070c;color:#f8fafc;font-family:Inter,system-ui,sans-serif;}}
  .card{{width:min(380px,90vw);background:rgba(19,24,36,0.92);border:1px solid rgba(255,255,255,0.12);border-radius:20px;padding:28px;box-shadow:0 24px 60px rgba(0,0,0,0.6);}}
  h1{{margin:0 0 8px;font-size:20px;}}
  p{{margin:0 0 18px;font-size:13px;color:#94a3b8;}}
  input{{width:100%;box-sizing:border-box;padding:12px 14px;border-radius:12px;border:1px solid rgba(255,255,255,0.18);background:#0b1020;color:#fff;font-size:14px;margin-bottom:14px;outline:none;}}
  input:focus{{border-color:#19c37d;}}
  button{{width:100%;padding:12px;border:none;border-radius:12px;background:#19c37d;color:#fff;font-weight:700;font-size:14px;cursor:pointer;}}
  .err{{color:#f87171;font-size:13px;margin-bottom:12px;}}
</style>
</head>
<body>
  <div class="card">
    <h1>Lumina System Admin</h1>
    <p>Enter the admin password to access the Learning &amp; Management dashboard.</p>
    {f'<div class="err">{error_msg}</div>' if error_msg else ''}
    <form method="POST">
      <input type="password" name="password" placeholder="Admin password" required autofocus>
      <button type="submit">Unlock Dashboard</button>
    </form>
  </div>
</body>
</html>""", 200

    snap = learning_system.dashboard_snapshot()
    m = snap.get("metrics", {})
    enabled = snap.get("learning_enabled", True)
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1.0">
<title>Lumina Management System</title>
<style>
  body{{margin:0;padding:24px;background:#05070c;color:#f8fafc;font-family:Inter,system-ui,sans-serif;}}
  .wrap{{max-width:1040px;margin:0 auto;}}
  .top{{display:flex;justify-content:space-between;align-items:center;gap:12px;flex-wrap:wrap;margin-bottom:20px;}}
  .grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:12px;margin-bottom:20px;}}
  .card{{background:rgba(19,24,36,0.9);border:1px solid rgba(255,255,255,0.1);border-radius:16px;padding:16px;margin-bottom:14px;}}
  .num{{font-size:26px;font-weight:800;color:#19c37d;}}
  .lbl{{font-size:12px;color:#94a3b8;}}
  button{{padding:8px 14px;border:none;border-radius:10px;background:#19c37d;color:#fff;font-weight:600;cursor:pointer;margin-right:6px;margin-bottom:6px;}}
  button.sec{{background:#334155;}}
  button.red{{background:#ef4444;}}
  .row{{padding:8px 0;border-bottom:1px solid rgba(255,255,255,0.08);font-size:13px;display:flex;justify-content:space-between;gap:10px;align-items:center;}}
</style>
</head>
<body>
<div class="wrap">
  <div class="top">
    <div>
      <h1 style="margin:0;font-size:22px;">Lumina AI — System Management</h1>
      <div style="font-size:12px;color:#94a3b8;">Path: /admin/lumina/managements/system &middot; Learning: {"ON" if enabled else "PAUSED"}</div>
    </div>
    <form method="POST" style="margin:0;">
      <input type="hidden" name="action" value="logout">
      <button type="submit" class="red">Lock &amp; Sign Out</button>
    </form>
  </div>

  <div class="card">
    <button onclick="runEval()">Run Regression Eval</button>
    <button onclick="makeBackup()">Create Backup</button>
    <button class="sec" onclick="toggleLearn({str(not enabled).lower()})">{"Pause" if enabled else "Enable"} Learning</button>
    <button class="sec" onclick="location.reload()">Refresh</button>
  </div>

  <div class="grid" id="stats">
    <div class="card"><div class="num">{m.get("total_knowledge_entries",0)}</div><div class="lbl">Knowledge Entries</div></div>
    <div class="card"><div class="num">{m.get("verified_research_entries",0)}</div><div class="lbl">Verified Research</div></div>
    <div class="card"><div class="num">{m.get("feedback_received",0)}</div><div class="lbl">Feedback Received</div></div>
    <div class="card"><div class="num">{m.get("lessons_learned",0)}</div><div class="lbl">Lessons Learned</div></div>
    <div class="card"><div class="num">{m.get("pending_knowledge_validation",0)}</div><div class="lbl">Pending Review</div></div>
    <div class="card"><div class="num">{m.get("rejected_learning_entries",0)}</div><div class="lbl">Rejected</div></div>
  </div>

  <div class="card">
    <h3 style="margin-top:0;">Knowledge Explorer &amp; Versioning</h3>
    <div id="klist">Loading...</div>
  </div>

  <div class="card">
    <h3 style="margin-top:0;">Recent Learning Activity</h3>
    <div id="alist">Loading...</div>
  </div>
</div>
<script>
async function loadData(){{
  const r = await fetch('/api/learning/dashboard');
  const d = await r.json();
  const k = document.getElementById('klist');
  k.innerHTML = (d.knowledge_entries||[]).slice(0,20).map(x=>
    `<div class="row"><div><b>[${{x.category}}]</b> v${{x.version}} (${{x.status}}) — ${{String(x.content||'').slice(0,140)}}</div><div><button onclick="rev('${{x.id}}','approve')">Approve</button><button class="sec" onclick="rb('${{x.id}}')">Rollback</button></div></div>`
  ).join('') || 'No knowledge entries yet.';
  const a = document.getElementById('alist');
  a.innerHTML = (d.activity_log||[]).slice(0,20).map(x=>
    `<div class="row"><div><b>${{x.module}}</b>: ${{x.details}}</div><span style="color:#94a3b8;font-size:11px;">${{String(x.created_at||'').slice(0,19)}}</span></div>`
  ).join('') || 'No activity yet.';
}}
async function rev(id,action){{ await fetch(`/api/learning/knowledge/${{id}}/review`,{{method:'POST',headers:{{'Content-Type':'application/json'}},body:JSON.stringify({{action}})}}); loadData(); }}
async function rb(id){{ await fetch(`/api/learning/knowledge/${{id}}/rollback`,{{method:'POST'}}); loadData(); }}
async function makeBackup(){{ await fetch('/api/learning/backup',{{method:'POST',headers:{{'Content-Type':'application/json'}},body:JSON.stringify({{label:'admin'}})}}); location.reload(); }}
async function runEval(){{ await fetch('/api/learning/evaluate',{{method:'POST'}}); location.reload(); }}
async function toggleLearn(val){{ await fetch('/api/learning/controls',{{method:'POST',headers:{{'Content-Type':'application/json'}},body:JSON.stringify({{learning_enabled:val}})}}); location.reload(); }}
loadData();
</script>
</body>
</html>""", 200


@app.route("/api/learning/dashboard", methods=["GET"])
def learning_dashboard_route():
    if not _is_admin_authenticated():
        return jsonify({"success": False, "error": "Unauthorized"}), 401
    return jsonify({"success": True, **learning_system.dashboard_snapshot()})


@app.route("/api/learning/feedback", methods=["POST"])
def learning_feedback_route():
    d = request.get_json(silent=True) or {}
    rec = learning_system.record_feedback(
        session_id=str(d.get("session_id") or "default")[:100],
        rating=d.get("rating", 1),
        correction=str(d.get("correction") or ""),
        message_ref=str(d.get("message_ref") or ""),
    )
    return jsonify({"success": True, "feedback": rec})


@app.route("/api/learning/research", methods=["POST"])
def learning_research_route():
    d = request.get_json(silent=True) or {}
    res = learning_system.research(str(d.get("query") or ""), d.get("sources") if isinstance(d.get("sources"), list) else None)
    return jsonify(res), (200 if res.get("ok") else 429)


@app.route("/api/learning/knowledge/<entry_id>/review", methods=["POST"])
def learning_review_route(entry_id):
    if not _is_admin_authenticated():
        return jsonify({"success": False, "error": "Unauthorized"}), 401
    d = request.get_json(silent=True) or {}
    res = learning_system.review_knowledge(entry_id, action=str(d.get("action") or "approve"), reason=str(d.get("reason") or "review"))
    return jsonify(res), (200 if res.get("success") else 404)


@app.route("/api/learning/knowledge/<entry_id>/rollback", methods=["POST"])
def learning_rollback_route(entry_id):
    if not _is_admin_authenticated():
        return jsonify({"success": False, "error": "Unauthorized"}), 401
    res = learning_system.rollback_knowledge(entry_id)
    return jsonify(res), (200 if res.get("success") else 400)


@app.route("/api/learning/backup", methods=["POST"])
def learning_backup_route():
    if not _is_admin_authenticated():
        return jsonify({"success": False, "error": "Unauthorized"}), 401
    d = request.get_json(silent=True) or {}
    return jsonify(learning_system.create_backup(str(d.get("label") or "manual")))


@app.route("/api/learning/restore", methods=["POST"])
def learning_restore_route():
    if not _is_admin_authenticated():
        return jsonify({"success": False, "error": "Unauthorized"}), 401
    d = request.get_json(silent=True) or {}
    res = learning_system.restore_backup(str(d.get("file") or ""))
    return jsonify(res), (200 if res.get("success") else 400)


@app.route("/api/learning/evaluate", methods=["POST"])
def learning_evaluate_route():
    if not _is_admin_authenticated():
        return jsonify({"success": False, "error": "Unauthorized"}), 401
    out = learning_system.run_regression_and_eval(
        lambda q: ask_ai(q, session_id="regression") if CHAT_API_KEY else "Lumina AI created by Velnexdo key value encrypt tls."
    )
    return jsonify({"success": True, **out})


@app.route("/api/learning/controls", methods=["POST"])
def learning_controls_route():
    if not _is_admin_authenticated():
        return jsonify({"success": False, "error": "Unauthorized"}), 401
    d = request.get_json(silent=True) or {}
    if "learning_enabled" in d:
        learning_system.learning_enabled = bool(d["learning_enabled"])
        learning_system.log_activity("controls", "toggle", f"enabled={learning_system.learning_enabled}")
    return jsonify({"success": True, "learning_enabled": learning_system.learning_enabled})


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", "5000")), debug=False)
```[cite: 9, 10, 11]
