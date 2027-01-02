"""FastAPI app: login, conversations and chat, plus the static WhatsApp-style web page.

Run locally:   uvicorn main:app --reload --port 8000     then open http://localhost:8000
"""
from __future__ import annotations

import logging
import time
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Literal

from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, Response, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from sqlalchemy import func, select
from sqlalchemy.orm import Session

import admin
import agent
import auth
import db
import jobs
import resume
import resume_flow
from config import get_settings

log = logging.getLogger("alumnx.api")
STATIC_DIR = Path(__file__).resolve().parent / "static"

# Largest request body per endpoint, checked from the Content-Length header BEFORE the body is read.
MAX_BODY_DEFAULT = 64 * 1024                        # JSON requests (chat text is capped at 5,000 characters)
MAX_BODY_RESUME = resume.MAX_BYTES + 100 * 1024     # resume file plus multipart overhead

# Slow down password guessing (per IP + username) and mass account creation (per IP).
_login_failures = auth.RateLimiter(max_events=5, window_s=300)
# Behind Render's proxy the client IP comes from a header a client can fake, so an IP-based limit alone
# could be dodged. This second limit counts failures per ACCOUNT only, which cannot be faked.
_account_failures = auth.RateLimiter(max_events=10, window_s=900)
_signups = auth.RateLimiter(max_events=5, window_s=3600)
# All networks together: faked IPs cannot mass-create accounts to drain the shared Gemini credit.
_signups_total = auth.RateLimiter(max_events=30, window_s=3600)

STEP_ORDER = admin.STEP_ORDER      # order in which pipeline steps are listed in the token/cost breakdown


@asynccontextmanager
async def lifespan(app: FastAPI):
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    settings = get_settings()                    # fail fast if a required setting is missing
    db.init_db()                                 # enable pgvector + create tables (safe to repeat)
    spent = db.connect_llm_logging()             # log every Gemini call to the DB; load spend so far
    log.info("started | logged spend Rs %.4f of cap Rs %.2f | daily limit %d msgs/user",
             spent, settings.budget_cap_inr, settings.daily_message_limit)
    if settings.admin_public:
        log.warning("ADMIN_PUBLIC=1: the admin dashboard is open to anyone, without a login")
    yield


app = FastAPI(title="Alumnx AI Labs Assistant", lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
app.include_router(admin.router)         # /api/admin/*: separate admin login + analytics


# ---------------------------------------------------------------------------------------------
# Cross-cutting: security headers and friendly errors
# ---------------------------------------------------------------------------------------------
def _harden(response: Response, path: str) -> Response:
    """Security headers on EVERY response (also the early 411/413 replies)."""
    h = response.headers
    h["X-Content-Type-Options"] = "nosniff"                 # the browser may not guess a different file type
    h["X-Frame-Options"] = "DENY"                           # the app cannot be framed (click-jacking)
    h["Referrer-Policy"] = "same-origin"
    h["Permissions-Policy"] = "camera=(), microphone=(), geolocation=(), payment=()"
    h["Cross-Origin-Opener-Policy"] = "same-origin"
    # Only our own scripts, styles and images may load (Chart.js is self-hosted); no plugins, no foreign forms.
    h["Content-Security-Policy"] = (
        "default-src 'self'; img-src 'self' data:; style-src 'self' 'unsafe-inline'; script-src 'self'; "
        "connect-src 'self'; object-src 'none'; base-uri 'self'; form-action 'self'; frame-ancestors 'none'"
    )
    if path.startswith("/api/"):
        h["Cache-Control"] = "no-store"                      # chats and session state are never cached
    if get_settings().cookie_secure:                        # deployed over https: browsers must stay on https
        h["Strict-Transport-Security"] = "max-age=31536000"
    return response


@app.middleware("http")
async def security_headers(request: Request, call_next):
    path = request.url.path
    # Refuse oversized uploads up front, so a huge body is never read into memory or spooled to disk.
    if request.method in ("POST", "PUT", "PATCH"):
        limit = MAX_BODY_RESUME if path == "/api/resume" else MAX_BODY_DEFAULT
        declared = request.headers.get("content-length", "")
        if request.headers.get("transfer-encoding") or (declared and not declared.isdigit()):
            return _harden(JSONResponse({"detail": "Please send a valid request."}, status_code=411), path)
        if declared and int(declared) > limit:
            msg = ("That file is too large. Please upload a resume under 5 MB."
                   if path == "/api/resume" else "That request is too large.")
            return _harden(JSONResponse({"detail": msg}, status_code=413), path)
    return _harden(await call_next(request), path)


@app.exception_handler(RequestValidationError)
async def validation_error(request: Request, exc: RequestValidationError) -> JSONResponse:
    return JSONResponse({"detail": "That request wasn't valid. Please check your input."}, status_code=422)


@app.exception_handler(Exception)
async def unexpected_error(request: Request, exc: Exception) -> JSONResponse:
    log.exception("unhandled error on %s %s", request.method, request.url.path)   # details stay in the server log
    return JSONResponse({"detail": "Something went wrong on our side. Please try again."}, status_code=500)


# ---------------------------------------------------------------------------------------------
# Auth helpers
# ---------------------------------------------------------------------------------------------
class Credentials(BaseModel):
    username: str = Field(min_length=1, max_length=60)
    password: str = Field(min_length=1, max_length=200)


def current_user(request: Request) -> db.User:
    """Dependency: the logged-in user, or a 401."""
    user = auth.user_for_token(request.cookies.get(auth.COOKIE_NAME))
    if user is None:
        raise HTTPException(status_code=401, detail="Please log in.")
    return user


def _client_ip(request: Request) -> str:
    return request.client.host if request.client else "unknown"


def _start_login(response: Response, user: db.User) -> None:
    token = auth.create_session(user.id)
    response.set_cookie(
        auth.COOKIE_NAME, token, max_age=auth.SESSION_DAYS * 86400, path="/",
        httponly=True,                      # JavaScript cannot read the cookie
        samesite="lax",                     # not sent on cross-site POSTs (CSRF protection)
        secure=get_settings().cookie_secure,
    )


@app.post("/api/auth/register")
def register(body: Credentials, request: Request, response: Response) -> dict[str, Any]:
    ip = _client_ip(request)
    if _signups.blocked(ip) or _signups_total.blocked("all"):
        log.warning("signup blocked (rate limit) | ip=%s", ip)
        raise HTTPException(429, "Too many accounts created recently. Please try again later.")
    username = auth.normalize_username(body.username)
    if username is None:
        raise HTTPException(422, "Username must be 3-30 characters: letters, numbers, dot, dash or underscore.")
    problem = auth.validate_password(body.password, username)
    if problem:
        raise HTTPException(422, problem)
    with db.session_scope() as s:
        if s.scalar(select(db.User.id).where(db.User.username == username)):
            raise HTTPException(409, "That username is taken. Please choose another.")
        user = db.User(username=username, password_hash=auth.hash_password(body.password))
        s.add(user)
    _signups.hit(ip)
    _signups_total.hit("all")
    log.info("account created | user=%s ip=%s", username, ip)
    _start_login(response, user)
    return {"username": user.username}


@app.post("/api/auth/login")
def login(body: Credentials, request: Request, response: Response) -> dict[str, Any]:
    username = auth.normalize_username(body.username) or ""
    key = f"{_client_ip(request)}|{username}"
    if _login_failures.blocked(key) or (username and _account_failures.blocked(username)):
        log.warning("login locked | user=%s ip=%s", username or "-", _client_ip(request))
        raise HTTPException(429, "Too many failed attempts. Please wait a few minutes and try again.")
    with db.session_scope() as s:
        user = s.scalar(select(db.User).where(db.User.username == username)) if username else None
    ok = auth.verify_password(body.password, user.password_hash) if user else (auth.burn_dummy_check(body.password) or False)
    if not ok or user is None:
        _login_failures.hit(key)
        if username:
            _account_failures.hit(username)
        log.warning("login failed | user=%s ip=%s", username or "-", _client_ip(request))   # never the password
        raise HTTPException(401, "Incorrect username or password.")   # same message for both cases
    _start_login(response, user)
    return {"username": user.username}


@app.post("/api/auth/logout")
def logout(request: Request, response: Response) -> dict[str, bool]:
    auth.end_session(request.cookies.get(auth.COOKIE_NAME))
    response.delete_cookie(auth.COOKIE_NAME, path="/")
    return {"ok": True}


@app.get("/api/auth/me")
def me(user: db.User = Depends(current_user)) -> dict[str, str]:
    return {"username": user.username}


# ---------------------------------------------------------------------------------------------
# Usage (tokens + cost) helpers
# ---------------------------------------------------------------------------------------------
def _step_sort(step: str) -> tuple[int, str]:
    return (STEP_ORDER.index(step) if step in STEP_ORDER else len(STEP_ORDER), step)


def _usage_dict(steps: list[dict[str, Any]]) -> dict[str, Any]:
    steps = sorted(steps, key=lambda x: _step_sort(x["step"]))
    return {
        "steps": steps,
        "input_tokens": sum(x["input_tokens"] for x in steps),
        "output_tokens": sum(x["output_tokens"] for x in steps),
        "cost_usd": sum(x["cost_usd"] for x in steps),
        "cost_inr": sum(x["cost_inr"] for x in steps),
    }


def _usage_maps(s: Session, conversation_id: uuid.UUID) -> tuple[dict[uuid.UUID, dict[str, Any]], dict[str, Any]]:
    """Token/cost per query (keyed by the user message) and for the whole conversation, from llm_calls."""
    L = db.LLMCall
    rows = s.execute(
        select(
            L.message_id, L.step,
            func.sum(L.input_tokens), func.sum(L.output_tokens + L.thinking_tokens),
            func.sum(L.cost_usd), func.sum(L.cost_inr), func.bool_or(L.tokens_estimated),
        ).where(L.conversation_id == conversation_id).group_by(L.message_id, L.step)
    ).all()
    per_message: dict[uuid.UUID, list[dict[str, Any]]] = {}
    per_step: dict[str, dict[str, Any]] = {}
    for message_id, step, tin, tout, usd, inr, est in rows:
        entry = {"step": step, "input_tokens": int(tin or 0), "output_tokens": int(tout or 0),
                 "cost_usd": float(usd or 0), "cost_inr": float(inr or 0), "estimated": bool(est)}
        per_message.setdefault(message_id, []).append(entry)
        agg = per_step.setdefault(step, {"step": step, "input_tokens": 0, "output_tokens": 0,
                                         "cost_usd": 0.0, "cost_inr": 0.0, "estimated": False})
        for k in ("input_tokens", "output_tokens", "cost_usd", "cost_inr"):
            agg[k] += entry[k]
        agg["estimated"] = agg["estimated"] or entry["estimated"]
    queries = s.scalar(
        select(func.count()).select_from(db.Message)
        .where(db.Message.conversation_id == conversation_id, db.Message.role == "user")
    ) or 0
    totals = _usage_dict(list(per_step.values()))
    totals["queries"] = int(queries)
    return {mid: _usage_dict(steps) for mid, steps in per_message.items()}, totals


def _message_json(m: db.Message, usage: dict[str, Any] | None = None) -> dict[str, Any]:
    return {
        "id": str(m.id), "role": m.role, "kind": m.kind, "content": m.content, "payload": m.payload,
        "category": m.category, "feedback": m.feedback, "created_at": m.created_at.isoformat(), "usage": usage,
    }


def _conversation_json(c: db.Conversation, preview: str | None = None) -> dict[str, Any]:
    return {"id": str(c.id), "title": c.title, "updated_at": c.updated_at.isoformat(), "preview": preview}


def _owned_conversation(s: Session, conversation_id: uuid.UUID, user: db.User) -> db.Conversation:
    """Load a conversation only if it belongs to this user (404 either way, so ids cannot be probed)."""
    conv = s.get(db.Conversation, conversation_id)
    if conv is None or conv.user_id != user.id:
        raise HTTPException(404, "Conversation not found.")
    return conv


def _history(s: Session, conversation_id: uuid.UUID) -> list[dict[str, str]]:
    """The last few text messages (typed messages and job-recommendation intros), oldest first.
    Resume upload messages are left out: only the derived profile is kept, never the file."""
    recent = s.scalars(
        select(db.Message).where(db.Message.conversation_id == conversation_id, db.Message.kind.in_(["text", "jobs"]))
        .order_by(db.Message.created_at.desc()).limit(agent.HISTORY_MESSAGES)
    ).all()
    return [{"role": m.role, "content": m.content} for m in reversed(recent)]


def _jobs_context(conv: db.Conversation) -> dict[str, Any] | None:
    """The saved resume profile + jobs already shown (used for follow-ups), or None."""
    saved = conv.profile
    if isinstance(saved, dict) and isinstance(saved.get("profile"), dict) and saved.get("jobs"):
        return {"profile": saved["profile"], "jobs": saved["jobs"]}
    return None


# ---------------------------------------------------------------------------------------------
# Conversations
# ---------------------------------------------------------------------------------------------
@app.get("/api/conversations")
def list_conversations(user: db.User = Depends(current_user)) -> dict[str, Any]:
    with db.session_scope() as s:
        convs = s.scalars(
            select(db.Conversation).where(db.Conversation.user_id == user.id)
            .order_by(db.Conversation.updated_at.desc()).limit(100)
        ).all()
        previews: dict[uuid.UUID, str] = {}
        if convs:
            last = s.execute(
                select(db.Message.conversation_id, db.Message.content)
                .where(db.Message.conversation_id.in_([c.id for c in convs]))
                .distinct(db.Message.conversation_id)
                .order_by(db.Message.conversation_id, db.Message.created_at.desc())
            ).all()
            previews = {cid: content for cid, content in last}
        return {"conversations": [_conversation_json(c, (previews.get(c.id) or "")[:80]) for c in convs]}


@app.get("/api/conversations/{conversation_id}")
def get_conversation(conversation_id: uuid.UUID, user: db.User = Depends(current_user)) -> dict[str, Any]:
    with db.session_scope() as s:
        conv = _owned_conversation(s, conversation_id, user)
        messages = s.scalars(
            select(db.Message).where(db.Message.conversation_id == conv.id).order_by(db.Message.created_at)
        ).all()
        per_query, totals = _usage_maps(s, conv.id)
        out, last_user_id = [], None
        for m in messages:
            if m.role == "user":
                last_user_id = m.id
                out.append(_message_json(m))
            else:   # an assistant reply shows the cost of the question it answered
                out.append(_message_json(m, per_query.get(last_user_id)))
        return {"conversation": _conversation_json(conv), "messages": out, "totals": totals}


# ---------------------------------------------------------------------------------------------
# Trace logging: one readable line per chat message / resume upload, so a wrong answer can be traced
# to the step that caused it. Tagged with the user message id (first 8 chars), which also links the
# line to its llm_calls rows and to the conversation on the admin dashboard. No resume text, no file
# names and no secrets are logged.
# ---------------------------------------------------------------------------------------------
def _calls_summary(calls: list[Any]) -> str:
    return " ".join(f"{c.step}={c.latency_ms}ms" for c in calls) + f" | Rs {sum(c.cost_inr for c in calls):.4f}"


def _log_turn(message_id: uuid.UUID, turn: agent.TurnResult, started: float) -> None:
    best = f"{turn.top_similarity:.3f}" if turn.top_similarity is not None else "-"
    outcome = "REFUSAL" if turn.reply.startswith("I don't have that information") else f"{len(turn.reply)} chars"
    log.info(
        "chat %s | intent=%s category=%s | router query=%r | searched=%r | best=%s fallback=%s sections=%s | %s%s"
        " | %s | total %dms%s",
        str(message_id)[:8], turn.intent, turn.category, turn.standalone_query, turn.search_query or "-", best,
        turn.used_fallback, [s["position"] for s in turn.sources], outcome,
        f" | notes={turn.notes}" if turn.notes else "", _calls_summary(turn.calls),
        (time.perf_counter() - started) * 1000, f" | ERROR={turn.error}" if turn.error else "",
    )


def _log_resume(message_id: uuid.UUID, result: Any, cards: list[dict[str, Any]], size: int, started: float) -> None:
    p = result.profile or {}
    # Only the corrections that actually happened (the ranker's own picks are not a correction).
    t = {k: v for k, v in (result.trace or {}).items() if v and k != "ranker_picks"}
    log.info(
        "resume %s | file %d KB | parsed: %s yrs, %s, %d skills | portal: %s | cards: %s%s | %s | total %dms%s",
        str(message_id)[:8], size // 1024, p.get("years_experience", "-"), p.get("experience_level", "-"),
        len(p.get("skills", [])), result.stats, [f"{c['fit']}:{(c.get('company') or '-')[:15]}" for c in cards],
        f" | corrections={t}" if t else " | corrections=none", _calls_summary(result.calls),
        (time.perf_counter() - started) * 1000, f" | ERROR={result.error}" if result.error else "",
    )


# ---------------------------------------------------------------------------------------------
# Chat
# ---------------------------------------------------------------------------------------------
class ChatRequest(BaseModel):
    conversation_id: uuid.UUID | None = None
    text: str = Field(min_length=1, max_length=5000)   # hard bound on payload; the real limit is checked below


@app.post("/api/chat")
def chat(body: ChatRequest, user: db.User = Depends(current_user)) -> dict[str, Any]:
    settings = get_settings()
    text = body.text.strip()
    if not text:
        raise HTTPException(422, "Please type a message.")
    if len(text) > agent.MAX_MESSAGE_CHARS:
        raise HTTPException(422, f"Messages can be up to {agent.MAX_MESSAGE_CHARS} characters.")

    # --- 1) save the user's message (short transaction; nothing stays open during the AI call) ---
    with db.session_scope() as s:
        since = datetime.now(timezone.utc) - timedelta(hours=24)
        used = s.scalar(
            select(func.count()).select_from(db.Message).join(db.Conversation)
            .where(db.Conversation.user_id == user.id, db.Message.role == "user",
                   db.Message.kind == "text", db.Message.created_at >= since)       # typed messages only
        ) or 0
        if used >= settings.daily_message_limit:
            raise HTTPException(429, f"Daily limit of {settings.daily_message_limit} messages reached. "
                                     "Please come back tomorrow.")
        if body.conversation_id:
            conv = _owned_conversation(s, body.conversation_id, user)
        else:
            conv = db.Conversation(user_id=user.id, title="New chat")
            s.add(conv)
            s.flush()
        history = _history(s, conv.id)
        jobs_context = _jobs_context(conv)
        user_msg = db.Message(conversation_id=conv.id, role="user", kind="text", content=text)
        s.add(user_msg)
        s.flush()
        conv_id, user_msg_id = conv.id, user_msg.id

    # --- 2) run the AI pipeline; every Gemini call is logged against this conversation + message ---
    db.set_call_context(conv_id, user_msg_id)
    started = time.perf_counter()
    turn = agent.run_turn(text, history, jobs_context=jobs_context)
    _log_turn(user_msg_id, turn, started)

    # --- 3) save the reply and return everything the page needs ---
    with db.session_scope() as s:
        conv = s.get(db.Conversation, conv_id)
        user_msg = s.get(db.Message, user_msg_id)
        user_msg.category = turn.category
        assistant = db.Message(
            conversation_id=conv_id, role="assistant", kind="text", content=turn.reply,
            payload={
                "intent": turn.intent, "standalone_query": turn.standalone_query, "search_query": turn.search_query,
                "sources": turn.sources, "top_similarity": turn.top_similarity, "used_fallback": turn.used_fallback,
                "notes": turn.notes, "error": turn.error,
            },
        )
        s.add(assistant)
        if conv.title == "New chat":
            conv.title = text[:40] + ("…" if len(text) > 40 else "")
        conv.updated_at = datetime.now(timezone.utc)
        s.flush()
        per_query, totals = _usage_maps(s, conv_id)
        return {
            "conversation": _conversation_json(conv),
            "user_message": _message_json(user_msg),
            "assistant_message": _message_json(assistant, per_query.get(user_msg_id)),
            "totals": totals,
        }


# ---------------------------------------------------------------------------------------------
# Feedback buttons (Happy / Neutral / Not happy)
# ---------------------------------------------------------------------------------------------
class FeedbackRequest(BaseModel):
    value: Literal["happy", "neutral", "not_happy"] | None     # null removes the user's earlier choice


@app.put("/api/messages/{message_id}/feedback")
def set_feedback(message_id: uuid.UUID, body: FeedbackRequest, user: db.User = Depends(current_user)) -> dict[str, Any]:
    """Save the user's own rating of an assistant reply. Human feedback is stored apart from AI sentiment."""
    with db.session_scope() as s:
        msg = s.get(db.Message, message_id)
        conv = s.get(db.Conversation, msg.conversation_id) if msg else None
        # 404 for "not yours" as well as "not found", so ids cannot be probed.
        if msg is None or conv is None or conv.user_id != user.id or msg.role != "assistant":
            raise HTTPException(404, "Message not found.")
        msg.feedback = body.value
        msg.feedback_at = datetime.now(timezone.utc) if body.value else None
        return {"id": str(msg.id), "feedback": msg.feedback}


# ---------------------------------------------------------------------------------------------
# Resume upload -> job recommendations
# ---------------------------------------------------------------------------------------------
def _display_filename(name: str | None) -> str:
    """A safe, short name to show in the chat (no folders, no control characters)."""
    base = Path((name or "resume").replace("\\", "/")).name
    base = "".join(ch for ch in base if ch.isprintable()).strip()
    return base[:80] or "resume"


@app.post("/api/resume")
def upload_resume(
    file: UploadFile = File(...),
    conversation_id: str | None = Form(default=None),
    user: db.User = Depends(current_user),
) -> dict[str, Any]:
    settings = get_settings()

    conv_uuid: uuid.UUID | None = None
    if conversation_id:
        try:
            conv_uuid = uuid.UUID(conversation_id)
        except ValueError:
            raise HTTPException(422, "That conversation could not be found.")

    # --- 1) read + validate the file (in memory only; the bytes are dropped right after text extraction) ---
    filename = _display_filename(file.filename)
    try:
        data = file.file.read(resume.MAX_BYTES + 1)      # +1 so a too-large file is detected, not silently cut
    finally:
        file.file.close()                                # also deletes Starlette's temporary buffer, if any
    try:
        text = resume.extract_text(filename, data)
    except resume.ResumeError as exc:
        raise HTTPException(422, str(exc))
    size = len(data)
    del data                                             # the file itself is never kept: only the derived profile is

    # --- 2) daily limit, conversation, and the user's "file" message ---
    with db.session_scope() as s:
        since = datetime.now(timezone.utc) - timedelta(hours=24)
        used = s.scalar(
            select(func.count()).select_from(db.Message).join(db.Conversation)
            .where(db.Conversation.user_id == user.id, db.Message.role == "user",
                   db.Message.kind == "file", db.Message.created_at >= since)
        ) or 0
        if used >= settings.resume_daily_limit:
            raise HTTPException(429, f"Daily limit of {settings.resume_daily_limit} resume uploads reached. "
                                     "Please come back tomorrow.")
        if conv_uuid:
            conv = _owned_conversation(s, conv_uuid, user)
        else:
            conv = db.Conversation(user_id=user.id, title="New chat")
            s.add(conv)
            s.flush()
        user_msg = db.Message(
            conversation_id=conv.id, role="user", kind="file", content=filename, category="job_opportunities",
            payload={"filename": filename, "size": size, "type": filename.rsplit(".", 1)[-1].lower()},
        )
        s.add(user_msg)
        s.flush()
        conv_id, user_msg_id = conv.id, user_msg.id

    # --- 3) analyse the resume and search jobs; every Gemini call is logged against this message ---
    db.set_call_context(conv_id, user_msg_id)
    started = time.perf_counter()
    result = resume_flow.run_resume(text)
    del text
    # Defence in depth: only real alumnx.com links ever reach the page.
    cards = [c for c in result.cards if jobs.safe_link(c.get("link", ""))]
    _log_resume(user_msg_id, result, cards, size, started)

    # --- 4) save the reply (and the profile + shown jobs, so follow-up questions need no new search) ---
    with db.session_scope() as s:
        conv = s.get(db.Conversation, conv_id)
        user_msg = s.get(db.Message, user_msg_id)
        p = result.profile or {}
        assistant = db.Message(
            conversation_id=conv_id, role="assistant", kind="jobs" if cards else "text", content=result.reply,
            payload={
                "intent": "resume", "error": result.error, "cards": cards, "stats": result.stats,
                "trace": result.trace,
                "profile": {k: p.get(k) for k in ("headline", "years_experience", "experience_level", "skills")}
                if p else None,
            },
        )
        s.add(assistant)
        if cards and result.profile:
            conv.profile = {"profile": result.profile, "jobs": cards}
        if conv.title == "New chat":
            conv.title = "Resume job search"
        conv.updated_at = datetime.now(timezone.utc)
        s.flush()
        per_query, totals = _usage_maps(s, conv_id)
        return {
            "conversation": _conversation_json(conv),
            "user_message": _message_json(user_msg),
            "assistant_message": _message_json(assistant, per_query.get(user_msg_id)),
            "totals": totals,
        }


# ---------------------------------------------------------------------------------------------
# Health + web page
# ---------------------------------------------------------------------------------------------
@app.get("/health")
def health() -> dict[str, str]:
    """Used by the host and by a keep-alive pinger. Touches the DB so the free database stays awake."""
    try:
        db.ping()
    except Exception:  # noqa: BLE001
        log.exception("health check failed")
        raise HTTPException(503, "database unavailable")
    return {"status": "ok"}


@app.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html", headers={"Cache-Control": "no-cache"})


@app.get("/admin")
def admin_page() -> FileResponse:
    """The dashboard page itself is just a login form + empty shell; all data comes from /api/admin (login needed)."""
    if not get_settings().admin_enabled:
        raise HTTPException(404, "Not found.")
    return FileResponse(STATIC_DIR / "admin.html", headers={"Cache-Control": "no-cache", "X-Robots-Tag": "noindex"})


app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
