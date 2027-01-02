"""Admin dashboard API: its own login (separate from the chat login) and the analytics queries.

Admin login design (kept deliberately small):
  * credentials come from the environment (ADMIN_USERNAME / ADMIN_PASSWORD), never from code;
  * a correct login sets a signed cookie (HMAC-SHA256 with SESSION_SECRET) that expires in 4 hours;
  * the cookie has its own name, so a chat session can never open the dashboard, and the reverse;
  * if the three settings are missing the whole dashboard is switched off (404);
  * ADMIN_PUBLIC=1 opens the dashboard to anyone without a login (the hackathon organisers asked for open
    access). Nothing else changes, and ADMIN_PUBLIC=0 brings the login back.
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import logging
import secrets
import time
import uuid
from datetime import date, datetime, timedelta, timezone
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response
from pydantic import BaseModel, Field
from sqlalchemy import func, select

import auth
import db
import prompts
import sentiment
from config import get_settings

log = logging.getLogger("alumnx.admin")
router = APIRouter(prefix="/api/admin")

COOKIE_NAME = "alumnx_admin"
TOKEN_TTL_S = 4 * 3600
IST = timezone(timedelta(hours=5, minutes=30))          # the dashboard shows days in Indian time

# Order in which pipeline steps are listed in token/cost tables (also used by the chat page).
STEP_ORDER = ["router", "embed_query", "answer", "resume_parse", "job_ranker", "followup", "sentiment"]
SENTIMENTS = ("happy", "neutral", "not_happy")

_login_failures = auth.RateLimiter(max_events=5, window_s=300)
# There is only one admin account, so also cap failures in total: a faked client IP cannot get around it.
_total_failures = auth.RateLimiter(max_events=15, window_s=900)
_revoked: set[str] = set()                               # nonces of logged-out tokens (until restart)


# ---------------------------------------------------------------------------------------------
# Signed cookie
# ---------------------------------------------------------------------------------------------
def _sign(body: str) -> str:
    secret = (get_settings().session_secret or "").encode()
    return base64.urlsafe_b64encode(hmac.new(secret, body.encode(), hashlib.sha256).digest()).decode().rstrip("=")


def make_token() -> str:
    body = f"{int(time.time()) + TOKEN_TTL_S}.{secrets.token_hex(8)}"
    return f"{body}.{_sign(body)}"


def verify_token(token: str | None) -> str | None:
    """Return the token's nonce if it is genuine, unexpired and not logged out; otherwise None."""
    try:
        exp, nonce, sig = (token or "").split(".")
        if not hmac.compare_digest(sig, _sign(f"{exp}.{nonce}")):
            return None
        if int(exp) < time.time() or nonce in _revoked:
            return None
        return nonce
    except (ValueError, TypeError):
        return None


def require_admin(request: Request) -> str:
    """Dependency for every admin endpoint."""
    settings = get_settings()
    if not settings.admin_enabled:
        raise HTTPException(404, "Not found.")
    if settings.admin_public:                            # open access: no admin cookie needed
        return "public"
    nonce = verify_token(request.cookies.get(COOKIE_NAME))
    if nonce is None:
        raise HTTPException(401, "Please log in as admin.")
    return nonce


def _same(a: str, b: str) -> bool:
    return hmac.compare_digest(a.encode(), b.encode())   # constant time: timing reveals nothing


class AdminCredentials(BaseModel):
    username: str = Field(min_length=1, max_length=100)
    password: str = Field(min_length=1, max_length=200)


@router.post("/login")
def admin_login(body: AdminCredentials, request: Request, response: Response) -> dict[str, bool]:
    settings = get_settings()
    if not settings.admin_enabled:
        raise HTTPException(404, "Not found.")
    ip = request.client.host if request.client else "unknown"
    if _login_failures.blocked(ip) or _total_failures.blocked("admin"):
        log.warning("admin login locked | ip=%s", ip)
        raise HTTPException(429, "Too many failed attempts. Please wait a few minutes and try again.")
    # Both comparisons always run (& not 'and'), so a wrong username is not faster to reject.
    ok = _same(body.username, settings.admin_username or "") & _same(body.password, settings.admin_password or "")
    if not ok:
        _login_failures.hit(ip)
        _total_failures.hit("admin")
        log.warning("admin login failed | ip=%s", ip)                  # never the password or the username tried
        raise HTTPException(401, "Incorrect admin username or password.")
    log.info("admin login ok | ip=%s", ip)
    response.set_cookie(
        COOKIE_NAME, make_token(), max_age=TOKEN_TTL_S, path="/", httponly=True,
        samesite="strict", secure=settings.cookie_secure,
    )
    return {"ok": True}


@router.post("/logout")
def admin_logout(request: Request, response: Response) -> dict[str, bool]:
    nonce = verify_token(request.cookies.get(COOKIE_NAME))
    if nonce:
        _revoked.add(nonce)
    response.delete_cookie(COOKIE_NAME, path="/")
    return {"ok": True}


@router.get("/me")
def admin_me(_: str = Depends(require_admin)) -> dict[str, bool]:
    # "public" tells the page to skip the login screen and hide the Log out button.
    return {"admin": True, "public": get_settings().admin_public}


# ---------------------------------------------------------------------------------------------
# Analytics
# ---------------------------------------------------------------------------------------------
def _since(period: str) -> datetime | None:
    days = {"7d": 7, "30d": 30}.get(period)
    return datetime.now(timezone.utc) - timedelta(days=days) if days else None


def _r(x: Any, digits: int = 5) -> float:
    return round(float(x or 0), digits)


def _final_sentiment(human: str | None, ai: str | None) -> tuple[str | None, str | None]:
    """Human feedback always wins; the AI verdict is used only when no button was pressed."""
    if human:
        return human, "human"
    if ai:
        return ai, "ai"
    return None, None


@router.get("/summary")
def summary(period: str = Query("7d", pattern="^(7d|30d|all)$"), _: str = Depends(require_admin)) -> dict[str, Any]:
    since = _since(period)
    M, L, C = db.Message, db.LLMCall, db.Conversation
    with db.session_scope() as s:
        # ---- conversations active in the period, with their human / AI sentiment and cost ----
        q = (select(C.id, C.title, C.updated_at, db.User.username)
             .join(db.User, db.User.id == C.user_id).order_by(C.updated_at.desc()))
        if since:
            q = q.where(C.updated_at >= since)
        convs = s.execute(q).all()
        ids = [c.id for c in convs]

        queries = dict(s.execute(select(M.conversation_id, func.count())
                                 .where(M.conversation_id.in_(ids), M.role == "user")
                                 .group_by(M.conversation_id)).all())
        human: dict[uuid.UUID, str] = {}                 # latest button press per conversation
        for cid, value in s.execute(select(M.conversation_id, M.feedback).where(
                M.conversation_id.in_(ids), M.feedback.is_not(None)).order_by(M.feedback_at)).all():
            human[cid] = value
        ai: dict[uuid.UUID, str] = {}                    # latest AI verdict per conversation
        for cid, value in s.execute(select(M.conversation_id, M.ai_sentiment).where(
                M.conversation_id.in_(ids), M.ai_sentiment.is_not(None)).order_by(M.ai_sentiment_at)).all():
            ai[cid] = value
        spend = {cid: (int(tin or 0), int(tout or 0), float(cost or 0)) for cid, tin, tout, cost in s.execute(
            select(L.conversation_id, func.sum(L.input_tokens), func.sum(L.output_tokens + L.thinking_tokens),
                   func.sum(L.cost_inr)).where(L.conversation_id.in_(ids)).group_by(L.conversation_id)).all()}
        pending_ids = {cid for cid, _ in sentiment.pending(s)}

        rows, overall, by_source = [], dict.fromkeys(SENTIMENTS, 0), {
            "human": dict.fromkeys(SENTIMENTS, 0), "ai": dict.fromkeys(SENTIMENTS, 0)}
        unrated = 0
        for c in convs:
            final, source = _final_sentiment(human.get(c.id), ai.get(c.id))
            if final:
                overall[final] += 1
                by_source[source][final] += 1
            else:
                unrated += 1
            tin, tout, cost = spend.get(c.id, (0, 0, 0.0))
            rows.append({
                "id": str(c.id), "user": c.username, "title": c.title, "updated_at": c.updated_at.isoformat(),
                "queries": int(queries.get(c.id, 0)), "sentiment": final, "source": source,
                "pending": c.id in pending_ids, "input_tokens": tin, "output_tokens": tout, "cost_inr": _r(cost),
            })
        conv_cost = sum(v[2] for v in spend.values())

        # ---- question types (what users asked about) ----
        cat_q = select(M.category, func.count()).where(M.role == "user", M.category.is_not(None)).group_by(M.category)
        if since:
            cat_q = cat_q.where(M.created_at >= since)
        counts = dict(s.execute(cat_q).all())
        categories = [{"key": k, "label": v, "count": int(counts.get(k, 0))} for k, v in prompts.CATEGORY_LABELS.items()]
        q_all = select(func.count()).select_from(M).where(M.role == "user")      # every user message = one query
        feedback_q = select(func.count()).select_from(M).where(M.feedback.is_not(None))
        if since:
            q_all, feedback_q = q_all.where(M.created_at >= since), feedback_q.where(M.feedback_at >= since)
        q_total = int(s.scalar(q_all) or 0)
        feedback_presses = int(s.scalar(feedback_q) or 0)

        # ---- tokens and cost, per step and per day (every logged Gemini call, incl. one-off KB embedding) ----
        step_q = select(L.step, func.count(), func.sum(L.input_tokens), func.sum(L.output_tokens + L.thinking_tokens),
                        func.sum(L.cost_inr), func.sum(L.cost_usd)).group_by(L.step)
        day = func.date(func.timezone("Asia/Kolkata", L.created_at))
        day_q = select(day, func.sum(L.input_tokens + L.output_tokens + L.thinking_tokens), func.sum(L.cost_inr)).group_by(day)
        if since:
            step_q, day_q = step_q.where(L.created_at >= since), day_q.where(L.created_at >= since)
        steps = sorted(
            [{"step": st, "calls": int(n), "input_tokens": int(a or 0), "output_tokens": int(b or 0),
              "cost_inr": _r(c_inr), "cost_usd": _r(c_usd, 6)} for st, n, a, b, c_inr, c_usd in s.execute(step_q).all()],
            key=lambda x: (STEP_ORDER.index(x["step"]) if x["step"] in STEP_ORDER else len(STEP_ORDER), x["step"]))
        by_day = {d: (int(t or 0), float(c_inr or 0)) for d, t, c_inr in s.execute(day_q).all()}

        pending_total = len(pending_ids)

    # ---- the day axis: every day in the period, so quiet days show as zero ----
    today = datetime.now(IST).date()
    if period == "all":
        first = min(by_day) if by_day else today
        start = max(first, today - timedelta(days=89))
    else:
        start = today - timedelta(days={"7d": 6, "30d": 29}[period])
    trend, d = [], start
    while d <= today:
        tokens, cost = by_day.get(d, (0, 0.0))
        trend.append({"date": d.isoformat(), "tokens": tokens, "cost_inr": _r(cost)})
        d += timedelta(days=1)

    total_in = sum(x["input_tokens"] for x in steps)
    total_out = sum(x["output_tokens"] for x in steps)
    total_cost = sum(x["cost_inr"] for x in steps)
    rated = sum(overall.values())
    return {
        "period": period,
        "kpis": {
            "conversations": len(convs), "queries": q_total,
            "tokens": total_in + total_out, "input_tokens": total_in, "output_tokens": total_out,
            "cost_inr": _r(total_cost), "cost_usd": _r(sum(x["cost_usd"] for x in steps), 6),
            "avg_cost_per_conversation": _r(conv_cost / len(convs)) if convs else 0.0,
            "avg_tokens_per_query": round((total_in + total_out) / max(1, q_total)),
            "feedback_presses": feedback_presses, "rated": rated,
        },
        "categories": categories,
        "sentiment": {"overall": overall, "human": by_source["human"], "ai": by_source["ai"],
                      "unrated": unrated, "pending": pending_total,
                      "source_counts": {"human": sum(by_source["human"].values()), "ai": sum(by_source["ai"].values()),
                                        "none": unrated}},
        "steps": steps, "trend": trend,
        "conversations": rows[:50], "conversations_total": len(rows),
    }


_DEBUG_KEYS = ("intent", "standalone_query", "search_query", "top_similarity", "used_fallback",
               "notes", "error", "stats", "trace")


def _debug(m: db.Message) -> dict[str, Any] | None:
    """How a reply was produced: router decision, what was searched, which sections were used, and what
    the code corrected. Lets the admin see at a glance which step caused a wrong answer."""
    if m.role != "assistant" or not m.payload:
        return None
    out = {k: m.payload[k] for k in _DEBUG_KEYS if m.payload.get(k) not in (None, "", [], {})}
    if m.payload.get("sources"):
        out["sources"] = [{"section": s.get("section", ""), "similarity": s.get("similarity"), "kind": s.get("kind")}
                          for s in m.payload["sources"]]
    return out or None


@router.get("/conversations/{conversation_id}")
def conversation_detail(conversation_id: uuid.UUID, _: str = Depends(require_admin)) -> dict[str, Any]:
    M, L = db.Message, db.LLMCall
    with db.session_scope() as s:
        conv = s.get(db.Conversation, conversation_id)
        if conv is None:
            raise HTTPException(404, "Conversation not found.")
        user = s.get(db.User, conv.user_id)
        msgs = s.scalars(select(M).where(M.conversation_id == conv.id).order_by(M.created_at)).all()
        steps = sorted(
            [{"step": st, "calls": int(n), "input_tokens": int(a or 0), "output_tokens": int(b or 0), "cost_inr": _r(c)}
             for st, n, a, b, c in s.execute(
                 select(L.step, func.count(), func.sum(L.input_tokens), func.sum(L.output_tokens + L.thinking_tokens),
                        func.sum(L.cost_inr)).where(L.conversation_id == conv.id).group_by(L.step)).all()],
            key=lambda x: (STEP_ORDER.index(x["step"]) if x["step"] in STEP_ORDER else len(STEP_ORDER), x["step"]))
        return {
            "id": str(conv.id), "title": conv.title, "user": user.username if user else "?",
            "created_at": conv.created_at.isoformat(),
            "messages": [{
                "role": m.role, "kind": m.kind, "text": m.content[:300], "category": m.category,
                "feedback": m.feedback, "ai_sentiment": m.ai_sentiment, "ai_reason": m.ai_sentiment_reason,
                "created_at": m.created_at.isoformat(), "debug": _debug(m),
            } for m in msgs],
            "steps": steps,
            "totals": {"input_tokens": sum(x["input_tokens"] for x in steps),
                       "output_tokens": sum(x["output_tokens"] for x in steps),
                       "cost_inr": _r(sum(x["cost_inr"] for x in steps))},
        }


@router.post("/evaluate")
def evaluate(_: str = Depends(require_admin)) -> dict[str, Any]:
    """Run agent 6 on conversations that still lack a verdict (the dashboard calls this when it loads)."""
    report = sentiment.evaluate_pending()
    return {"evaluated": report.evaluated, "failed": report.failed, "remaining": report.remaining,
            "budget_stopped": report.budget_stopped, "busy": report.busy}
