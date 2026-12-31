"""Agent 6 - AI-evaluated sentiment, for conversations where the user pressed no feedback button.

When it runs: NOT during chat. The admin dashboard asks for it when it loads, once for every
conversation that changed since it was last judged. Why this design:
  * the chat is never slowed down, and a user always has the chance to press a button first
    (the design says the agent "only runs when the user does not press a feedback button");
  * nothing is spent when nobody is looking at the dashboard;
  * one verdict per changed conversation keeps the cost near the design's 300-token estimate.

The verdict is stored on the conversation's latest assistant message (messages.ai_sentiment),
separate from the human feedback column, so the dashboard can always tell them apart.
"""
from __future__ import annotations

import logging
import threading
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Literal

from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.orm import Session

import db
import llm
import prompts

log = logging.getLogger("alumnx.sentiment")

TRANSCRIPT_MESSAGES = 10      # only the latest messages are shown to the judge (keeps the call small)
MESSAGE_CHARS = 280           # each message is cut to this length
BATCH_SIZE = 8                # conversations judged per dashboard request (each takes ~1-2 s)

_lock = threading.Lock()      # two open dashboards must not judge the same conversations twice


class SentimentVerdict(BaseModel):
    sentiment: Literal["happy", "neutral", "not_happy"]
    reason: str = Field(description="At most 20 words")


@dataclass
class EvalReport:
    evaluated: int = 0
    failed: int = 0
    remaining: int = 0
    budget_stopped: bool = False
    busy: bool = False                         # another request is already evaluating
    errors: list[str] = field(default_factory=list)


def _is_declined(m: db.Message) -> bool:
    """Did this assistant reply decline to answer, or fail?"""
    payload = m.payload or {}
    return bool(payload.get("error")) or m.content.startswith("I don't have that information")


def build_transcript(messages: list[db.Message]) -> tuple[str, int, int]:
    """Messages -> ('User: ...' / 'Assistant: ...' text, replies that declined or failed, total replies)."""
    lines = []
    for m in messages[-TRANSCRIPT_MESSAGES:]:
        if m.kind == "file":
            text = "[uploaded a resume]"
        elif m.kind == "jobs":
            n = len((m.payload or {}).get("cards", []))
            text = f"[showed {n} job recommendations]"
        else:
            text = prompts.defang(m.content)[:MESSAGE_CHARS]
        lines.append(f"{'User' if m.role == 'user' else 'Assistant'}: {text}")
    replies = [m for m in messages if m.role == "assistant"]
    return "\n".join(lines), sum(_is_declined(m) for m in replies), len(replies)


def judge(messages: list[db.Message]) -> tuple[SentimentVerdict, llm.CallRecord]:
    """One Gemini call: read the conversation, return Happy / Neutral / Not happy plus a short reason."""
    transcript, declined, replies = build_transcript(messages)
    result = llm.generate(
        "sentiment",
        prompts.SENTIMENT_INPUT.format(conversation=transcript, declined=declined, replies=replies),
        system=prompts.SENTIMENT_SYSTEM, schema=SentimentVerdict, max_output_tokens=120, temperature=0.0,
    )
    verdict = (result.parsed if isinstance(result.parsed, SentimentVerdict)
               else SentimentVerdict.model_validate_json(result.text))
    return verdict, result.record


def pending(s: Session) -> list[tuple]:
    """(conversation_id, last_assistant_message_id) for conversations that still need an AI verdict:
    they have a reply, NO human feedback anywhere, and their latest reply has not been judged yet."""
    last_reply = s.execute(
        select(db.Message.conversation_id, db.Message.id, db.Message.ai_sentiment)
        .where(db.Message.role == "assistant")
        .distinct(db.Message.conversation_id)
        .order_by(db.Message.conversation_id, db.Message.created_at.desc())
    ).all()
    with_feedback = set(s.scalars(select(db.Message.conversation_id).where(db.Message.feedback.is_not(None))).all())
    return [(cid, mid) for cid, mid, ai in last_reply if ai is None and cid not in with_feedback]


def evaluate_pending(limit: int = BATCH_SIZE) -> EvalReport:
    """Judge up to `limit` pending conversations. Never raises: problems are counted in the report."""
    report = EvalReport()
    if not _lock.acquire(blocking=False):
        report.busy = True
        return report
    try:
        with db.session_scope() as s:
            todo = pending(s)
        report.remaining = len(todo)
        for conv_id, last_reply_id in todo[:limit]:
            try:
                with db.session_scope() as s:
                    messages = list(s.scalars(
                        select(db.Message).where(db.Message.conversation_id == conv_id)
                        .order_by(db.Message.created_at)).all())
                    last_user = next((m.id for m in reversed(messages) if m.role == "user"), None)
                    s.expunge_all()                              # keep the objects usable after the session closes
                db.set_call_context(conv_id, last_user)          # the call's cost is logged against this conversation
                verdict, _ = judge(messages)
                with db.session_scope() as s:
                    target = s.get(db.Message, last_reply_id)
                    if target is not None:
                        target.ai_sentiment = verdict.sentiment
                        target.ai_sentiment_reason = verdict.reason.strip()[:200]
                        target.ai_sentiment_at = datetime.now(timezone.utc)
                report.evaluated += 1
                report.remaining -= 1
            except llm.BudgetExceeded:
                report.budget_stopped = True                     # the spend cap is a hard stop
                break
            except Exception as exc:  # noqa: BLE001 - one bad conversation must not block the others
                log.warning("sentiment failed for %s: %s", conv_id, exc)
                report.failed += 1
                report.errors.append(type(exc).__name__)
    finally:
        _lock.release()
    return report
