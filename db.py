"""Database layer: SQLAlchemy models, engine, and the hooks that log every Gemini call.

One Postgres (Supabase) holds EVERYTHING: users, chats, feedback, token/cost logs AND the
Knowledge Base vectors (pgvector). One service to run, one backup, one place to audit.

No Alembic migrations: the schema is small and created by init_db(). Columns we know we will
need later (feedback, AI sentiment, resume profile, job-card payload) already exist, so
later milestones need no schema change.
"""
from __future__ import annotations

import contextvars
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Any, Iterator

from pgvector.sqlalchemy import Vector
from sqlalchemy import (
    BigInteger, Boolean, CheckConstraint, DateTime, Float, ForeignKey, Index, Integer, String, Text,
    create_engine, func, select, text,
)
from sqlalchemy.dialects.postgresql import JSONB, UUID
from sqlalchemy.engine import Engine
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, sessionmaker

import llm
from config import EMBED_DIM, get_settings


def _now() -> datetime:
    return datetime.now(timezone.utc)


class Base(DeclarativeBase):
    pass


# ---------------------------------------------------------------------------------------------
# Users and login sessions
# ---------------------------------------------------------------------------------------------
class User(Base):
    """A chat user. The password is stored only as a salted hash (see auth.py), never in clear."""
    __tablename__ = "users"
    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    username: Mapped[str] = mapped_column(String(40), unique=True, index=True)   # stored lower-case
    password_hash: Mapped[str] = mapped_column(String(255))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)


class AuthSession(Base):
    """Server-side login session. The cookie holds a random token; we store only its hash."""
    __tablename__ = "auth_sessions"
    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    token_hash: Mapped[str] = mapped_column(String(64), unique=True, index=True)
    user_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), index=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))


# ---------------------------------------------------------------------------------------------
# Conversations and messages
# ---------------------------------------------------------------------------------------------
class Conversation(Base):
    __tablename__ = "conversations"
    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    user_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"))
    title: Mapped[str] = mapped_column(String(120), default="New chat")
    # Skills profile derived from an uploaded resume (the resume FILE is never stored).
    profile: Mapped[dict[str, Any] | None] = mapped_column(JSONB, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now, onupdate=_now)
    __table_args__ = (Index("ix_conversations_user_updated", "user_id", "updated_at"),)


class Message(Base):
    __tablename__ = "messages"
    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    conversation_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("conversations.id", ondelete="CASCADE"))
    role: Mapped[str] = mapped_column(String(10))                       # user | assistant
    kind: Mapped[str] = mapped_column(String(10), default="text")       # text | file | jobs
    content: Mapped[str] = mapped_column(Text)
    payload: Mapped[dict[str, Any] | None] = mapped_column(JSONB, nullable=True)  # job cards, file info
    category: Mapped[str | None] = mapped_column(String(40), nullable=True)       # router's question type
    # Human feedback buttons (on assistant messages) - kept separate from AI-evaluated sentiment.
    feedback: Mapped[str | None] = mapped_column(String(12), nullable=True)
    feedback_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    ai_sentiment: Mapped[str | None] = mapped_column(String(12), nullable=True)
    ai_sentiment_reason: Mapped[str | None] = mapped_column(Text, nullable=True)
    ai_sentiment_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)
    __table_args__ = (
        CheckConstraint("role in ('user','assistant')", name="ck_messages_role"),
        CheckConstraint("kind in ('text','file','jobs')", name="ck_messages_kind"),
        CheckConstraint("feedback in ('happy','neutral','not_happy')", name="ck_messages_feedback"),
        CheckConstraint("ai_sentiment in ('happy','neutral','not_happy')", name="ck_messages_ai_sentiment"),
        Index("ix_messages_conversation_created", "conversation_id", "created_at"),
    )


# ---------------------------------------------------------------------------------------------
# Token + cost log (one row per Gemini call) - the dashboard reads this
# ---------------------------------------------------------------------------------------------
class LLMCall(Base):
    __tablename__ = "llm_calls"
    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    conversation_id: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey("conversations.id", ondelete="SET NULL"), nullable=True, index=True)
    message_id: Mapped[uuid.UUID | None] = mapped_column(                # the user message ("query") it served
        ForeignKey("messages.id", ondelete="SET NULL"), nullable=True, index=True)
    step: Mapped[str] = mapped_column(String(32), index=True)           # router | answer | embed_query | ...
    model: Mapped[str] = mapped_column(String(48))
    input_tokens: Mapped[int] = mapped_column(Integer, default=0)
    cached_tokens: Mapped[int] = mapped_column(Integer, default=0)
    output_tokens: Mapped[int] = mapped_column(Integer, default=0)
    thinking_tokens: Mapped[int] = mapped_column(Integer, default=0)
    cost_usd: Mapped[float] = mapped_column(Float, default=0.0)
    cost_inr: Mapped[float] = mapped_column(Float, default=0.0)
    price_version: Mapped[str] = mapped_column(String(16))               # which price-table row was used
    latency_ms: Mapped[int] = mapped_column(Integer, default=0)
    attempts: Mapped[int] = mapped_column(Integer, default=1)
    tokens_estimated: Mapped[bool] = mapped_column(Boolean, default=False)
    ok: Mapped[bool] = mapped_column(Boolean, default=True)
    error: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now, index=True)


# ---------------------------------------------------------------------------------------------
# Knowledge Base chunks + their embeddings
# ---------------------------------------------------------------------------------------------
class KBChunk(Base):
    __tablename__ = "kb_chunks"
    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    position: Mapped[int] = mapped_column(Integer)                       # order in the document
    chunk_key: Mapped[str] = mapped_column(String(100))
    section_path: Mapped[str] = mapped_column(Text)
    heading: Mapped[str] = mapped_column(Text)
    content: Mapped[str] = mapped_column(Text)
    token_count: Mapped[int] = mapped_column(Integer)
    content_hash: Mapped[str] = mapped_column(String(64), unique=True)   # re-ingest only embeds changed chunks
    is_fallback: Mapped[bool] = mapped_column(Boolean, default=False)    # About/Contact chunks
    embedding: Mapped[list[float]] = mapped_column(Vector(EMBED_DIM))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)
    __table_args__ = (
        # HNSW index with cosine distance: fast nearest-neighbour search by meaning.
        Index(
            "ix_kb_chunks_embedding_hnsw", "embedding",
            postgresql_using="hnsw",
            postgresql_with={"m": 16, "ef_construction": 64},
            postgresql_ops={"embedding": "vector_cosine_ops"},
        ),
    )


# ---------------------------------------------------------------------------------------------
# Engine / sessions
# ---------------------------------------------------------------------------------------------
_engine: Engine | None = None
_SessionFactory: sessionmaker[Session] | None = None


def get_engine() -> Engine:
    """Create the engine once. The Supabase URL starts with postgresql://; we use the psycopg 3 driver."""
    global _engine, _SessionFactory
    if _engine is None:
        url = get_settings().require_database_url()
        if url.startswith("postgresql://"):
            url = "postgresql+psycopg://" + url[len("postgresql://"):]
        _engine = create_engine(
            url,
            pool_size=5, max_overflow=2,      # stay well inside the pooler's connection limit
            pool_pre_ping=True,               # drop dead connections instead of failing a chat
            pool_recycle=240,                 # refresh connections before the pooler closes them
        )
        _SessionFactory = sessionmaker(_engine, expire_on_commit=False)
    return _engine


@contextmanager
def session_scope() -> Iterator[Session]:
    """`with session_scope() as s:` -> commits on success, rolls back on any error."""
    get_engine()
    assert _SessionFactory is not None
    session = _SessionFactory()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def init_db() -> None:
    """Enable pgvector and create any missing tables/indexes. Safe to run repeatedly."""
    engine = get_engine()
    with engine.begin() as conn:
        conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
    Base.metadata.create_all(engine)


def ping() -> bool:
    """Used by /health (and by the keep-alive pinger so the free database never pauses)."""
    with session_scope() as s:
        return s.execute(text("select 1")).scalar() == 1


# ---------------------------------------------------------------------------------------------
# Logging Gemini calls to the database
# ---------------------------------------------------------------------------------------------
# The request handler sets these so every call made while answering one message is tied to it.
_call_context: contextvars.ContextVar[dict[str, Any]] = contextvars.ContextVar("llm_call_context", default={})


def set_call_context(conversation_id: uuid.UUID | None = None, message_id: uuid.UUID | None = None) -> None:
    """Tag all following Gemini calls (in this request) with the conversation and user message."""
    _call_context.set({"conversation_id": conversation_id, "message_id": message_id})


def log_call(rec: llm.CallRecord) -> None:
    """Recorder registered with llm.py: stores one CallRecord as one llm_calls row."""
    ctx = _call_context.get()
    with session_scope() as s:
        s.add(LLMCall(
            conversation_id=ctx.get("conversation_id"), message_id=ctx.get("message_id"),
            step=rec.step, model=rec.model, input_tokens=rec.input_tokens, cached_tokens=rec.cached_tokens,
            output_tokens=rec.output_tokens, thinking_tokens=rec.thinking_tokens, cost_usd=rec.cost_usd,
            cost_inr=rec.cost_inr, price_version=rec.price_version, latency_ms=rec.latency_ms,
            attempts=rec.attempts, tokens_estimated=rec.tokens_estimated, ok=rec.ok, error=rec.error,
        ))


def total_spend_inr() -> float:
    """Total logged spend so far. Used at startup so the spend cap survives restarts."""
    with session_scope() as s:
        return float(s.execute(select(func.coalesce(func.sum(LLMCall.cost_inr), 0.0))).scalar() or 0.0)


def connect_llm_logging() -> float:
    """Wire llm.py to this database (call once at startup). Returns the spend already logged (Rs)."""
    llm.set_recorder(log_call)
    spent = total_spend_inr()
    llm.set_spend_baseline(spent)
    return spent
