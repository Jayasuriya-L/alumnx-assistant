"""The ONE place that talks to Gemini (through the Alumnx proxy).

Everything else in the app calls generate() or embed(). Centralising it gives us, once:
  * the proxy client (key + base_url, never direct Google)
  * real token + cost logging for every call, tagged with the pipeline step
  * a spend cap, so a bug or test loop can never burn the whole Rs 50 credit
  * a rate limiter for the proxy's 30 requests/minute limit
  * bounded retries on temporary errors (never an unbounded loop that costs money)
"""
from __future__ import annotations

import logging
import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Any, Callable

from google import genai
from google.genai import errors as genai_errors
from google.genai import types

from config import get_settings
from pricing import compute_cost

log = logging.getLogger("alumnx.llm")

# ---- proxy limits (from the FDE Talent Hunt brief) -----------------------------------------
MAX_OUTPUT_TOKENS = 4096          # proxy cap per reply
MAX_REQUEST_BYTES = 190_000       # proxy cap is 200 KB; keep a safety margin
EMBED_BATCH_SIZE = 100            # max texts per embedding call
# The proxy allows 30/min, but in the 30-question eval it still answered "429: Limit is 30 requests per
# minute" once while we stayed at 28, so we keep a wider margin.
RPM_LIMIT = 25
TRANSIENT_CODES = {429, 500, 502, 503, 504}
RETRY_DELAYS_S = (2.0, 6.0)       # server errors (5xx): at most 3 attempts per call
# A 429 means the proxy's per-minute window is full: a 2-second retry only hits the same wall, so wait
# long enough for the window to move (5 + 15 + 30 s at most).
RATE_LIMIT_DELAYS_S = (5.0, 15.0, 30.0)
# Per-attempt HTTP timeout. Without one, a hung proxy (it runs on a host that can cold-start) would freeze a
# chat request forever. Normal calls take 1-3 s; 40 s leaves room for a cold start. A timed-out attempt is
# retried once at most, so a chat never waits much more than about a minute and a half.
HTTP_TIMEOUT_MS = 40_000
TIMEOUT_RETRIES = 1


class BudgetExceeded(RuntimeError):
    """The configured spend cap was reached; no further Gemini calls are made."""


class LLMError(RuntimeError):
    """A Gemini call failed for good. `step` says which pipeline step it was."""

    def __init__(self, step: str, message: str, code: int | None = None) -> None:
        super().__init__(f"[{step}] {message}")
        self.step = step
        self.code = code


@dataclass
class CallRecord:
    """One row of the token/cost log (db.py stores it; the dashboard reads it)."""
    step: str                 # router | answer | embed_query | embed_chunks | resume_parse | ...
    model: str
    input_tokens: int
    cached_tokens: int
    output_tokens: int
    thinking_tokens: int
    cost_usd: float
    cost_inr: float
    price_version: str
    latency_ms: int
    attempts: int
    tokens_estimated: bool = False   # True only for embeddings (the API does not report their tokens)
    ok: bool = True
    error: str | None = None


@dataclass
class LLMResult:
    text: str
    parsed: Any               # Pydantic object when a response schema was given, else None
    finish_reason: str | None
    record: CallRecord


@dataclass
class EmbedResult:
    vectors: list[list[float]]
    records: list[CallRecord]


# ---- shared state --------------------------------------------------------------------------
_client: genai.Client | None = None
_client_lock = threading.Lock()
_recorder: Callable[[CallRecord], None] = lambda rec: None   # replaced by db.py at startup
_spend_lock = threading.Lock()
_spent_inr = 0.0                                            # baseline from DB + this session
_rate_lock = threading.Lock()
_call_times: deque[float] = deque()


def get_client() -> genai.Client:
    """Create the proxy client once. base_url points at Alumnx's proxy, not at Google."""
    global _client
    with _client_lock:
        if _client is None:
            s = get_settings()
            _client = genai.Client(
                api_key=s.gemini_api_key,
                http_options=types.HttpOptions(base_url=s.gemini_base_url, timeout=HTTP_TIMEOUT_MS),
            )
        return _client


def set_recorder(fn: Callable[[CallRecord], None]) -> None:
    """db.py registers a function here that saves each CallRecord to the database."""
    global _recorder
    _recorder = fn


def set_spend_baseline(inr: float) -> None:
    """On startup, tell us how much was already spent (sum from the DB) so the cap survives restarts."""
    global _spent_inr
    with _spend_lock:
        _spent_inr = max(inr, 0.0)


def spent_inr() -> float:
    with _spend_lock:
        return _spent_inr


def _check_budget() -> None:
    cap = get_settings().budget_cap_inr
    if spent_inr() >= cap:
        raise BudgetExceeded(f"Spend cap of Rs {cap:.2f} reached (spent Rs {spent_inr():.2f}).")


def _throttle() -> None:
    """Sliding-window limiter: never more than RPM_LIMIT calls in any 60 seconds."""
    with _rate_lock:
        now = time.monotonic()
        while _call_times and now - _call_times[0] >= 60:
            _call_times.popleft()
        if len(_call_times) >= RPM_LIMIT:
            time.sleep(60 - (now - _call_times[0]) + 0.05)
        _call_times.append(time.monotonic())


def _scrub(text: str) -> str:
    """Remove the API key from any error text before it reaches a log or a user."""
    return text.replace(get_settings().gemini_api_key, "***")[:400]


def _save(rec: CallRecord) -> None:
    """Add to the running spend and persist the record. Logging must never crash the chat."""
    global _spent_inr
    with _spend_lock:
        _spent_inr += rec.cost_inr
    try:
        _recorder(rec)
    except Exception:  # noqa: BLE001
        log.exception("Could not persist call record for step %s", rec.step)


def _call_with_retry(step: str, fn: Callable[[], Any]) -> tuple[Any, int, int]:
    """Run one API call. Returns (response, latency_ms, attempts). Retries only temporary errors."""
    _check_budget()
    attempts = 0
    while True:
        attempts += 1
        _throttle()
        started = time.monotonic()
        try:
            resp = fn()
            return resp, int((time.monotonic() - started) * 1000), attempts
        except genai_errors.APIError as exc:
            code = getattr(exc, "code", None)
            delays = RATE_LIMIT_DELAYS_S if code == 429 else RETRY_DELAYS_S
            if code in TRANSIENT_CODES and attempts <= len(delays):
                delay = delays[attempts - 1]
                log.warning("[%s] HTTP %s, retrying in %.0fs (attempt %d)", step, code, delay, attempts)
                time.sleep(delay)
                continue
            raise LLMError(step, _scrub(str(exc)), code) from exc
        except Exception as exc:  # noqa: BLE001 - network errors, timeouts, etc.
            timed_out = "timeout" in type(exc).__name__.lower() or "timed out" in str(exc).lower()
            limit = TIMEOUT_RETRIES if timed_out else len(RETRY_DELAYS_S)
            if attempts <= limit:
                log.warning("[%s] %s, retrying (attempt %d)", step, "timeout" if timed_out else type(exc).__name__, attempts)
                time.sleep(RETRY_DELAYS_S[attempts - 1])
                continue
            raise LLMError(step, _scrub(f"{type(exc).__name__}: {exc}")) from exc


def _guard_size(*parts: str | None) -> None:
    """Reject oversize requests locally instead of paying for a round trip the proxy will refuse."""
    size = sum(len(p.encode("utf-8")) for p in parts if p)
    if size > MAX_REQUEST_BYTES:
        raise ValueError(f"Request is {size} bytes; the proxy limit is about 200 KB.")


def generate(
    step: str,
    contents: str,
    *,
    system: str | None = None,
    schema: Any = None,
    max_output_tokens: int = 512,
    temperature: float = 0.2,
) -> LLMResult:
    """One text generation call. Pass a Pydantic class as `schema` for strict JSON output."""
    _guard_size(contents, system)
    s = get_settings()
    cfg = types.GenerateContentConfig(
        system_instruction=system,
        temperature=temperature,
        max_output_tokens=min(max_output_tokens, MAX_OUTPUT_TOKENS),
    )
    if schema is not None:
        cfg.response_mime_type = "application/json"
        cfg.response_schema = schema

    resp, latency_ms, attempts = _call_with_retry(
        step, lambda: get_client().models.generate_content(model=s.chat_model, contents=contents, config=cfg)
    )

    u = resp.usage_metadata
    # Missing counters come back as None - treat as 0.
    tokens_in = getattr(u, "prompt_token_count", 0) or 0
    cached = getattr(u, "cached_content_token_count", 0) or 0
    tokens_out = getattr(u, "candidates_token_count", 0) or 0
    thinking = getattr(u, "thoughts_token_count", 0) or 0
    cost = compute_cost(s.chat_model, tokens_in, tokens_out, cached, thinking)

    rec = CallRecord(
        step=step, model=s.chat_model, input_tokens=tokens_in, cached_tokens=cached,
        output_tokens=tokens_out, thinking_tokens=thinking, cost_usd=cost.usd, cost_inr=cost.inr,
        price_version=cost.price_version, latency_ms=latency_ms, attempts=attempts,
    )
    _save(rec)

    finish = None
    if resp.candidates:
        finish = str(getattr(resp.candidates[0], "finish_reason", None))
    if finish and "MAX_TOKENS" in finish:
        log.warning("[%s] reply was cut off at max_output_tokens=%d", step, max_output_tokens)

    return LLMResult(text=(resp.text or "").strip(), parsed=getattr(resp, "parsed", None), finish_reason=finish, record=rec)


def embed(texts: list[str], *, step: str, task_type: str) -> EmbedResult:
    """Embed texts (768 dims). task_type: RETRIEVAL_DOCUMENT for KB chunks, RETRIEVAL_QUERY for questions.

    Splits into batches of up to 100 texts per call (the proxy is limited to 30 calls/minute).
    """
    s = get_settings()
    vectors: list[list[float]] = []
    records: list[CallRecord] = []
    for i in range(0, len(texts), EMBED_BATCH_SIZE):
        batch = texts[i : i + EMBED_BATCH_SIZE]
        _guard_size(*batch)
        cfg = types.EmbedContentConfig(task_type=task_type, output_dimensionality=s.embed_dim)
        resp, latency_ms, attempts = _call_with_retry(
            step, lambda b=batch: get_client().models.embed_content(model=s.embed_model, contents=b, config=cfg)
        )
        got = [list(e.values) for e in resp.embeddings]
        if len(got) != len(batch) or any(len(v) != s.embed_dim for v in got):
            raise LLMError(step, f"Embedding response shape is wrong (expected {len(batch)} x {s.embed_dim}).")
        vectors.extend(got)

        # The embedding API does not report token usage, so estimate (~4 chars per token) and flag it.
        est_tokens = sum(max(1, len(t) // 4) for t in batch)
        cost = compute_cost(s.embed_model, est_tokens, 0)
        rec = CallRecord(
            step=step, model=s.embed_model, input_tokens=est_tokens, cached_tokens=0, output_tokens=0,
            thinking_tokens=0, cost_usd=cost.usd, cost_inr=cost.inr, price_version=cost.price_version,
            latency_ms=latency_ms, attempts=attempts, tokens_estimated=True,
        )
        _save(rec)
        records.append(rec)
    return EmbedResult(vectors=vectors, records=records)
