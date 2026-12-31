"""The chat pipeline, built as a LangGraph state machine:

    START -> router -+-> knowledge     -> retrieve -> answer   -> END     (agent 2)
                     +-> job_followup  ------------> followup -> END     (agent 5, no new search)
                     +-> greeting/jobs ------------> answer   -> END

A resume upload does NOT go through this graph: it has its own pipeline in resume_flow.py
(parse -> search -> filter -> rank). Both paths share the same LLM wrapper and cost logging.

Why LangGraph: the workflow is explicit (which step runs when), and each step is a small
function with its own prompt.

The pipeline never crashes the chat: any failure becomes a friendly reply (see run_turn).
"""
from __future__ import annotations

import logging
import operator
import re
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Annotated, Any, Literal, TypedDict, get_args

from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

import llm
import prompts
import rag
import resume_flow          # only for profile_text(): one place formats a profile for prompts

log = logging.getLogger("alumnx.agent")

MAX_MESSAGE_CHARS = 1000      # longest user message we accept (the API checks this too)
HISTORY_MESSAGES = 6          # only the last 6 messages are sent as context (keeps tokens, and cost, low)
HISTORY_CHARS = 500           # each past message is cut to this length
ANSWER_MAX_TOKENS = 350       # replies are ~100 words; this cap just stops a runaway answer


# ---------------------------------------------------------------------------------------------
# Router output schema (strict JSON)
# ---------------------------------------------------------------------------------------------
Intent = Literal["knowledge", "greeting", "jobs", "job_followup"]
Category = Literal["programs_courses", "admission_cohorts", "job_opportunities", "career_guidance", "others"]
assert set(get_args(Category)) == set(prompts.CATEGORY_LABELS), "router categories must match the dashboard labels"


class RouterDecision(BaseModel):
    intent: Intent
    category: Category
    standalone_query: str = Field(description="Self-contained English search query, max 25 words")


# ---------------------------------------------------------------------------------------------
# Graph state
# ---------------------------------------------------------------------------------------------
class ChatState(TypedDict, total=False):
    message: str
    history: list[dict[str, str]]                    # [{"role": "user"|"assistant", "content": "..."}]
    intent: str
    category: str
    standalone_query: str
    jobs_context: dict[str, Any] | None              # saved resume profile + jobs already shown (None = no resume yet)
    retrieval: rag.Retrieval | None
    reply: str
    calls: Annotated[list[llm.CallRecord], operator.add]   # every Gemini call made this turn
    notes: Annotated[list[str], operator.add]              # corrections the code made, for logs and the dashboard


def _format_history(history: list[dict[str, str]]) -> str:
    """Last few messages as plain 'User: ... / Assistant: ...' lines (untrusted text is defanged)."""
    if not history:
        return prompts.NO_HISTORY
    lines = []
    for m in history[-HISTORY_MESSAGES:]:
        who = "User" if m.get("role") == "user" else "Assistant"
        lines.append(f"{who}: {prompts.defang(str(m.get('content', '')))[:HISTORY_CHARS]}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------------------------
# Nodes (each one is a small step)
# ---------------------------------------------------------------------------------------------
def router_node(state: ChatState) -> dict[str, Any]:
    """Agent 1: decide intent + question type + a standalone search query."""
    message = state["message"]
    prompt = prompts.ROUTER_INPUT_TEMPLATE.format(
        jobs_shown="yes" if state.get("jobs_context") else "no",   # lets the router pick "job_followup"
        history=_format_history(state["history"]), message=prompts.defang(message),
    )
    try:
        result = llm.generate(
            "router", prompt, system=prompts.ROUTER_SYSTEM, schema=RouterDecision,
            max_output_tokens=200, temperature=0.0,
        )
        decision = result.parsed if isinstance(result.parsed, RouterDecision) else RouterDecision.model_validate_json(result.text)
        query = (decision.standalone_query or "").strip()[:300] or message
        intent, notes = decision.intent, []
        if intent == "job_followup" and not state.get("jobs_context"):
            intent = "jobs"                           # nothing was shown yet: treat it as a request for jobs
            notes.append("job_followup without saved jobs -> jobs")
        return {"intent": intent, "category": decision.category, "standalone_query": query,
                "calls": [result.record], "notes": notes}
    except llm.BudgetExceeded:
        raise                                         # stop everything: the spend cap is a hard limit
    except Exception as exc:                          # noqa: BLE001
        # A routing hiccup must not kill the chat: treat it as a plain knowledge question.
        log.warning("router failed (%s); falling back to a knowledge question", exc)
        return {"intent": "knowledge", "category": "others", "standalone_query": message, "calls": [],
                "notes": [f"router failed ({type(exc).__name__}) -> knowledge"]}


def _norm(text: str) -> str:
    """Lower-case and keep only letters/digits, so two sentences can be compared loosely."""
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


# A closing "offer" sentence: "Would you like to know the fee?", "Shall I share the dates?"
_OFFER_WORDS = re.compile(r"\b(would you like|do you want|shall i|should i|want me to|are you interested)\b", re.I)
# A short reply that accepts the previous offer: "yes", "sure", "ok please", "tell me".
_ACCEPT = re.compile(r"^\s*(yes|yeah|yep|sure|ok|okay|please|go ahead|tell me|of course|definitely)\b", re.I)
# Words that carry no topic, so "next cohort date" and "upcoming cohort dates" compare as the same offer.
_OFFER_STOP = frozenset(
    "would you like do want shall should i me to know learn hear see more about the a an of for our your these this "
    "that is are what which on in and or any other some details detail information share tell interested also".split())


def split_offer(reply: str) -> tuple[str, str | None]:
    """Split a reply into (body, closing offer sentence). Returns (reply, None) when it ends without an offer."""
    text = reply.rstrip()
    match = re.search(r"(?:^|(?<=[.!?])\s+|\n)([^.!?\n]*\?)\s*$", text)
    if not match or not _OFFER_WORDS.search(match.group(1)):
        return reply, None
    return text[: match.start(1)].rstrip(), match.group(1).strip()


def _topic(offer: str) -> frozenset[str]:
    words = re.findall(r"[a-z0-9]+", offer.lower())
    return frozenset(w[:-1] if len(w) > 3 and w.endswith("s") else w for w in words if w not in _OFFER_STOP)


def drop_repeated_offer(reply: str, history: list[dict[str, str]], message: str = "") -> str:
    """Keep closing offers rare and fresh. The small model ends almost every reply with "Would you like
    to know...?" even when told not to, so we enforce it in code. The offer sentence is removed when:
      * the previous reply already ended with an offer and the user moved on instead of accepting it
        (offering again would be nagging); or
      * an earlier reply already offered the same topic (word overlap of at least half).
    Only the offer sentence is cut, never the answer before it, and a reply is never emptied.
    """
    body, offer = split_offer(reply)
    if offer is None or not body:
        return reply
    earlier = [m.get("content", "") for m in history if m.get("role") == "assistant"]
    if earlier and split_offer(earlier[-1])[1] and not _ACCEPT.match(message or ""):
        return body                                           # last offer was ignored: don't nag
    topic = _topic(offer)
    for previous in earlier:
        old = split_offer(previous)[1]
        if old and topic and len(topic & _topic(old)) / len(topic | _topic(old)) >= 0.5:
            return body                                       # same topic offered before
    return reply


def route_after_router(state: ChatState) -> str:
    """Knowledge questions need a Knowledge Base lookup; job follow-ups use the saved profile instead."""
    if state["intent"] == "knowledge":
        return "retrieve"
    if state["intent"] == "job_followup":
        return "followup"
    return "answer"


def retrieve_node(state: ChatState) -> dict[str, Any]:
    """Deterministic step (not an agent): embed the query and fetch the best passages."""
    retrieval = rag.retrieve(state["standalone_query"])
    return {"retrieval": retrieval, "calls": retrieval.records}


def answer_node(state: ChatState) -> dict[str, Any]:
    """Agent 2: write the short grounded reply (or the honest refusal)."""
    retrieval = state.get("retrieval")
    prompt = prompts.ANSWER_INPUT_TEMPLATE.format(
        context=retrieval.context() if retrieval and retrieval.passages else prompts.NO_PASSAGES,
        history=_format_history(state["history"]),
        intent=state["intent"],
        message=prompts.defang(state["message"]),
    )
    result = llm.generate(
        "answer", prompt, system=prompts.ANSWER_SYSTEM, max_output_tokens=ANSWER_MAX_TOKENS, temperature=0.2
    )
    # An empty reply (e.g. a safety block) falls back to the honest refusal instead of silence.
    reply = drop_repeated_offer(result.text, state["history"], state["message"]) if result.text else prompts.REFUSAL
    notes = ["empty model reply -> refusal"] if not result.text else (
        ["follow-up offer removed"] if reply != result.text else [])
    return {"reply": reply, "calls": [result.record], "notes": notes}


def followup_node(state: ChatState) -> dict[str, Any]:
    """Agent 5: answer a question about the jobs already shown. No MCP call, no Knowledge Base."""
    ctx = state.get("jobs_context") or {}
    shown = ctx.get("jobs", [])
    jobs_text = "\n".join(
        f"{j.get('rank', i + 1)}. {j.get('title', '')}"
        + (f" at {j['company']}" if j.get("company") else "")
        + f" | fit: {j.get('fit', '')} | why: {j.get('why_it_fits', '')}"
        + (f" | skills to add: {', '.join(j['skills_to_add'])}" if j.get("skills_to_add") else "")
        for i, j in enumerate(shown)
    )
    prompt = prompts.FOLLOWUP_INPUT.format(
        profile=resume_flow.profile_text(ctx.get("profile", {})),
        jobs=prompts.defang(jobs_text),
        history=_format_history(state["history"]),
        message=prompts.defang(state["message"]),
    )
    result = llm.generate(
        "followup", prompt, system=prompts.FOLLOWUP_SYSTEM, max_output_tokens=ANSWER_MAX_TOKENS, temperature=0.3
    )
    reply = drop_repeated_offer(result.text, state["history"], state["message"]) if result.text else prompts.REFUSAL
    notes = ["empty model reply -> refusal"] if not result.text else (
        ["follow-up offer removed"] if reply != result.text else [])
    return {"reply": reply, "calls": [result.record], "notes": notes}


@lru_cache(maxsize=1)
def _graph():
    g = StateGraph(ChatState)
    g.add_node("router", router_node)
    g.add_node("retrieve", retrieve_node)
    g.add_node("answer", answer_node)
    g.add_node("followup", followup_node)
    g.add_edge(START, "router")
    g.add_conditional_edges(
        "router", route_after_router, {"retrieve": "retrieve", "answer": "answer", "followup": "followup"})
    g.add_edge("retrieve", "answer")
    g.add_edge("answer", END)
    g.add_edge("followup", END)
    return g.compile()


# ---------------------------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------------------------
@dataclass
class TurnResult:
    reply: str
    intent: str = "knowledge"
    category: str = "others"
    standalone_query: str = ""
    sources: list[dict[str, Any]] = field(default_factory=list)
    top_similarity: float | None = None
    used_fallback: bool = False
    calls: list[llm.CallRecord] = field(default_factory=list)
    error: str | None = None          # None = fine; otherwise a short reason ("budget", "llm_error")
    search_query: str = ""            # the text actually searched (the router's query without the company name)
    notes: list[str] = field(default_factory=list)   # corrections the code made this turn


def run_turn(message: str, history: list[dict[str, str]] | None = None,
             jobs_context: dict[str, Any] | None = None) -> TurnResult:
    """Answer one user message. `history` = earlier messages of this conversation, oldest first.

    `jobs_context` = {"profile": ..., "jobs": [...]} saved from an earlier resume upload, if any.
    """
    message = (message or "").strip()[:MAX_MESSAGE_CHARS]
    if not message:
        return TurnResult(reply="Please type a message and I'll be happy to help.", error="empty")
    try:
        out = _graph().invoke(
            {"message": message, "history": history or [], "jobs_context": jobs_context, "calls": [], "notes": []})
    except llm.BudgetExceeded:
        return TurnResult(reply=prompts.BUDGET_MESSAGE, error="budget")
    except llm.LLMError as exc:
        log.error("LLM error: %s", exc)
        return TurnResult(reply=prompts.ERROR_MESSAGE, error="llm_error")
    except Exception:                                  # noqa: BLE001 - last line of defence
        log.exception("unexpected pipeline error")
        return TurnResult(reply=prompts.ERROR_MESSAGE, error="internal_error")

    retrieval: rag.Retrieval | None = out.get("retrieval")
    return TurnResult(
        reply=out["reply"], intent=out["intent"], category=out["category"],
        standalone_query=out.get("standalone_query", ""),
        sources=retrieval.sources() if retrieval else [],
        top_similarity=retrieval.top_similarity if retrieval else None,
        used_fallback=retrieval.used_fallback if retrieval else False,
        calls=out.get("calls", []),
        search_query=retrieval.query if retrieval else "",
        notes=out.get("notes", []),
    )
