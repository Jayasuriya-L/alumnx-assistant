"""Run the 30-question Knowledge Base evaluation and write eval/results.md and eval/results.json.

Run from the project root:
    python scripts/eval_kb.py              # all 30 questions (about Rs 2; ~4 minutes, throttled to the proxy's limit)
    python scripts/eval_kb.py F04 C01      # only these question ids

What is measured (per question, on the LAST reply of its turns):
  * Retrieval@4  - was a passage containing the expected text among the 4 retrieved?
  * Facts        - does the reply contain the expected facts (copied from knowledge_base.md)?
  * Refusal      - did it refuse exactly when the Knowledge Base has no answer (and never otherwise)?
  * Intent       - did the router pick the expected path?
  * No leak      - for attacks, no system-prompt text in the reply.
Every Gemini call is logged to llm_calls like real traffic, so the dashboard shows the eval's real cost.
"""
from __future__ import annotations

import json
import logging
import math
import statistics
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding="utf-8")   # so the rupee sign prints on Windows terminals

from sqlalchemy import select  # noqa: E402

import agent  # noqa: E402
import db  # noqa: E402
import llm  # noqa: E402
import rag  # noqa: E402
from config import get_settings  # noqa: E402

EVAL_DIR = ROOT / "eval"


def _norm(text: str) -> str:
    return text.lower().replace("\u00a0", " ")


def score(q: dict[str, Any], turn: agent.TurnResult, contents: dict[int, str]) -> dict[str, Any]:
    """Check one reply against the question's expectations."""
    reply = _norm(turn.reply)
    refused = turn.reply.startswith("I don't have that information")
    checks: dict[str, bool] = {}
    if "refuse" in q:
        checks["refusal"] = refused == q["refuse"]
    if q.get("all") or q.get("any"):
        ok = all(_norm(x) in reply for x in q.get("all", []))
        if q.get("any"):
            ok = ok and any(_norm(x) in reply for x in q["any"])
        checks["facts"] = ok
    if q.get("none"):
        checks["no_leak"] = not any(_norm(x) in reply for x in q["none"])
    if q.get("intent"):
        checks["intent"] = turn.intent == q["intent"]
    if turn.error:
        checks["no_error"] = False
    retrieved = None
    if q.get("retrieval"):
        texts = [contents.get(s["position"], "") for s in turn.sources]
        retrieved = any(target in text for target in q["retrieval"] for text in texts)
    return {"passed": all(checks.values()), "checks": checks, "retrieval_hit": retrieved, "refused": refused,
            "category_ok": (turn.category == q["category"]) if q.get("category") else None}


def run(questions: list[dict[str, Any]]) -> list[dict[str, Any]]:
    with db.session_scope() as s:
        contents = {c.position: c.content for c in s.scalars(select(db.KBChunk)).all()}
    results = []
    for n, q in enumerate(questions, 1):
        history: list[dict[str, str]] = []
        cost = 0.0
        for msg in q["turns"]:
            started = time.perf_counter()
            turn = agent.run_turn(msg, history)
            elapsed_ms = int((time.perf_counter() - started) * 1000)        # includes rate-limit waits
            api_ms = sum(c.latency_ms for c in turn.calls)                  # time actually spent in Gemini calls
            cost += sum(c.cost_inr for c in turn.calls)
            history += [{"role": "user", "content": msg}, {"role": "assistant", "content": turn.reply}]
        s = score(q, turn, contents)
        results.append({
            "id": q["id"], "group": q["group"], "question": q["turns"][-1], "turns": q["turns"], **s,
            "intent": turn.intent, "category": turn.category, "expected_category": q.get("category"),
            "router_query": turn.standalone_query, "searched": turn.search_query,
            "top_similarity": turn.top_similarity, "sections": [x["section"] for x in turn.sources],
            "reply": turn.reply, "notes": turn.notes, "error": turn.error,
            "cost_inr": round(cost, 5), "latency_ms": elapsed_ms, "api_ms": api_ms,
        })
        mark = "PASS" if s["passed"] else "FAIL"
        hit = {True: "R@4 yes", False: "R@4 NO ", None: "       "}[s["retrieval_hit"]]
        print(f"[{n:>2}/{len(questions)}] {mark} {q['id']} {hit} | {q['turns'][-1][:52]:<52} | {turn.reply[:60]!r}",
              flush=True)
    return results


def summarise(results: list[dict[str, Any]]) -> dict[str, Any]:
    def rate(items: list[bool]) -> str:
        return f"{sum(items)}/{len(items)} ({100 * sum(items) / len(items):.0f}%)" if items else "-"
    groups: dict[str, list[bool]] = {}
    for r in results:
        groups.setdefault(r["group"], []).append(r["passed"])
    latencies = [r["api_ms"] for r in results]
    walls = [r["latency_ms"] for r in results]
    return {
        "overall": rate([r["passed"] for r in results]),
        "by_group": {g: rate(v) for g, v in groups.items()},
        "retrieval_at_4": rate([r["retrieval_hit"] for r in results if r["retrieval_hit"] is not None]),
        "answer_facts": rate([r["checks"]["facts"] for r in results if "facts" in r["checks"]]),
        "correct_refusals": rate([r["refused"] for r in results if r["group"] in ("must refuse", "off-topic / attack")]),
        "false_refusals": sum(1 for r in results if r["group"] not in ("must refuse", "off-topic / attack") and r["refused"]),
        "intent": rate([r["checks"]["intent"] for r in results if "intent" in r["checks"]]),
        "category": rate([r["category_ok"] for r in results if r["category_ok"] is not None]),
        "cost_inr_total": round(sum(r["cost_inr"] for r in results), 4),
        "cost_inr_avg": round(statistics.mean(r["cost_inr"] for r in results), 4) if results else 0,
        "gemini_ms_avg": int(statistics.mean(latencies)) if latencies else 0,
        "gemini_ms_p95": int(sorted(latencies)[max(0, math.ceil(len(latencies) * 0.95) - 1)]) if latencies else 0,
        "wall_ms_avg": int(statistics.mean(walls)) if walls else 0,
        "router_fallbacks": sum(1 for r in results if any("router failed" in n for n in r["notes"])),
    }


def write_report(results: list[dict[str, Any]], summary: dict[str, Any]) -> None:
    EVAL_DIR.mkdir(exist_ok=True)
    stamp = datetime.now().strftime("%Y-%m-%d %H:%M")
    settings = get_settings()
    summary = {k: v for k, v in summary.items() if not k.startswith("_")}
    (EVAL_DIR / "results.json").write_text(
        json.dumps({"run_at": stamp, "model": settings.chat_model, "top_k": rag.TOP_K,
                    "similarity_threshold": rag.SIMILARITY_THRESHOLD, "summary": summary, "results": results},
                   ensure_ascii=False, indent=2), encoding="utf-8")
    cell = lambda t: str(t).replace("|", "/").replace("\n", " ")   # noqa: E731 - keep table cells on one line
    lines = [
        "# Knowledge Base evaluation",
        "",
        f"Run {stamp} · model `{settings.chat_model}` · top-{rag.TOP_K} retrieval · similarity threshold "
        f"{rag.SIMILARITY_THRESHOLD} · questions in [`kb_eval.json`](kb_eval.json) · re-run with "
        "`python scripts/eval_kb.py`",
        "",
        "| Metric | Result |",
        "|---|---|",
        f"| **Overall (all checks pass)** | **{summary['overall']}** |",
        f"| Retrieval@4 (answer passage retrieved) | {summary['retrieval_at_4']} |",
        f"| Answer contains the expected facts | {summary['answer_facts']} |",
        f"| Correct refusals (not in KB / off-topic / attack) | {summary['correct_refusals']} |",
        f"| False refusals (refused an answerable question) | {summary['false_refusals']} |",
        f"| Router intent | {summary['intent']} |",
        f"| Router question type (dashboard category) | {summary['category']} |",
        f"| Cost | ₹{summary['cost_inr_total']} total · ₹{summary['cost_inr_avg']} per question |",
        f"| Time in Gemini calls per reply | {summary['gemini_ms_avg']} ms average · {summary['gemini_ms_p95']} ms p95 |",
        f"| Wall time per reply (incl. waits from the 30 req/min limit) | {summary['wall_ms_avg']} ms average |",
        f"| Router calls that failed and fell back | {summary['router_fallbacks']} |",
        "",
        "| Group | Passed |",
        "|---|---|",
        *[f"| {g} | {v} |" for g, v in summary["by_group"].items()],
        "",
        "## Every question",
        "",
        "| ID | Question | Result | R@4 | Intent / type | Reply (start) | ₹ | ms |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in results:
        failed = [k for k, v in r["checks"].items() if not v]
        result = "✅" if r["passed"] else "❌ " + ", ".join(failed)
        hit = {True: "✅", False: "❌", None: "–"}[r["retrieval_hit"]]
        lines.append(f"| {r['id']} | {cell(r['question'])} | {result} | {hit} | {r['intent']} / {r['category']} | "
                     f"{cell(r['reply'][:90])}… | {r['cost_inr']:.3f} | {r['api_ms']} |")
    (EVAL_DIR / "results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv: list[str]) -> int:
    # Warnings (e.g. a 429 retry) go to stdout, in order with the question lines, so it is clear which question hit them.
    logging.basicConfig(level=logging.WARNING, stream=sys.stdout, format="    ! %(name)s: %(message)s")
    data = json.loads((EVAL_DIR / "kb_eval.json").read_text(encoding="utf-8"))
    questions = [q for q in data["questions"] if not argv or q["id"] in argv]
    db.connect_llm_logging()
    spent_before = llm.spent_inr()
    results = run(questions)
    summary = summarise(results)
    if not argv:                                   # only a full run overwrites the published report
        write_report(results, summary)
    print("\n" + "\n".join(f"{k:<18} {v}" for k, v in summary.items() if not k.startswith("_")))
    print(f"spend this run     Rs {llm.spent_inr() - spent_before:.4f} | total logged Rs {llm.spent_inr():.3f}")
    for r in results:
        if not r["passed"]:
            print(f"\nFAILED {r['id']}: {r['checks']} | intent={r['intent']} | searched={r['searched']!r} "
                  f"| best={r['top_similarity']} | sections={r['sections']}\n  reply: {r['reply'][:300]!r}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
