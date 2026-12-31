"""Terminal chat for testing the pipeline before the website exists.

Run from the project root:
    python scripts/chat_cli.py "What is the fee?" "Does it cost more with placement?"   # scripted conversation
    python scripts/chat_cli.py                                                          # interactive (type 'quit' to stop)

Each reply is followed by what happened behind the scenes: the router's decision, the passages
found, and the tokens and cost of every step. Calls are logged to the database like in the real app.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.stdout.reconfigure(encoding="utf-8")   # so the rupee sign prints on Windows terminals

import agent  # noqa: E402
import db  # noqa: E402
import llm  # noqa: E402


def show(turn: agent.TurnResult, spent_before: float) -> None:
    print(f"\n  router : intent={turn.intent} | category={turn.category}")
    print(f"           search query: {turn.standalone_query!r}")
    if turn.sources:
        weak = " (weak match -> About+Contact fallback added)" if turn.used_fallback else ""
        print(f"  search : best similarity {turn.top_similarity:.3f}{weak}")
        for s in turn.sources:
            sim = f"{s['similarity']:.3f}" if s["similarity"] is not None else " n/a "
            print(f"           [{s['kind']:<8} {sim}] #{s['position']:<2} {s['section'][-62:]}")
    print(f"\n  REPLY  : {turn.reply}\n")
    for c in turn.calls:
        extra = f" thinking={c.thinking_tokens}" if c.thinking_tokens else ""
        est = "~" if c.tokens_estimated else ""
        print(f"  tokens : {c.step:<12} in={est}{c.input_tokens:<5} out={c.output_tokens:<4}{extra} "
              f"Rs {c.cost_inr:.5f}  {c.latency_ms} ms")
    turn_cost = sum(c.cost_inr for c in turn.calls)
    print(f"  cost   : this message Rs {turn_cost:.5f} | total logged spend Rs {llm.spent_inr():.5f}"
          + (f" | ERROR={turn.error}" if turn.error else ""))


def main() -> int:
    db.connect_llm_logging()                      # log calls to the DB and load the spend baseline
    history: list[dict[str, str]] = []
    scripted = sys.argv[1:]
    n = 0
    while True:
        if scripted:
            if n >= len(scripted):
                break
            message = scripted[n]
        else:
            try:
                message = input("\nyou> ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if message.lower() in {"quit", "exit"}:
                break
        n += 1
        print(f"\n{'=' * 100}\nYOU    : {message}")
        before = llm.spent_inr()
        turn = agent.run_turn(message, history)
        show(turn, before)
        history += [{"role": "user", "content": message}, {"role": "assistant", "content": turn.reply}]
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
