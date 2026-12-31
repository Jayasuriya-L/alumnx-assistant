"""Run the resume -> jobs pipeline from the terminal, then (optionally) ask follow-up questions.

Run from the project root:
    python scripts/resume_cli.py samples/sample_resume.pdf
    python scripts/resume_cli.py samples/sample_resume.pdf "Which job fits me best?" "What should I learn first?"

Shows the detected profile, the 5 recommended jobs, and tokens and cost of every step.
Use only test resumes (yours or made-up) - resumes pass through Alumnx's logged proxy.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.stdout.reconfigure(encoding="utf-8")   # so the rupee sign prints on Windows terminals

import agent  # noqa: E402
import db  # noqa: E402
import llm  # noqa: E402
import resume  # noqa: E402
import resume_flow  # noqa: E402


def show_costs(calls: list[llm.CallRecord]) -> None:
    for c in calls:
        print(f"  tokens : {c.step:<13} in={c.input_tokens:<5} out={c.output_tokens:<4} "
              f"Rs {c.cost_inr:.5f}  {c.latency_ms} ms")
    print(f"  cost   : this step Rs {sum(c.cost_inr for c in calls):.5f} | total logged spend Rs {llm.spent_inr():.5f}")


def main(argv: list[str]) -> None:
    if not argv:
        sys.exit(__doc__)
    path = Path(argv[0])
    data = path.read_bytes()
    text = resume.extract_text(path.name, data)               # in memory only: nothing is written to disk
    print(f"Read {path.name}: {len(text)} characters\n")

    db.connect_llm_logging()                                   # log calls to the DB and load the spend baseline

    result = resume_flow.run_resume(text)
    print(result.reply)
    if result.profile:
        p = result.profile
        print(f"\n  PROFILE: level={p['experience_level']} years={p['years_experience']:g}")
        print(f"           skills  : {', '.join(p['skills'])}")
        print(f"           targets : {', '.join(p['target_roles'])} | keywords: {', '.join(p['search_keywords'])}")
        print(f"  SEARCH : {result.stats}")
    for c in result.cards:
        co = f" at {c['company']}" if c["company"] else ""
        print(f"\n  {c['rank']}. {c['title']}{co}  [{c['fit']}]")
        print(f"     {' | '.join(c['locations'])} | {c['mode'] or '-'} | {c['experience'] or 'experience n/a'}")
        print(f"     why  : {c['why_it_fits']}")
        print(f"     add  : {', '.join(c['skills_to_add']) or '-'}")
        print(f"     link : {c['link']}")
    print()
    show_costs(result.calls)

    context = {"profile": result.profile, "jobs": result.cards} if result.cards else None
    history = [{"role": "assistant", "content": result.reply}]
    for question in argv[1:]:
        print(f"\n--- YOU: {question}")
        turn = agent.run_turn(question, history, jobs_context=context)
        print(f"  router : intent={turn.intent} | category={turn.category}")
        print(f"\n  REPLY  : {turn.reply}\n")
        show_costs(turn.calls)
        history += [{"role": "user", "content": question}, {"role": "assistant", "content": turn.reply}]


if __name__ == "__main__":
    main(sys.argv[1:])
