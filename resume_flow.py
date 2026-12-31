"""Path B: resume text -> skills profile -> job search -> filter + skill match -> rank and explain.

    parse (agent 3, Gemini) -> search (MCP, code) -> filter (code) -> rank (agent 4, Gemini)

Why this beats showing the portal's raw results (the brief awards only basic marks for that):
  * a profile is built first, so we search with the candidate's real target roles and skills
  * we search twice over (resume search + role keyword searches) and merge, then de-duplicate
  * jobs far too senior or too junior are filtered out in code
  * each job's required skills are compared with the candidate's, so "why it fits" and
    "skills to add" are grounded in facts, not guesses
  * links come ONLY from portal data and are joined by id in code: the model can never invent a job
"""
from __future__ import annotations

import logging
import operator
import re
from dataclasses import dataclass, field
from datetime import date
from functools import lru_cache
from typing import Annotated, Any, Literal, TypedDict

from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

import jobs
import llm
import prompts

log = logging.getLogger("alumnx.resume")

TOP_N = 5
JOBS_UNAVAILABLE_MESSAGE = "I couldn't reach the jobs portal just now. Please try uploading your resume again in a moment."


# ---------------------------------------------------------------------------------------------
# Structured outputs
# ---------------------------------------------------------------------------------------------
class ResumeProfile(BaseModel):
    headline: str
    years_experience: float = Field(description="Years of relevant professional experience; 0 for freshers")
    experience_level: Literal["fresher", "junior", "mid", "senior"]
    skills: list[str]
    roles: list[str]
    education: list[str]
    domains: list[str]
    target_roles: list[str]
    search_keywords: list[str]


class JobPick(BaseModel):
    job_id: str
    fit: Literal["strong", "good", "stretch"]
    skills_to_add: list[str]
    why_it_fits: str = ""          # ignored: the sentence is written in code (see _why_sentence)


class RankerOutput(BaseModel):
    picks: list[JobPick]


@dataclass
class Candidate:
    job: jobs.Job
    matched: list[str]            # the job's skill names that the candidate covers (used for counting)
    missing: list[str]            # the job's skill names the candidate lacks ("skills to add")
    score: float
    shown: list[str] = field(default_factory=list)   # the same matches in the RESUME's spelling, for "your ..."

    @property
    def yours(self) -> list[str]:
        """What to call the candidate's matching skills in text: their own spelling ("RAG", not "Rag")."""
        return self.shown or self.matched


def resume_names(matched: list[str], resume_skills: list[str]) -> list[str]:
    """Map each matched job skill to the resume skill that covers it, without repeats."""
    out: list[str] = []
    for m in matched:
        name = jobs.covering_skill(m, resume_skills) or m
        if name.lower() not in {o.lower() for o in out}:
            out.append(name)
    return out


class FlowState(TypedDict, total=False):
    resume_text: str
    profile: dict[str, Any]
    found: list[jobs.Job]
    candidates: list[Candidate]
    cards: list[dict[str, Any]]
    stats: dict[str, int]
    trace: dict[str, Any]                 # what the code corrected in the ranker's answer (for logs + dashboard)
    calls: Annotated[list[llm.CallRecord], operator.add]


# ---------------------------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------------------------
_PII = re.compile(r"@|\+?\d[\d\s().-]{7,}\d")     # an e-mail sign or a phone-number-like run


def _clean_list(items: list[str], limit: int, max_len: int = 60) -> list[str]:
    out: list[str] = []
    for item in items:
        s = re.sub(r"\s+", " ", str(item)).strip()[:max_len]
        if s and not _PII.search(s) and s.lower() not in (o.lower() for o in out):
            out.append(s)
        if len(out) >= limit:
            break
    return out


def sanitize_profile(p: ResumeProfile) -> dict[str, Any]:
    """Belt and braces: keep the stored profile free of contact details even if the model slipped."""
    return {
        "headline": _PII.sub("", p.headline).strip()[:120],
        "years_experience": max(0.0, min(float(p.years_experience), 50.0)),
        "experience_level": p.experience_level,
        "skills": _clean_list(p.skills, 25),
        "roles": _clean_list(p.roles, 5, 80),
        "education": _clean_list(p.education, 3, 100),
        "domains": _clean_list(p.domains, 5),
        "target_roles": _clean_list(p.target_roles, 3, 60),
        "search_keywords": _clean_list(p.search_keywords, 3, 40),
    }


def _level_fit(job: jobs.Job, years: float) -> float:
    """1.0 when the candidate's years sit inside the job's range, less the further outside they are."""
    if job.min_exp is None and job.max_exp is None:
        return 0.5                                     # job does not say: neutral
    low = job.min_exp if job.min_exp is not None else 0.0
    high = job.max_exp if job.max_exp is not None else low + 4   # open-ended "5+ yrs"
    if low <= years <= high:
        return 1.0
    gap = low - years if years < low else years - high
    return max(0.0, 1.0 - gap / 3)                     # 3 years off = no credit


# Unpaid / equity-only roles are dropped from the pool entirely, not merely demoted. A job seeker
# uploading a resume is not asking for one, and a scoring penalty is too soft: the LLM ranker often
# overrides it when the skill overlap looks strong.
_UNPAID = re.compile(r"\bunpaid\b|\bequity[\s-]?only\b|\bno[\s-]?salary\b", re.I)
# Full-time roles that advertise themselves as a "Trainee" or "Internship" are a step down for anyone
# with a year of professional experience, so they are demoted (but not dropped).
_TRAINEE = re.compile(r"\b(intern|internship|trainee|apprentice)\b", re.I)


def is_paid(job: jobs.Job) -> bool:
    """True if the job is NOT marked unpaid or equity-only in its title."""
    return not _UNPAID.search(job.title)


def _score(matched: list[str], skills: list[str], job: jobs.Job, years: float) -> float:
    """0..1 ordering score: skill overlap (70%) + seniority fit (30%), minus a penalty for roles that
    don't suit the candidate's level. It picks the 20 candidates the ranker sees and breaks ties; the
    ranker model makes the final top-5 call."""
    skill_part = (0.6 * (len(matched) / len(skills)) + 0.4 * min(len(matched), 5) / 5) if skills else 0.3
    score = 0.7 * skill_part + 0.3 * _level_fit(job, years)
    if years >= 1 and _TRAINEE.search(job.title):
        score -= 0.2                                   # someone with a year of experience is past internships
    return score


def _tidy_locations(locations: list[str]) -> list[str]:
    """Drop repeats such as "India" when "Hyderabad, India" is already listed."""
    out: list[str] = []
    for loc in locations:
        if any(loc != other and other.lower().endswith(loc.lower()) for other in locations):
            continue
        if loc not in out:
            out.append(loc)
    return out


def _job_line(c: Candidate) -> str:
    j = c.job
    parts = [f"[{j.id}] {j.title}" + (f" at {j.company}" if j.company else "")]
    parts.append("; ".join(_tidy_locations(j.locations)[:3]) or "location not listed")
    if j.mode:
        parts.append(j.mode)
    parts.append(f"experience: {j.experience or 'not listed'}")
    if j.skills:
        parts.append(f"skills: {', '.join(j.skills[:10])}")
        parts.append(f"matched: {', '.join(c.yours) or 'none'}")
        parts.append(f"missing: {', '.join(c.missing[:6]) or 'none'}")
    else:
        parts.append("skills: not listed")
    return prompts.defang(" | ".join(parts))


def profile_text(profile: dict[str, Any]) -> str:
    """The profile as compact text for the ranker and follow-up agents."""
    return prompts.defang("\n".join([
        f"Headline: {profile.get('headline', '')}",
        f"Experience: {profile.get('years_experience', 0):g} years ({profile.get('experience_level', '')})",
        f"Skills: {', '.join(profile.get('skills', [])[:20])}",
        f"Past roles: {', '.join(profile.get('roles', []))}",
        f"Education: {', '.join(profile.get('education', []))}",
        f"Domains: {', '.join(profile.get('domains', []))}",
        f"Target roles: {', '.join(profile.get('target_roles', []))}",
    ]))


# ---------------------------------------------------------------------------------------------
# Nodes
# ---------------------------------------------------------------------------------------------
def parse_node(state: FlowState) -> dict[str, Any]:
    """Agent 3: resume text -> structured skills profile."""
    result = llm.generate(
        "resume_parse",
        prompts.RESUME_PARSER_INPUT.format(resume=prompts.defang(state["resume_text"])),
        system=prompts.RESUME_PARSER_SYSTEM.format(today=date.today().isoformat()),
        schema=ResumeProfile, max_output_tokens=800, temperature=0.0,
    )
    parsed = result.parsed if isinstance(result.parsed, ResumeProfile) else ResumeProfile.model_validate_json(result.text)
    return {"profile": sanitize_profile(parsed), "calls": [result.record]}


def search_node(state: FlowState) -> dict[str, Any]:
    """Deterministic: one resume search + role keyword searches on the Alumnx Jobs portal (MCP)."""
    profile = state["profile"]
    keywords = _clean_list(profile["search_keywords"] + profile["target_roles"], jobs.MAX_KEYWORD_SEARCHES, 40)
    return {"found": jobs.search_jobs(state["resume_text"], keywords)}


def filter_node(state: FlowState) -> dict[str, Any]:
    """Deterministic: de-duplicate, drop wrong-level jobs, compute skill overlap, order the candidates."""
    profile = state["profile"]
    unique = jobs.dedupe(state["found"])
    paid = [j for j in unique if is_paid(j)]          # drop unpaid / equity-only roles entirely
    fits = [j for j in paid if jobs.experience_fits(j, profile["years_experience"])]
    pool = fits if len(fits) >= TOP_N else fits + [j for j in paid if j not in fits]   # never leave the user empty-handed
    candidates = []
    for j in pool:
        matched, missing = jobs.match_skills(profile["skills"], j.skills)
        candidates.append(Candidate(j, matched, missing, _score(matched, j.skills, j, profile["years_experience"]),
                                    resume_names(matched, profile["skills"])))
    candidates.sort(key=lambda c: -c.score)            # stable: ties keep the portal's own order
    return {
        "candidates": candidates[: jobs.MAX_CANDIDATES],
        "stats": {"found": len(state["found"]), "unique": len(unique), "paid": len(paid), "level_fit": len(fits)},
    }


def _why_sentence(c: Candidate, fit: str) -> str:
    """Compose the 'why it fits' sentence from REAL data: the matched and missing skill lists we
    computed, and the job's own level. No LLM call writes this, so no skill can be invented."""
    matched_top = c.yours[:3]
    missing_top = c.missing[:2]
    if not c.job.skills:                              # keyword-search result: the portal gave no skill list
        return "This role came up in a search for your profile; the portal doesn't list its required skills, so check the job page."
    if fit == "strong" and matched_top:
        return f"Your experience with {_join(matched_top)} matches this role's core requirements."
    if fit == "good" and matched_top:
        if missing_top:
            return (f"Your {_join(matched_top)} background fits this role; you'd pick up "
                    f"{_join(missing_top)} along the way.")
        return f"Your {_join(matched_top)} background fits this role."
    # fit == "stretch", OR any fit with no matched skills
    if matched_top and missing_top:
        return (f"A stretch role — your {_join(matched_top)} would transfer, and this would let you "
                f"add {_join(missing_top)}.")
    if matched_top:
        return f"A stretch role — your {_join(matched_top)} is relevant, and the rest would be new ground."
    if missing_top:
        return f"A stretch role — the stack ({_join(missing_top)}) is new to you, so it would be a step up."
    return "A stretch role — worth a look if it fits your interests."


def _join(items: list[str]) -> str:
    """'a, b and c' — a touch warmer than a plain comma list."""
    items = [i for i in items if i]
    if not items:
        return ""
    if len(items) == 1:
        return items[0]
    return ", ".join(items[:-1]) + " and " + items[-1]


_FIT_ORDER = {"stretch": 0, "good": 1, "strong": 2}


def _clamp_fit(pick_fit: str, matched: list[str], job_skills: list[str]) -> str:
    """The highest label the REAL skill overlap supports; the model's label can only lower it.

    strong  = at least 3 matched skills AND at least half of the job's skills
    good    = at least 2 matched skills, or at least 40% of the job's skills
    stretch = anything less
    A job with no skill list (keyword search) is capped at "good": we cannot prove more.
    """
    pick = pick_fit if pick_fit in _FIT_ORDER else "good"
    if not job_skills:
        ceiling = "good"
    else:
        overlap = len(matched) / len(job_skills)
        if len(matched) >= 3 and overlap >= 0.5:
            ceiling = "strong"
        elif len(matched) >= 2 or overlap >= 0.4:
            ceiling = "good"
        else:
            ceiling = "stretch"
    return pick if _FIT_ORDER[pick] <= _FIT_ORDER[ceiling] else ceiling


def rank_node(state: FlowState) -> dict[str, Any]:
    """Agent 4: picks the top 5 (job ids), the fit label, and the skills to add. The 'why it fits'
    sentence is written in CODE from the matched/missing data — no LLM text, no hallucination path.
    """
    candidates: list[Candidate] = state.get("candidates", [])
    trace: dict[str, Any] = {"ranker_picks": [], "dropped_unknown_ids": [], "skipped_for_variety": [],
                             "labels_lowered": [], "topped_up": 0, "ranker_failed": False}
    if not candidates:
        return {"cards": [], "trace": trace}
    by_id = {c.job.id: c for c in candidates}
    calls: list[llm.CallRecord] = []
    picks: list[JobPick] = []
    try:
        result = llm.generate(
            "job_ranker",
            prompts.JOB_RANKER_INPUT.format(
                profile=profile_text(state["profile"]), jobs="\n".join(_job_line(c) for c in candidates)),
            system=prompts.JOB_RANKER_SYSTEM, schema=RankerOutput, max_output_tokens=600, temperature=0.1,
        )
        calls.append(result.record)
        out = result.parsed if isinstance(result.parsed, RankerOutput) else RankerOutput.model_validate_json(result.text)
        picks = out.picks
        trace["ranker_picks"] = [p.job_id for p in picks]
    except llm.BudgetExceeded:
        raise
    except Exception as exc:  # noqa: BLE001 - if ranking fails we still return the code-ranked jobs
        log.warning("ranker failed (%s); using code ranking", exc)
        trace["ranker_failed"] = True

    cards: list[dict[str, Any]] = []
    used: set[str] = set()
    per_company: dict[str, int] = {}
    roles_seen: set[tuple[str, str]] = set()

    def diverse(c: Candidate) -> bool:
        """Variety rule, enforced in code (the model ignores it in the prompt): at most 2 jobs per
        company, and never the same title twice from one company."""
        company = (c.job.company or "").strip().lower()
        if not company:                               # keyword results carry no company: nothing to compare
            return True
        role = (company, re.sub(r"[^a-z0-9]+", " ", c.job.title.lower()).strip())
        if role in roles_seen or per_company.get(company, 0) >= 2:
            return False
        roles_seen.add(role)
        per_company[company] = per_company.get(company, 0) + 1
        return True

    for pick in picks:
        c = by_id.get(pick.job_id.strip().strip("[]"))
        if c is None:                                   # unknown id = hallucination: ignore it
            trace["dropped_unknown_ids"].append(pick.job_id[:20])
            continue
        if c.job.id in used:                            # the model picked the same job twice
            continue
        used.add(c.job.id)
        if not diverse(c):
            trace["skipped_for_variety"].append(f"{c.job.company}: {c.job.title[:40]}")
            continue
        if c.job.skills:
            # The job lists its skills: only its REAL gaps may be suggested. If you cover them all, none.
            allowed = {m.lower(): m for m in c.missing}
            add = [allowed[s.lower()] for s in pick.skills_to_add if s.lower() in allowed]
        else:
            # Keyword result with no skill list from the portal: the model's general suggestions.
            add = _clean_list(pick.skills_to_add, 3, 30)
        fit = _clamp_fit(pick.fit, c.matched, c.job.skills)
        if fit != pick.fit:
            trace["labels_lowered"].append(f"{c.job.title[:40]}: {pick.fit} -> {fit}")
        cards.append(_card(len(cards) + 1, c, fit, _why_sentence(c, fit), add or c.missing[:3]))
        if len(cards) >= TOP_N:
            break
    for c in candidates:                                # top up to 5 from the code ranking (same variety rule)
        if len(cards) >= TOP_N or c.job.id in used:
            continue
        used.add(c.job.id)
        if not diverse(c):
            continue
        fit = _clamp_fit("good", c.matched, c.job.skills)
        cards.append(_card(len(cards) + 1, c, fit, _why_sentence(c, fit), c.missing[:3]))
        trace["topped_up"] += 1
    return {"cards": cards, "calls": calls, "trace": trace}


def _card(rank: int, c: Candidate, fit: str, why: str, add: list[str]) -> dict[str, Any]:
    j = c.job
    return {
        "rank": rank, "id": j.id, "title": j.title[:120], "company": j.company, "mode": j.mode,
        "locations": _tidy_locations(j.locations)[:3], "experience": j.experience, "link": j.link, "fit": fit,
        "why_it_fits": re.sub(r"\s+", " ", why).strip()[:240], "skills_to_add": add[:3],
        "matched_skills": c.yours[:6],
    }


@lru_cache(maxsize=1)
def _graph():
    g = StateGraph(FlowState)
    g.add_node("parse", parse_node)
    g.add_node("search", search_node)
    g.add_node("filter", filter_node)
    g.add_node("rank", rank_node)
    g.add_edge(START, "parse")
    g.add_edge("parse", "search")
    g.add_edge("search", "filter")
    g.add_edge("filter", "rank")
    g.add_edge("rank", END)
    return g.compile()


# ---------------------------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------------------------
@dataclass
class ResumeResult:
    reply: str
    cards: list[dict[str, Any]] = field(default_factory=list)
    profile: dict[str, Any] | None = None
    stats: dict[str, int] = field(default_factory=dict)
    calls: list[llm.CallRecord] = field(default_factory=list)
    error: str | None = None
    trace: dict[str, Any] = field(default_factory=dict)   # code corrections to the ranker's answer


SUMMARY_SKILLS = 12     # how many detected skills the reply lists before "and N more"


def skills_summary(skills: list[str], cards: list[dict[str, Any]] | None = None) -> str:
    """The detected skills, chosen so that EVERY skill a job card names also appears here.
    (Showing only the first 6 hid skills like Python and React.js, so true explanations looked invented.)

    Skills used on the cards come first; the rest fill up to SUMMARY_SKILLS; resume order is kept.
    "Used" reuses the same whole-word matching as the job filter, so "Oracle SQL" covers a card's "SQL".
    """
    used_names = [m for c in (cards or []) for m in c.get("matched_skills", [])]
    used = [s for s in skills if used_names and jobs.match_skills([s], used_names)[0]]
    room = max(0, SUMMARY_SKILLS - len(used))
    chosen = set(used) | set([s for s in skills if s not in used][:room])
    shown = [s for s in skills if s in chosen]                     # keep the resume's own order
    extra = len(skills) - len(shown)
    text = ", ".join(shown)
    return f"{text} and {extra} more" if extra > 0 else text


def run_resume(resume_text: str) -> ResumeResult:
    """Analyse a resume and recommend jobs. Never raises: problems become a friendly reply."""
    try:
        out = _graph().invoke({"resume_text": resume_text, "calls": []})
    except llm.BudgetExceeded:
        return ResumeResult(reply=prompts.BUDGET_MESSAGE, error="budget")
    except jobs.JobsError as exc:
        log.error("jobs portal error: %s", exc)
        return ResumeResult(reply=JOBS_UNAVAILABLE_MESSAGE, error="jobs_unavailable")
    except llm.LLMError as exc:
        log.error("LLM error: %s", exc)
        return ResumeResult(reply=prompts.ERROR_MESSAGE, error="llm_error")
    except Exception:  # noqa: BLE001
        log.exception("unexpected resume-flow error")
        return ResumeResult(reply="Sorry, I couldn't analyse that resume. Please try again or use a different file.",
                            error="internal_error")

    profile, cards = out["profile"], out.get("cards", [])
    skills = skills_summary(profile["skills"], cards)
    years = profile["years_experience"]
    experience = "fresher" if years < 0.5 else f"{years:g} {'year' if years == 1 else 'years'} of experience"
    summary = f"I read your resume as: {profile['headline']} ({experience}). Skills I picked up: {skills}."
    if cards and all(c["fit"] == "stretch" for c in cards):
        # Be honest when nothing is a close match, instead of calling stretch roles "best-matching".
        reply = (f"Thanks for sharing your resume!\n{summary}\n\nI couldn't find a close match for your skills on "
                 f"Alumnx Jobs right now. Here are {len(cards)} stretch roles where some of your skills transfer:")
    elif cards:
        reply = f"Thanks for sharing your resume!\n{summary}\n\nHere are the {len(cards)} best-matching jobs on Alumnx Jobs:"
    else:
        reply = (f"Thanks for sharing your resume!\n{summary}\n\nI couldn't find matching openings on Alumnx Jobs right "
                 "now. Please try again later, or ask me about our programs and career advice.")
    return ResumeResult(reply=reply, cards=cards, profile=profile, stats=out.get("stats", {}), calls=out.get("calls", []),
                        trace=out.get("trace", {}))
