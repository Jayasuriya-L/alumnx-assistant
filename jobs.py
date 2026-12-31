"""Alumnx Jobs portal (MCP): search, parse, de-duplicate, filter and skill-match.

All plain code, no LLM: fixed cost, easy to test. (The LLM only ranks and explains, in agent 4.)

Security rule #4: the agent may call ONLY the two search tools. The allow-list below is enforced
in the one function that talks to the server, so `post_job` cannot be called even by mistake.
"""
from __future__ import annotations

import asyncio
import logging
import re
from dataclasses import dataclass, field
from urllib.parse import urlparse

from mcp import Client

from config import get_settings

log = logging.getLogger("alumnx.jobs")

ALLOWED_TOOLS = frozenset({"search_jobs_by_resume", "search_jobs_by_keyword"})
MCP_TIMEOUT_S = 60
RESUME_SEARCH_TOP_N = 20
KEYWORD_SEARCH_TOP_N = 8
MAX_KEYWORD_SEARCHES = 3
MAX_CANDIDATES = 20          # how many jobs the ranker gets to see


class JobsError(RuntimeError):
    """The jobs portal could not be reached or returned an error."""


@dataclass
class Job:
    id: str                              # last part of the apply link, e.g. "c9d276a8"
    title: str
    link: str
    company: str | None = None
    mode: str | None = None              # remote | hybrid | office (keyword search only)
    locations: list[str] = field(default_factory=list)
    experience: str = ""                 # as shown by the portal, e.g. "3-7 yrs", "Fresher"
    min_exp: float | None = None
    max_exp: float | None = None
    skills: list[str] = field(default_factory=list)   # required skills (resume search only)
    source: str = "resume"               # "resume" or "keyword"


# ---------------------------------------------------------------------------------------------
# Talking to the portal (async MCP client, run from normal sync code)
# ---------------------------------------------------------------------------------------------
async def _call(client: Client, tool: str, args: dict) -> str:
    if tool not in ALLOWED_TOOLS:                      # hard allow-list (never post_job)
        raise PermissionError(f"Tool '{tool}' is not allowed.")
    result = await client.call_tool(tool, args)
    if getattr(result, "is_error", False):
        raise JobsError(f"{tool} returned an error")
    return "\n".join(b.text for b in result.content if getattr(b, "type", "") == "text")


async def _search(resume_text: str, keywords: list[str]) -> list[Job]:
    url = get_settings().jobs_mcp_url
    if not url:
        raise JobsError("JOBS_MCP_URL is not configured.")
    jobs: list[Job] = []
    ok_calls = 0
    async with Client(url, read_timeout_seconds=MCP_TIMEOUT_S) as client:
        try:
            text = await _call(client, "search_jobs_by_resume",
                               {"resumeText": resume_text, "topN": RESUME_SEARCH_TOP_N})
            jobs += parse_jobs(text, source="resume")
            ok_calls += 1
        except Exception as exc:  # noqa: BLE001 - keep going: keyword searches may still work
            log.warning("resume search failed: %s", type(exc).__name__)
        for kw in keywords[:MAX_KEYWORD_SEARCHES]:
            try:
                text = await _call(client, "search_jobs_by_keyword", {"keyword": kw, "topN": KEYWORD_SEARCH_TOP_N})
                jobs += parse_jobs(text, source="keyword")
                ok_calls += 1
            except Exception as exc:  # noqa: BLE001
                log.warning("keyword search failed: %s", type(exc).__name__)
    if ok_calls == 0:
        raise JobsError("The jobs portal could not be searched.")
    return jobs


def search_jobs(resume_text: str, keywords: list[str]) -> list[Job]:
    """One resume search + up to 3 keyword searches. Returns every job found (not yet de-duplicated)."""
    url = get_settings().jobs_mcp_url or ""
    try:
        return asyncio.run(asyncio.wait_for(_search(resume_text, keywords), timeout=MCP_TIMEOUT_S + 15))
    except JobsError:
        raise
    except Exception as exc:  # noqa: BLE001
        # Never leak the personal MCP link into logs or replies.
        raise JobsError(str(exc).replace(url, "<MCP_URL>")[:200] or type(exc).__name__) from exc


# ---------------------------------------------------------------------------------------------
# Parsing the portal's text format
# ---------------------------------------------------------------------------------------------
# The two tools return slightly different text:
#   resume search : "1. **Title** at Company" / "Experience: 0-3 yrs | Location: A | B | Skills: x, y" / "Apply: <url>"
#   keyword search: "1. **Title**"            / "Mode: hybrid | Location: A | B | Experience: 3-7 yrs" / "Apply: <url>"
_ENTRY = re.compile(r"^\s*\d+\.\s+\*\*(?P<title>.+?)\*\*(?:\s+at\s+(?P<company>.+?))?\s*$")
_APPLY = re.compile(r"^\s*Apply:\s*(?P<url>\S+)\s*$")
_KEYS = ("Mode", "Experience", "Location", "Skills")


def parse_experience(label: str) -> tuple[float | None, float | None]:
    """'Fresher' -> (0,1) | '3-7 yrs' -> (3,7) | '12+ yrs' -> (12,None) | '2 yrs' -> (2,2)."""
    s = label.lower()
    if "fresher" in s:
        return 0.0, 1.0
    if m := re.search(r"(\d+(?:\.\d+)?)\s*-\s*(\d+(?:\.\d+)?)", s):
        return float(m.group(1)), float(m.group(2))
    if m := re.search(r"(\d+(?:\.\d+)?)\s*\+", s):
        return float(m.group(1)), None
    if m := re.search(r"(\d+(?:\.\d+)?)", s):
        return float(m.group(1)), float(m.group(1))
    return None, None


def _safe_link(url: str) -> str | None:
    """Only real https links on alumnx.com are accepted (stops javascript: or look-alike links)."""
    try:
        p = urlparse(url)
    except ValueError:
        return None
    host = (p.hostname or "").lower()
    if p.scheme == "https" and (host == "alumnx.com" or host.endswith(".alumnx.com")):
        return url
    return None


safe_link = _safe_link           # public name: the API re-checks every card link before saving it


def parse_jobs(text: str, source: str) -> list[Job]:
    """Turn the portal's numbered text list into Job objects. Unrecognised entries are skipped."""
    jobs: list[Job] = []
    current: dict | None = None

    def finish() -> None:
        nonlocal current
        if current and current.get("link"):
            link = _safe_link(current["link"])
            if link:
                min_e, max_e = parse_experience(current.get("experience", ""))
                locations = list(dict.fromkeys(current.get("locations", [])))   # de-dupe, keep order
                jobs.append(Job(
                    id=link.rstrip("/").rsplit("/", 1)[-1], title=current["title"].strip(), link=link,
                    company=(current.get("company") or None), mode=current.get("mode"), locations=locations,
                    experience=current.get("experience", ""), min_exp=min_e, max_exp=max_e,
                    skills=current.get("skills", []), source=source,
                ))
        current = None

    for line in text.splitlines():
        if m := _ENTRY.match(line):
            finish()
            current = {"title": m.group("title"), "company": (m.group("company") or "").strip()}
        elif current is None:
            continue
        elif m := _APPLY.match(line):
            current["link"] = m.group("url")
        elif any(f"{k}:" in line for k in _KEYS):
            key = None
            for token in (t.strip() for t in line.strip().split(" | ")):
                head = next((k for k in _KEYS if token.startswith(f"{k}:")), None)
                if head:
                    key, value = head, token[len(head) + 1:].strip()
                else:
                    value = token                       # continuation, e.g. a 2nd location after "Location: A |"
                if key == "Mode":
                    current["mode"] = value
                elif key == "Experience":
                    current["experience"] = value
                elif key == "Location" and value:
                    current.setdefault("locations", []).append(value)
                elif key == "Skills":
                    current["skills"] = [s.strip() for s in value.split(",") if s.strip()]
    finish()
    return jobs


# ---------------------------------------------------------------------------------------------
# De-duplicate, filter, skill-match
# ---------------------------------------------------------------------------------------------
def dedupe(jobs: list[Job]) -> list[Job]:
    """One entry per job link. If a job appears in both searches, keep the richer resume-search version."""
    best: dict[str, Job] = {}
    for job in jobs:
        old = best.get(job.id)
        if old is None or (job.source == "resume" and old.source != "resume"):
            best[job.id] = job
    return list(best.values())


_JUNIOR_TITLE = re.compile(r"\b(intern|internship|trainee|co-op|apprentice)\b", re.I)


def experience_fits(job: Job, years: float | None) -> bool:
    """Is the job's level reasonable for a candidate with `years` of experience?

    Too senior: the job asks for more than 2 years beyond the candidate.
    Too junior: the job tops out well below the candidate, or is an internship for someone with 2+ years.
    Unknown years or unknown job experience: keep the job.
    """
    if years is None:
        return True
    if job.min_exp is not None and job.min_exp > years + 2:
        return False
    if job.max_exp is not None and job.max_exp + 2 < years:
        return False
    if years >= 2 and _JUNIOR_TITLE.search(job.title):
        return False
    return True


_ALIASES = {
    "llms": "llm", "genai": "generative ai", "gen ai": "generative ai", "ml": "machine learning",
    "dl": "deep learning", "js": "javascript", "ts": "typescript", "postgres": "postgresql",
    "k8s": "kubernetes", "nlp": "natural language processing", "ai ml": "machine learning",
}


def _words(skill: str) -> frozenset[str]:
    """Normalise a skill into a set of words so 'LLM APIs', 'LLMs' and 'llm' can be compared."""
    s = re.sub(r"[^a-z0-9+#. ]+", " ", skill.lower()).strip()
    s = _ALIASES.get(s, s)
    out = set()
    for w in s.split():
        w = _ALIASES.get(w, w)
        for part in w.split():
            out.add(part[:-1] if len(part) > 3 and part.endswith("s") else part)
    return frozenset(out)


# Umbrella skills a job may list, and the concrete skills that prove a candidate already has them.
# Without this, an engineer with OpenAI + LangChain was told to "pick up Generative AI", and one with
# OpenCV + YOLOv8 to "pick up Computer Vision". Kept short and obvious to any recruiter. Only an EXACT
# umbrella counts ("Machine Learning Research" is not covered by PyTorch). Members match as word
# prefixes, so "yolo" covers "YOLOv8" and "llm" covers "LLMs".
_FAMILIES_RAW = {
    "generative ai": ("llm", "openai", "gpt", "rag", "langchain", "langgraph", "llamaindex", "prompt", "gemini"),
    "computer vision": ("opencv", "yolo", "mediapipe", "cnn", "detectron"),
    "machine learning": ("scikit", "sklearn", "pytorch", "tensorflow", "keras", "xgboost"),
    "deep learning": ("pytorch", "tensorflow", "keras"),
    "natural language processing": ("spacy", "nltk", "transformer", "hugging", "bert", "llm"),
    "llm": ("openai", "gpt", "gemini", "claude", "llama"),
    "cloud": ("aws", "azure", "gcp"),
}
_FAMILIES = {_words(k): v for k, v in _FAMILIES_RAW.items()}


def _family_hit(job_words: frozenset[str], candidate: frozenset[str]) -> bool:
    """Does this one candidate skill prove the job's umbrella skill?"""
    members = _FAMILIES.get(job_words)
    return bool(members) and any(word.startswith(m) for word in candidate for m in members)


def covering_skill(job_skill: str, candidate_skills: list[str]) -> str | None:
    """The candidate's own skill (resume spelling) that covers this job skill, or None.
    A direct match wins over an umbrella match ("LLMs" before "OpenAI" for a job asking for LLMs)."""
    w = _words(job_skill)
    if not w:
        return None
    pairs = [(s, _words(s)) for s in candidate_skills if s.strip()]
    for s, c in pairs:
        if c and (w <= c or c <= w):
            return s
    for s, c in pairs:
        if _family_hit(w, c):
            return s
    return None


def match_skills(candidate_skills: list[str], job_skills: list[str]) -> tuple[list[str], list[str]]:
    """Split a job's required skills into (matched, missing) against the candidate's skills.

    A job skill counts as matched when its words are all contained in one candidate skill's words, or vice versa
    ("LLM APIs" matches "LLM"; "java" does NOT match "javascript"), or when it is an umbrella skill that one of
    the candidate's concrete skills proves ("Generative AI" is covered by "OpenAI").
    """
    matched, missing = [], []
    for skill in job_skills:
        (matched if covering_skill(skill, candidate_skills) else missing).append(skill)
    return matched, missing
