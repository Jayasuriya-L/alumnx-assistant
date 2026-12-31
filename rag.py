"""Retrieval (the "R" in RAG): a question in, the Knowledge Base passages the answer model may use out.

Plain code, not an agent: fixed cost, no surprises.
  1. Embed the question (one tiny embedding call).
  2. Take the 4 closest chunks by cosine similarity in pgvector.
  3. If even the best one is a weak match, fall back to the About + Contact chunks (safe, true
     facts) and keep the single best match too, so a borderline-but-real question is not lost.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from sqlalchemy import select

import db
import llm

TOP_K = 4

# Every question is about Alumnx, so the company name adds nothing to a search, and it actively hurts:
# the general "About Alumnx AI Labs" sections mention the name in every line, so a query containing it
# matches them best and pushes out the real answer. Measured on 12 questions across the Knowledge Base:
# the answer passage was in the top 4 for 9 of 12 with the name, 12 of 12 without it.
# The name as a word, never inside an e-mail or web address (support@alumnx.com, alumnx.com/jobs stay intact).
_BRAND = re.compile(r"(?<![@/.\w])alumnx(?:\s+ai\s+labs?)?(?:'s)?(?![\w@]|\.[a-z])", re.I)
_DANGLING = re.compile(r"(?:\s+(?:of|at|for|from|by|in|with|about|the))+\s*$", re.I)   # "...Standard plan at"
_FILLER = frozenset("what is are was who whom which where when how do does can tell me about the a an your our "
                    "please give show explain".split())


def search_query(query: str) -> str:
    """The text actually searched: the query without the company name. A question ABOUT the company
    ("What is Alumnx AI Labs?", "Who founded Alumnx?") keeps the name, since nothing else would be left."""
    stripped = re.sub(r"\s+", " ", _BRAND.sub("", query)).strip(" ?.,!")
    stripped = _DANGLING.sub("", stripped).strip(" ?.,!")
    meaningful = [w for w in re.findall(r"[a-z0-9₹]+", stripped.lower()) if w not in _FILLER]
    return stripped if len(meaningful) >= 2 else query


# Below this best-match score the question is treated as "not really about the KB".
# Design doc said 0.55. Our measurements: real questions scored >= 0.64, off-topic ones <= 0.56,
# so 0.60 separates them with a margin. Re-tune on the 30-question evaluation set.
SIMILARITY_THRESHOLD = 0.60


@dataclass
class Passage:
    position: int
    section_path: str
    content: str
    similarity: float | None      # None for fallback passages that were not matched by similarity
    kind: str                     # "match" or "fallback"


@dataclass
class Retrieval:
    passages: list[Passage]
    top_similarity: float
    used_fallback: bool
    records: list[llm.CallRecord] = field(default_factory=list)
    query: str = ""               # the text that was actually embedded and searched (for logs and debugging)

    def context(self) -> str:
        """The text sent to the answer model: each passage labelled with its section title."""
        return "\n\n".join(
            f"[Passage {i} | Section: {p.section_path}]\n{p.content}" for i, p in enumerate(self.passages, 1)
        )

    def sources(self) -> list[dict[str, Any]]:
        """Compact, JSON-friendly list stored with the reply (used for transparency and the eval)."""
        return [
            {"position": p.position, "section": p.section_path, "similarity": p.similarity, "kind": p.kind}
            for p in self.passages
        ]


def retrieve(query: str, *, top_k: int = TOP_K, threshold: float = SIMILARITY_THRESHOLD) -> Retrieval:
    """Find the passages for `query`."""
    searched = search_query(query)
    embedded = llm.embed([searched], step="embed_query", task_type="RETRIEVAL_QUERY")
    vector = embedded.vectors[0]

    with db.session_scope() as session:
        distance = db.KBChunk.embedding.cosine_distance(vector)
        cols = (db.KBChunk.position, db.KBChunk.section_path, db.KBChunk.content)
        top = session.execute(
            select(*cols, (1 - distance).label("similarity")).order_by(distance).limit(top_k)
        ).all()
        if not top:
            # Knowledge Base not ingested yet: no passages, so the answer step will refuse honestly.
            return Retrieval([], 0.0, True, embedded.records, searched)

        best = float(top[0].similarity)
        if best >= threshold:
            passages = [Passage(r.position, r.section_path, r.content, float(r.similarity), "match") for r in top]
            return Retrieval(passages, best, False, embedded.records, searched)

        # Weak match: best single match first, then the About + Contact chunks.
        fallback = session.execute(
            select(*cols).where(db.KBChunk.is_fallback.is_(True)).order_by(db.KBChunk.position)
        ).all()
        passages = [Passage(top[0].position, top[0].section_path, top[0].content, best, "match")]
        passages += [
            Passage(r.position, r.section_path, r.content, None, "fallback")
            for r in fallback if r.position != top[0].position
        ]
        return Retrieval(passages, best, True, embedded.records, searched)
