"""Knowledge Base cleaning + document-aware chunking.

Pure functions only: no network, no database, no cost. That makes this file easy to test
and easy to explain.

Why document-aware chunking (design doc section 6.2):
  * The KB is already written in named sections, and users ask by topic. So one heading
    ~ one chunk ~ one answer. Fixed-size splitting would cut a fact (a fee, a date) in half.
  * A section up to 300 tokens stays as ONE chunk. Longer sections are packed from whole
    blocks (paragraphs, bullets, table rows) into chunks of ~250 tokens, repeating up to 40
    tokens of overlap when a block is small enough. Blocks are never cut mid-fact.
  * Every chunk keeps its section path ("3. Our programs > 3.1 AI FDE Accelerator > ..."),
    which is embedded WITH the text and shown to the answer model.
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass

MAX_SECTION_TOKENS = 300   # a section up to this size is kept whole
TARGET_CHUNK_TOKENS = 250  # longer sections are packed into chunks of about this size
OVERLAP_TOKENS = 40        # tail of the previous chunk repeated at the start of the next

PREAMBLE_TITLE = "Alumnx AI Labs overview"  # text before the first heading (title + contact line)


def estimate_tokens(text: str) -> int:
    """Rough token count (~4 characters per token). Good enough for sizing chunks."""
    return max(1, round(len(text) / 4))


# =============================================================================================
# 1) CLEANING: Google-Docs Markdown export -> clean readable Markdown
# =============================================================================================
_PUNCT_ESCAPE = re.compile(r"\\([!-/:-@\[-`{-~])")      # markdown escapes like \. \+ \& \#
_SEPARATOR_CELL = re.compile(r"^:?-{3,}:?$")              # the |:----|:----| line under a table header
_PIPE_PLACEHOLDER = "\x00"


def _split_row(line: str) -> list[str]:
    """Split one markdown table row into cells (an escaped \\| inside a cell is not a separator)."""
    line = line.replace("\\|", _PIPE_PLACEHOLDER).strip()
    if line.startswith("|"):
        line = line[1:]
    if line.endswith("|"):
        line = line[:-1]
    return [c.replace(_PIPE_PLACEHOLDER, "|").strip() for c in line.split("|")]


def _is_separator(row: list[str]) -> bool:
    cells = [c for c in row if c]
    return bool(cells) and all(_SEPARATOR_CELL.match(c) for c in cells)


def _render_table(rows: list[list[str]]) -> list[str]:
    """Turn table rows into plain sentences-per-row, so each fact stays in one readable line."""
    ncols = max(len(r) for r in rows)
    if len(rows) == 1:                       # banner / highlight strip: just the cells side by side
        return [" · ".join(c for c in rows[0] if c)]
    if ncols == 1:                           # callout box
        return [r[0] for r in rows if r and r[0]]
    if ncols == 2:                           # label: value list (e.g. Contact, What we do)
        out = []
        for r in rows:
            key, value = (r + ["", ""])[:2]
            out.append(f"{key}: {value}" if key and value else (key or value))
        return [o for o in out if o]
    header, body = rows[0], rows[1:]         # 3+ columns: first row names the columns
    out = []
    for r in body:
        r = r + [""] * (ncols - len(r))
        if not header[0]:                    # first header cell empty => first column labels the row
            parts = [f"{header[i]}: {r[i]}" for i in range(1, ncols) if r[i]]
            out.append(f"{r[0]} - " + "; ".join(parts))
        else:
            out.append("; ".join(f"{header[i]}: {r[i]}" for i in range(ncols) if r[i]))
    return out


def _convert_tables(lines: list[str]) -> list[str]:
    out: list[str] = []
    i = 0
    while i < len(lines):
        if lines[i].lstrip().startswith("|"):
            block = []
            while i < len(lines) and lines[i].lstrip().startswith("|"):
                block.append(lines[i])
                i += 1
            rows = [_split_row(line) for line in block]
            rows = [r for r in rows if any(r) and not _is_separator(r)]
            if rows:
                out.append("")
                out.extend(_render_table(rows))
                out.append("")
        else:
            out.append(lines[i])
            i += 1
    return out


def clean_markdown(raw: str) -> str:
    """Google-Docs Markdown export -> clean Markdown with headings kept and tables turned into lines."""
    text = raw.replace("\r\n", "\n").replace("\xa0", " ").replace("\ufeff", "")

    # Drop images and the (huge) base64 image definitions at the end of the export.
    lines = [
        ln for ln in text.split("\n")
        if not re.match(r"^\[image\d+\]:", ln)
        and not re.match(r"^!\[[^\]]*\]\s*[\[(][^\])]*[\])]\s*$", ln)
    ]
    lines = _convert_tables(lines)
    text = "\n".join(lines)

    text = re.sub(r"<br\s*/?>", " ", text, flags=re.I)
    text = re.sub(r"<[^>]+>", "", text)                                 # any other HTML tag
    text = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", r"\1 (\2)", text)          # [text](url) -> text (url)
    text = re.sub(r"(?m)^(\s*)\*\s+", r"\1- ", text)                    # '* item' bullets -> '- item'
    text = text.replace("**", "")                                       # bold
    text = re.sub(r"(?<![\w*])\*(?=\S)(.+?)(?<=\S)\*(?![\w*])", r"\1", text)  # *italic*
    text = _PUNCT_ESCAPE.sub(r"\1", text)                               # remove backslash escapes

    # Per-line tidy: collapse runs of spaces, trim.
    lines = [re.sub(r"[ \t]+", " ", ln).strip() for ln in text.split("\n")]

    # Remove the table-of-contents lines before the first heading ("1 About ...", "Inside this document").
    first_heading = next((i for i, ln in enumerate(lines) if re.match(r"^#{1,3}\s", ln)), len(lines))
    lines = [
        ln for i, ln in enumerate(lines)
        if not (i < first_heading and (re.match(r"^\d+\s+\S", ln) or ln.lower() == "inside this document"))
    ]

    cleaned = re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()
    return cleaned + "\n"


# =============================================================================================
# 2) CHUNKING
# =============================================================================================
_HEADING = re.compile(r"^(#{1,3})\s+(.+?)\s*$")


@dataclass(frozen=True)
class Chunk:
    position: int          # order in the document
    key: str               # human-readable id, e.g. "012-the-two-plans"
    section_path: str      # "3. Our programs and curriculum > 3.1 AI FDE Accelerator > The two plans"
    heading: str           # the last part of the path
    content: str           # the text of the chunk
    token_count: int
    content_hash: str      # changes only when the text or its section changes (drives cheap re-ingest)
    is_fallback: bool      # About + Contact chunks, used when a question matches nothing well

    @property
    def embed_text(self) -> str:
        """What we embed AND what the answer model sees: section path + text."""
        return f"{self.section_path}\n\n{self.content}"


@dataclass
class _Section:
    path: list[str]
    lines: list[str]


def _split_sections(clean: str) -> list[_Section]:
    """Cut the document at every H1/H2/H3 heading; each piece remembers its heading path."""
    sections: list[_Section] = []
    stack: list[str] = []
    current = _Section([PREAMBLE_TITLE], [])
    for line in clean.split("\n"):
        m = _HEADING.match(line)
        if m:
            sections.append(current)
            level, title = len(m.group(1)), m.group(2)
            stack = stack[: level - 1] + [title]
            current = _Section(list(stack), [])
        else:
            current.lines.append(line)
    sections.append(current)
    return [s for s in sections if any(ln.strip() for ln in s.lines)]


def _blocks(lines: list[str]) -> list[str]:
    """One block per non-empty line (paragraph, bullet or table row). A quote joins the line above it."""
    blocks: list[str] = []
    for line in lines:
        s = line.strip()
        if not s:
            continue
        if s[0] in "“\"" and blocks:      # alumni stories: the name line and the quote stay together
            blocks[-1] += "\n" + s
        else:
            blocks.append(s)
    return blocks


def _pack(blocks: list[str]) -> list[list[str]]:
    """Greedily pack whole blocks into ~TARGET_CHUNK_TOKENS chunks, with a small overlap."""
    units: list[str] = []
    for b in blocks:
        if estimate_tokens(b) > TARGET_CHUNK_TOKENS:      # a single huge block: split by sentence
            units.extend(re.split(r"(?<=[.!?])\s+", b))
        else:
            units.append(b)

    groups: list[list[str]] = []
    current: list[str] = []
    current_tokens = 0
    for unit in units:
        t = estimate_tokens(unit)
        if current and current_tokens + t > TARGET_CHUNK_TOKENS:
            groups.append(current)
            carry: list[str] = []                           # repeat the tail if it is small enough
            carried = 0
            for prev in reversed(current):
                pt = estimate_tokens(prev)
                if carried + pt > OVERLAP_TOKENS:
                    break
                carry.insert(0, prev)
                carried += pt
            current, current_tokens = carry, carried
        current.append(unit)
        current_tokens += t
    if current:
        groups.append(current)
    return groups


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:60]


def chunk_document(clean_text: str) -> list[Chunk]:
    """Clean Markdown -> list of Chunk, in document order."""
    chunks: list[Chunk] = []
    for section in _split_sections(clean_text):
        blocks = _blocks(section.lines)
        if not blocks:
            continue
        total = sum(estimate_tokens(b) for b in blocks)
        groups = [blocks] if total <= MAX_SECTION_TOKENS else _pack(blocks)

        path = " > ".join(section.path)
        is_fallback = section.path[0] == PREAMBLE_TITLE or (
            section.path[0].startswith("1.")
            and (len(section.path) == 1 or section.path[-1].lower() == "contact")
        )
        for n, group in enumerate(groups, 1):
            content = "\n".join(group)
            suffix = f"-p{n}" if len(groups) > 1 else ""
            chunks.append(
                Chunk(
                    position=len(chunks) + 1,
                    key=f"{len(chunks) + 1:03d}-{_slug(section.path[-1])}{suffix}",
                    section_path=path,
                    heading=section.path[-1],
                    content=content,
                    token_count=estimate_tokens(f"{path}\n\n{content}"),
                    content_hash=hashlib.sha256(f"{path}\n{content}".encode("utf-8")).hexdigest(),
                    is_fallback=is_fallback,
                )
            )
    return chunks
