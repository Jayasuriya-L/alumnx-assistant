"""Resume file -> plain text, safely.

Privacy (security rule #5): the uploaded file is read into memory, turned into text, and
dropped. It is NEVER written to disk, so there is nothing to delete or leak afterwards. The
text itself is not stored either: only the derived skills profile is saved (see resume_flow.py).

Every input is validated: file type (name AND content), size, page count, and text length.
"""
from __future__ import annotations

import io
import re
from pathlib import Path

MAX_BYTES = 5 * 1024 * 1024     # 5 MB
MAX_PAGES = 10                  # a resume longer than this is not read past page 10
MAX_CHARS = 12_000              # about 3,000 tokens: plenty for a resume, bounded cost
MIN_CHARS = 150                 # less than this = a scan/image or an empty file


class ResumeError(ValueError):
    """A problem with the uploaded file. The message is safe and friendly to show the user."""


def _clean(text: str) -> str:
    text = text.replace("\x00", "")
    text = re.sub(r"[\x01-\x08\x0b\x0c\x0e-\x1f]", " ", text)      # control characters
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _pdf_text(data: bytes) -> str:
    from pypdf import PdfReader
    reader = PdfReader(io.BytesIO(data))
    if reader.is_encrypted:
        try:
            if not reader.decrypt(""):                               # many PDFs are "encrypted" with an empty password
                raise ResumeError("That PDF is password-protected. Please upload an unlocked copy.")
        except ResumeError:
            raise
        except Exception as exc:  # noqa: BLE001
            raise ResumeError("That PDF is password-protected. Please upload an unlocked copy.") from exc
    parts = []
    for page in reader.pages[:MAX_PAGES]:
        parts.append(page.extract_text() or "")
        if sum(len(p) for p in parts) > MAX_CHARS * 2:               # enough already; stop early
            break
    return "\n".join(parts)


def _docx_text(data: bytes) -> str:
    import docx
    document = docx.Document(io.BytesIO(data))
    parts = [p.text for p in document.paragraphs]
    for table in document.tables:                                    # many resumes use tables for layout
        for row in table.rows:
            parts.append(" | ".join(cell.text.strip() for cell in row.cells))
    return "\n".join(parts)


def extract_text(filename: str, data: bytes) -> str:
    """Validate and read a resume. Raises ResumeError with a user-friendly message on any problem."""
    ext = Path(filename or "").suffix.lower()
    if ext == ".doc":
        raise ResumeError("Old .doc files aren't supported. Please save it as .docx or PDF and try again.")
    if ext not in (".pdf", ".docx"):
        raise ResumeError("Please upload a PDF or Word (.docx) file.")
    if not data:
        raise ResumeError("That file is empty.")
    if len(data) > MAX_BYTES:
        raise ResumeError("That file is larger than 5 MB. Please upload a smaller one.")
    # Check the file's real content, not just its name.
    if ext == ".pdf" and not data.startswith(b"%PDF-"):
        raise ResumeError("That doesn't look like a valid PDF file.")
    if ext == ".docx" and not data.startswith(b"PK"):
        raise ResumeError("That doesn't look like a valid Word (.docx) file.")

    try:
        raw = _pdf_text(data) if ext == ".pdf" else _docx_text(data)
    except ResumeError:
        raise
    except Exception as exc:  # noqa: BLE001 - damaged files, parser errors, zip bombs, etc.
        raise ResumeError("I couldn't read that file. It may be damaged. Please try another copy.") from exc

    text = _clean(raw)
    if len(text) < MIN_CHARS:
        raise ResumeError(
            "I couldn't find enough readable text in that file. If it's a scan or an image, "
            "please upload a text-based PDF or a Word file."
        )
    return text[:MAX_CHARS]
