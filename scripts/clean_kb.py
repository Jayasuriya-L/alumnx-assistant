"""Turn a raw Google-Docs Markdown export of the Knowledge Base into clean knowledge_base.md.

Usage (from the project root):
    python scripts/clean_kb.py <raw_export.md> [output.md]      # default output: knowledge_base.md

Re-run this whenever Alumnx edits the source document, then run `python ingest.py`.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from chunker import clean_markdown  # noqa: E402


def main() -> int:
    if len(sys.argv) < 2:
        print(__doc__)
        return 2
    raw_path = Path(sys.argv[1])
    out_path = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(__file__).resolve().parents[1] / "knowledge_base.md"
    raw = raw_path.read_text(encoding="utf-8")
    cleaned = clean_markdown(raw)
    out_path.write_text(cleaned, encoding="utf-8")
    print(f"raw: {len(raw):,} chars  ->  clean: {len(cleaned):,} chars  ->  {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
