"""Build the searchable Knowledge Base: clean text -> chunks -> embeddings -> pgvector.

Run from the project root:
    python ingest.py --dry-run     # show the chunks only: NO database, NO API call, NO cost
    python ingest.py               # embed + store (only chunks that are new or changed)

Safe to re-run. Each chunk has a content hash, so an unchanged chunk is never embedded twice
(that keeps the Rs 50 credit safe), and chunks that disappeared from the document are removed.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from chunker import MAX_SECTION_TOKENS, Chunk, chunk_document

KB_PATH = Path(__file__).resolve().parent / "knowledge_base.md"


def _print_chunks(chunks: list[Chunk]) -> None:
    print(f"\n{'#':>3} {'tok':>4}  {'section path':<68} first words")
    print("-" * 130)
    for c in chunks:
        flag = "*" if c.is_fallback else " "
        first = c.content.replace("\n", " ")[:55]
        print(f"{c.position:>3} {c.token_count:>4}{flag} {c.section_path[:67]:<68} {first}")
    sizes = [c.token_count for c in chunks]
    print("-" * 130)
    print(f"{len(chunks)} chunks | tokens min/avg/max = {min(sizes)}/{sum(sizes) // len(sizes)}/{max(sizes)} "
          f"| total ~{sum(sizes):,} tokens | * = fallback (About/Contact)")
    big = [c for c in chunks if c.token_count > MAX_SECTION_TOKENS + 40]
    tiny = [c for c in chunks if c.token_count < 25]
    if big:
        print("WARNING larger than expected:", [c.key for c in big])
    if tiny:
        print("note, very small chunks (fine for one-line facts):", [c.key for c in tiny])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--file", default=str(KB_PATH), help="clean Markdown Knowledge Base")
    parser.add_argument("--dry-run", action="store_true", help="only print the chunks")
    args = parser.parse_args()

    path = Path(args.file)
    if not path.exists():
        print(f"Knowledge Base file not found: {path}")
        return 2
    chunks = chunk_document(path.read_text(encoding="utf-8"))
    if not chunks:
        print("No chunks produced - is the file empty?")
        return 2
    _print_chunks(chunks)
    if args.dry_run:
        print("\nDry run only: nothing was embedded or stored.")
        return 0

    # Imported here so --dry-run works without any database or API settings.
    import db
    import llm
    from sqlalchemy import delete, select

    db.init_db()
    spent_before = db.connect_llm_logging()

    with db.session_scope() as session:
        existing = {row.content_hash: row for row in session.scalars(select(db.KBChunk))}
        new_hashes = {c.content_hash for c in chunks}
        to_embed = [c for c in chunks if c.content_hash not in existing]
        stale = [h for h in existing if h not in new_hashes]

        if to_embed:
            print(f"\nEmbedding {len(to_embed)} new/changed chunk(s) ...")
            result = llm.embed([c.embed_text for c in to_embed], step="embed_chunks", task_type="RETRIEVAL_DOCUMENT")
            for chunk, vector in zip(to_embed, result.vectors):
                session.add(db.KBChunk(
                    position=chunk.position, chunk_key=chunk.key, section_path=chunk.section_path,
                    heading=chunk.heading, content=chunk.content, token_count=chunk.token_count,
                    content_hash=chunk.content_hash, is_fallback=chunk.is_fallback, embedding=vector,
                ))
        # Unchanged chunks keep their embedding; only refresh their order/label.
        for c in chunks:
            row = existing.get(c.content_hash)
            if row is not None:
                row.position, row.chunk_key = c.position, c.key
        if stale:
            session.execute(delete(db.KBChunk).where(db.KBChunk.content_hash.in_(stale)))

    spent_after = db.total_spend_inr()
    print(f"\nDone. embedded={len(to_embed)} kept={len(chunks) - len(to_embed)} removed={len(stale)}")
    print(f"Embedding cost this run: Rs {spent_after - spent_before:.5f}  (total logged spend: Rs {spent_after:.5f})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
