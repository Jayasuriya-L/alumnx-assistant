"""Proxy smoke test: proves the Alumnx Gemini proxy works BEFORE we build on it.

Budget-safe: ONE ~10-token generate call and ONE short embedding (well under Rs 0.01).
Run from the project root:   python scripts/smoke_test.py

What it answers (these decide how llm.py is written):
  1. Does the proxy accept our key + base_url through google-genai?
  2. Which usage fields come back (input / cached / output / THINKING tokens)?
  3. Does the model spend hidden "thinking" tokens by default (eats the 4096 cap + costs money)?
  4. Does the embedding come back as 768 dims (output_dimensionality honoured)?
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

# Allow `python scripts/smoke_test.py` to import config.py from the project root.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from google import genai  # noqa: E402
from google.genai import types  # noqa: E402

from config import ConfigError, get_settings  # noqa: E402


def _safe(text: str, secret: str) -> str:
    """Remove the API key from any error text before printing it."""
    return text.replace(secret, "***")[:500]


def main() -> int:
    try:
        s = get_settings()
    except ConfigError as exc:
        print(f"CONFIG ERROR: {exc}")
        return 2

    print(f"proxy base_url : {s.gemini_base_url}")
    print(f"chat model     : {s.chat_model}")
    print(f"embed model    : {s.embed_model} ({s.embed_dim} dims)")

    # The one and only way we build a client: key + custom base_url (proxy, not direct Google).
    client = genai.Client(
        api_key=s.gemini_api_key,
        http_options=types.HttpOptions(base_url=s.gemini_base_url),
    )

    ok = True

    # ---- 1) tiny generate call -------------------------------------------------------------
    print("\n[1/2] generate_content ...")
    try:
        resp = client.models.generate_content(
            model=s.chat_model,
            contents="Reply with the single word: OK",
            config=types.GenerateContentConfig(max_output_tokens=64, temperature=0),
        )
        u = resp.usage_metadata
        print(f"  reply            : {(resp.text or '').strip()!r}")
        print(f"  prompt tokens    : {getattr(u, 'prompt_token_count', None)}")
        print(f"  cached tokens    : {getattr(u, 'cached_content_token_count', None)}")
        print(f"  output tokens    : {getattr(u, 'candidates_token_count', None)}")
        print(f"  thinking tokens  : {getattr(u, 'thoughts_token_count', None)}")
        print(f"  total tokens     : {getattr(u, 'total_token_count', None)}")
    except Exception as exc:  # noqa: BLE001 - smoke test must report, not crash
        ok = False
        print(f"  FAILED: {type(exc).__name__}: {_safe(str(exc), s.gemini_api_key)}")

    # ---- 2) tiny embedding call ------------------------------------------------------------
    print("\n[2/2] embed_content ...")
    try:
        emb = client.models.embed_content(
            model=s.embed_model,
            contents=["What is the fee for the Standard Accelerator?"],
            config=types.EmbedContentConfig(task_type="RETRIEVAL_QUERY", output_dimensionality=s.embed_dim),
        )
        vec = emb.embeddings[0].values
        norm = math.sqrt(sum(x * x for x in vec))
        print(f"  dimensions       : {len(vec)}  (expected {s.embed_dim})")
        print(f"  vector L2 norm   : {norm:.4f}  (cosine search is fine either way)")
        if len(vec) != s.embed_dim:
            ok = False
            print("  WARNING: wrong dimension - output_dimensionality was not honoured by the proxy.")
    except Exception as exc:  # noqa: BLE001
        ok = False
        print(f"  FAILED: {type(exc).__name__}: {_safe(str(exc), s.gemini_api_key)}")

    print("\nRESULT:", "ALL GOOD" if ok else "PROBLEMS FOUND (see above)")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
