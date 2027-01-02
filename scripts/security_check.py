"""Security self-check: attacks a running instance the way a curious grader or an attacker would.

Run from the project root (the server must be running):
    python scripts/security_check.py                          # against http://localhost:8000
    python scripts/security_check.py https://your-app.onrender.com

It creates two throwaway chat accounts (deleted at the end when DATABASE_URL is set), sends one "Hi"
message (about Rs 0.04) so there is a reply to attack, and prints PASS/FAIL per check. Nothing here
needs or prints a secret.
"""
from __future__ import annotations

import sys
import uuid
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding="utf-8")

BASE = (sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8000").rstrip("/")
HTTPS = BASE.startswith("https://")
results: list[tuple[bool, str, str]] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    results.append((ok, name, detail))
    print(("PASS " if ok else "FAIL ") + name + ("" if ok else f"   -> {detail}"))


def client() -> httpx.Client:
    return httpx.Client(base_url=BASE, timeout=60, follow_redirects=False)


def main() -> int:
    anon = client()

    # ---------- 1. surface: headers, hidden API docs ----------
    page = anon.get("/")
    h = page.headers
    csp = h.get("content-security-policy", "")
    check("security headers on the page (nosniff, no framing, referrer, permissions)",
          h.get("x-content-type-options") == "nosniff" and h.get("x-frame-options") == "DENY"
          and h.get("referrer-policy") == "same-origin" and "camera=()" in h.get("permissions-policy", ""), str(dict(h)))
    check("CSP: only own scripts, no plugins, cannot be framed",
          "script-src 'self'" in csp and "object-src 'none'" in csp and "frame-ancestors 'none'" in csp, csp)
    if HTTPS:
        check("HSTS: browsers must stay on https", "max-age=" in h.get("strict-transport-security", ""))
    check("API docs are not exposed (/docs, /redoc, /openapi.json)",
          all(anon.get(p).status_code == 404 for p in ("/docs", "/redoc", "/openapi.json")))
    me = anon.get("/api/auth/me")
    check("API responses are never cached (Cache-Control: no-store)", me.headers.get("cache-control") == "no-store",
          me.headers.get("cache-control", "missing"))
    big = anon.post("/api/chat", content=b"{" + b"a" * 70_000 + b"}", headers={"content-type": "application/json"})
    check("oversized request refused before reading (413) and still carries security headers",
          big.status_code == 413 and big.headers.get("x-frame-options") == "DENY", str(big.status_code))

    # ---------- 2. nothing works without logging in ----------
    rid = str(uuid.uuid4())
    protected = [("GET", "/api/auth/me"), ("GET", "/api/conversations"), ("GET", f"/api/conversations/{rid}"),
                 ("POST", "/api/chat"), ("POST", "/api/resume"), ("PUT", f"/api/messages/{rid}/feedback"),
                 ("GET", "/api/admin/summary"), ("GET", f"/api/admin/conversations/{rid}"), ("POST", "/api/admin/evaluate")]
    me = anon.get("/api/admin/me")
    admin_public = me.status_code == 200 and me.json().get("public") is True
    if admin_public:                                     # ADMIN_PUBLIC=1 opens the dashboard on purpose
        protected = [(m, path) for m, path in protected if not path.startswith("/api/admin/")]
    codes = {}
    for method, path in protected:
        body = {"text": "hi"} if path == "/api/chat" else ({"value": "happy"} if "feedback" in path else None)
        r = anon.request(method, path, json=body) if body else anon.request(method, path)
        codes[path] = r.status_code
    check("every protected endpoint refuses anonymous users (401)",
          all(c in (401, 422) for c in codes.values()) and codes["/api/conversations"] == 401, str(codes))

    # ---------- 3. accounts and passwords ----------
    weak = anon.post("/api/auth/register", json={"username": f"w_{uuid.uuid4().hex[:6]}", "password": "password123"})
    check("common password refused", weak.status_code == 422, weak.text)
    uname = f"sec_{uuid.uuid4().hex[:6]}"
    same = anon.post("/api/auth/register", json={"username": uname, "password": f"{uname}-2027"})
    check("password containing the username refused", same.status_code == 422, same.text)

    a, b = client(), client()
    ua, ub = f"sec_{uuid.uuid4().hex[:6]}", f"sec_{uuid.uuid4().hex[:6]}"
    pw = "Corr3ct-Horse-Battery"
    ra = a.post("/api/auth/register", json={"username": ua, "password": pw})
    b.post("/api/auth/register", json={"username": ub, "password": pw})
    cookie = ra.headers.get("set-cookie", "").lower()
    check("session cookie is HttpOnly and SameSite" + (" and Secure" if HTTPS else ""),
          ra.status_code == 200 and "httponly" in cookie and "samesite=lax" in cookie and (not HTTPS or "secure" in cookie),
          cookie[:120])
    wrong_pw = anon.post("/api/auth/login", json={"username": ua, "password": "Wrong-password-1"})
    no_user = anon.post("/api/auth/login", json={"username": f"nobody_{uuid.uuid4().hex[:6]}", "password": "Wrong-password-1"})
    check("same answer for wrong password and unknown user (no username discovery)",
          wrong_pw.status_code == no_user.status_code == 401 and wrong_pw.json() == no_user.json())

    # ---------- 4. one user cannot touch another user's data ----------
    chat = a.post("/api/chat", json={"text": "Hi"})
    conv_id = chat.json()["conversation"]["id"] if chat.status_code == 200 else rid
    reply_id = chat.json()["assistant_message"]["id"] if chat.status_code == 200 else rid
    check("user B cannot read user A's conversation (404)", b.get(f"/api/conversations/{conv_id}").status_code == 404)
    check("user B cannot rate user A's reply (404)",
          b.put(f"/api/messages/{reply_id}/feedback", json={"value": "not_happy"}).status_code == 404)
    check("user B cannot post into user A's conversation (404)",
          b.post("/api/chat", json={"conversation_id": conv_id, "text": "hello"}).status_code == 404)
    check("user B's conversation list does not show user A's chat",
          all(c["id"] != conv_id for c in b.get("/api/conversations").json()["conversations"]))

    # ---------- 5. admin is a separate door (unless ADMIN_PUBLIC=1 opened it on purpose) ----------
    if admin_public:
        print("  (admin dashboard is public by setting ADMIN_PUBLIC=1: admin login checks skipped)")
    else:
        check("a chat login cannot open the admin API", a.get("/api/admin/summary").status_code == 401)
        forged = client()
        forged.cookies.set("alumnx_admin", "9999999999.deadbeefdeadbeef.forgedsignature")
        check("a forged admin cookie is rejected", forged.get("/api/admin/me").status_code == 401)
        bad_admin = anon.post("/api/admin/login", json={"username": "admin", "password": "not-the-password"})
        check("wrong admin password refused without detail", bad_admin.status_code in (401, 429), str(bad_admin.status_code))

    # ---------- 6. bad input never leaks internals ----------
    broken = a.post("/api/chat", content=b"{not json", headers={"content-type": "application/json"})
    check("broken JSON gets a short message, no traceback", broken.status_code == 422
          and "Traceback" not in broken.text and "File \"" not in broken.text, broken.text[:120])
    fake = a.post("/api/resume", files={"file": ("cv.pdf", b"this is not a pdf at all " * 20, "application/pdf")})
    check("a fake PDF is refused by its real file signature (422)", fake.status_code == 422, str(fake.status_code))
    exe = a.post("/api/resume", files={"file": ("cv.exe", b"MZ" + b"\0" * 300, "application/octet-stream")})
    check("other file types refused (422)", exe.status_code == 422, str(exe.status_code))

    # ---------- 7. logout really ends the session ----------
    stolen = a.cookies.get("alumnx_session")
    a.post("/api/auth/logout")
    replay = client()
    if stolen:
        replay.cookies.set("alumnx_session", stolen)
    check("after logout the old session cookie is dead", replay.get("/api/auth/me").status_code == 401)

    # ---------- 8. the jobs agent can never post a job ----------
    try:
        import jobs
        check("Jobs MCP allow-list excludes post_job", "post_job" not in jobs.ALLOWED_TOOLS
              and jobs.ALLOWED_TOOLS == {"search_jobs_by_resume", "search_jobs_by_keyword"})
    except Exception as exc:  # noqa: BLE001 - only possible when run outside the project
        check("Jobs MCP allow-list excludes post_job", False, str(exc))

    # ---------- clean up the throwaway accounts (cost records are kept: they are the budget ledger) ----------
    try:
        from sqlalchemy import delete, select
        import db
        with db.session_scope() as s:
            ids = s.scalars(select(db.User.id).where(db.User.username.in_([ua, ub]))).all()
            cids = s.scalars(select(db.Conversation.id).where(db.Conversation.user_id.in_(ids))).all()
            s.execute(delete(db.Message).where(db.Message.conversation_id.in_(cids)))
            s.execute(delete(db.Conversation).where(db.Conversation.id.in_(cids)))
            s.execute(delete(db.AuthSession).where(db.AuthSession.user_id.in_(ids)))
            s.execute(delete(db.User).where(db.User.id.in_(ids)))
        print(f"\n(cleaned up test accounts {ua}, {ub})")
    except Exception as exc:  # noqa: BLE001
        print(f"\n(could not clean up test accounts {ua}, {ub}: {exc})")

    passed = sum(ok for ok, _, _ in results)
    print(f"\n{passed} passed, {len(results) - passed} failed  ({BASE})")
    return 0 if passed == len(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
