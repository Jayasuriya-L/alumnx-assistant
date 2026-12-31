# Alumnx AI Labs Assistant

A WhatsApp-style AI chat assistant for **Alumnx AI Labs**, built for the FDE Talent Hunt (Dec 2026 – Jan 2027).
It answers questions from a Knowledge Base, reads uploaded resumes and recommends jobs through the Alumnx
Jobs MCP, and shows every token and rupee spent on an analytics dashboard.

**Live demo:** _(URL goes here after Render deploys.)_
**Architecture diagram:** [`architecture.png`](architecture.png)
**Design rationale:** [`Alumnx_FDE_Talent_Hunt_Design.pdf`](Alumnx_FDE_Talent_Hunt_Design.pdf)

---

## What it does

1. **Answers questions** about Alumnx's programs, fees, cohorts, Vijender, placement support and AI/ML
   careers — grounded in a Knowledge Base, with a clear refusal when the answer is not there.
2. **Finds jobs from a resume.** A user uploads a PDF or Word resume; the agent extracts a skills profile,
   searches the Alumnx Jobs portal, filters by seniority and skill overlap, then explains why each of the
   top 5 jobs fits and what skills to add. Links come only from the portal; the model cannot invent a job.
3. **Follow-up questions** about the jobs already shown, without a second portal search.
4. **Feedback buttons** (😊 Happy / 😐 Neutral / 🙁 Not happy) under every reply, and an **AI sentiment
   agent** that judges conversations where no button was pressed. The two sources are stored separately
   and shown separately on the dashboard, so Human-Provided and AI-Evaluated are never mixed.
5. **Analytics dashboard** behind a separate admin login: question types, sentiment split by source,
   cost per pipeline step, tokens and cost per day, and a drill-in for any conversation.

---

## Architecture

Six specialised agents on **Gemini 3.1 Flash-Lite** (through the Alumnx proxy), orchestrated by
**LangGraph**. Deterministic steps (embeddings, pgvector retrieval, MCP calls, filtering, DB writes)
are plain Python so their cost is fixed and predictable.

```
            ┌───────────────┐
 user msg ─▶│ 1  Router     │── intent + question type + standalone query ───┐
            └───────────────┘                                                │
                   │                                                         │
      ┌────────────┼──────────────────┬──────────────────┐                  │
      ▼            ▼                  ▼                  ▼                  │
  knowledge     greeting           jobs             job_followup            │
      │                                                  │                  │
      ▼                                                  ▼                  │
  Embed query ─▶ pgvector top-4 ─▶ 2  Answer agent    5  Follow-up agent    │
                                        │                                   │
                                        ▼                                   │
                                     reply                                  │
                                                                            │
  resume upload ─▶ 3  Resume parser ─▶ MCP (resume+keyword) ─▶ filter       │
                                                     │                      │
                                                     ▼                      │
                                              4  Job ranker ──▶ cards       │
                                                                            │
  dashboard load ─▶ 6  Sentiment (only for conversations with no button) ◀──┘
```

| Layer            | Technology                                      |
|------------------|-------------------------------------------------|
| Language         | Python 3.10+                                    |
| Backend          | FastAPI + Uvicorn                               |
| Orchestration    | LangGraph                                       |
| LLMs             | Gemini 3.1 Flash-Lite (Alumnx proxy)            |
| Embeddings       | gemini-embedding-001 (768 dim)                  |
| Vector DB        | pgvector on Supabase                            |
| App DB           | PostgreSQL on Supabase                          |
| Jobs             | Alumnx Jobs MCP (two search tools, never `post_job`) |
| File reading     | pypdf, python-docx                              |
| Frontend         | HTML + CSS + vanilla JavaScript (no framework)  |
| Charts           | Chart.js (self-hosted at `/static/vendor`)      |
| Hosting          | Render (backend) + Supabase (data)              |

Every Gemini call is logged to `llm_calls` with its real input, cached, output and thinking tokens, the
step it belongs to, and the price-table version. The dashboard reports **actual cost**, not an estimate.
A hard spend cap (`BUDGET_CAP_INR`, default ₹45) refuses new calls once the ledger reaches it.

Full design rationale, chunking strategy and prompts live in `Alumnx_FDE_Talent_Hunt_Design.pdf`.

### Design choices that make the answers trustworthy

- **LLMs judge, code states facts.** In the job flow the ranker only picks job ids, a fit label and skills
  to add. Links come from the portal data; the "why it fits" sentence is written by code from the real
  matched and missing skills, so it cannot claim a skill the resume does not have. Fit labels are capped
  by the real skill overlap, unknown job ids are dropped, unpaid roles are removed, and at most two jobs
  per company are shown.
- **Umbrella skills.** A job asking for "Generative AI" or "Computer Vision" counts as covered when the
  resume shows a concrete skill that proves it (OpenAI, LangChain / OpenCV, YOLO), so nobody is told to
  "learn Generative AI" while listing LangChain.
- **Search without the company name.** Every question is about Alumnx, so the name is removed from the
  search query: otherwise the general "About" sections out-rank the passage that holds the answer.
- **Honest refusal.** When the Knowledge Base has no answer the assistant says so and gives the contact
  details, instead of guessing.

### Observability

Each chat message and resume upload writes one trace line to the server log, tagged with the message id:

```
chat 2339c28a | intent=knowledge category=admission_cohorts | router query='When is the next cohort start date?'
| searched='When is the next cohort start date' | best=0.652 sections=[12, 13, 15, 16] | 266 chars
| router=875ms embed_query=656ms answer=858ms | Rs 0.0607 | total 3094ms
```

Resume lines add the portal numbers (found / unique / paid / right level) and every correction the code
made to the ranker's answer. The same details appear on the admin dashboard under each reply when a
conversation is opened, so a wrong answer can be traced to the step that caused it.

---

## Evaluation

30 questions with expected answers copied from the Knowledge Base ([`eval/kb_eval.json`](eval/kb_eval.json)):
facts from every section, follow-ups that need the conversation, questions the Knowledge Base cannot
answer, off-topic requests and a prompt-injection attempt. Latest run ([`eval/results.md`](eval/results.md)):

| Metric | Result |
|---|---|
| All checks pass | **30 / 30** |
| Retrieval@4 (the passage with the answer was retrieved) | 20 / 20 |
| Answer contains the expected facts | 21 / 21 |
| Correct refusals (not in KB, off-topic, injection) | 8 / 8, with 0 false refusals |
| Router intent · question type | 27 / 27 · 22 / 22 |
| Time spent in Gemini per reply | 2.1 s average · 2.5 s p95 |
| Cost | ₹1.62 for the run · ₹0.054 per question |

The evaluation found two real problems that are now fixed: the router added the company name to search
queries, which hid the cohort dates (Retrieval@4 was 9 / 12 on a probe set before the fix, 12 / 12 after),
and the proxy's per-minute limit was hit once at 28 requests/minute (now 25, with longer back-off on 429).

Re-run it with `python scripts/eval_kb.py` (about ₹2, a few minutes because it respects the proxy's limit).

---

## Security rules the code enforces

1. `.env` is gitignored before `git init` (see `.gitignore`), so a secret cannot slip into a commit.
2. No API key, MCP URL or database URL is hard-coded in any `.py` file — all read through `config.py`.
3. The Jobs MCP allow-list (`jobs.ALLOWED_TOOLS`) blocks every tool except the two search tools, so
   the agent can never call `post_job`, even by mistake.
4. Uploaded resumes are read in memory only and never written to disk. The bytes are dropped right
   after text extraction; only the derived skills profile is stored on the conversation, with name,
   email and phone filtered out first. The chat tells the user their file is deleted after reading.
5. File checks before any AI call: PDF or .docx only, real file signature (a renamed file is caught),
   at most 5 MB and 10 pages, and a friendly message for scanned or empty files.
6. The admin dashboard is behind its own login (separate cookie, HMAC-signed, SameSite=Strict, HttpOnly).
   The chat cookie cannot open the dashboard and vice versa.
7. Every user text is treated as data by the prompts (fence tags, defanged on the way in) and rendered
   as text nodes on the way out (no `innerHTML`, no `eval`), so a crafted message cannot inject HTML or
   leak the system prompt.
8. Password guessing is limited per IP *and* per account (and in total for the single admin account), so
   faking the client IP behind the host's proxy does not help an attacker. Per-user daily quotas
   (40 messages, 5 resume uploads) and the spend cap stop one visitor from draining the shared credit.
9. Every Gemini call has a 40-second timeout with bounded retries, so a slow or sleeping proxy cannot
   freeze a chat.

---

## Run it locally

Prerequisite: Python 3.10 or newer.

```bash
# 1  clone and enter the repo
git clone <this-repo-url> alumnx-assistant
cd alumnx-assistant

# 2  create a venv and install dependencies
python -m venv venv
venv/Scripts/activate            # Windows (use `source venv/bin/activate` on macOS/Linux)
pip install -r requirements.txt

# 3  copy .env.example to .env and fill in the five values marked blank
cp .env.example .env

# 4  create the tables and ingest the Knowledge Base (pays one small embedding call)
python ingest.py

# 5  start the server
uvicorn main:app --reload --port 8000
```

Open http://localhost:8000 and create a chat account. The admin dashboard is at
http://localhost:8000/admin — sign in with the `ADMIN_USERNAME` and `ADMIN_PASSWORD` from `.env`.

### What goes in `.env`

| Variable                      | What it is                                                         |
|-------------------------------|--------------------------------------------------------------------|
| `GEMINI_FDE_TALENT_HUNT_KEY`  | Gemini proxy key (also accepts `GEMINI_API_KEY`).                  |
| `GEMINI_BASE_URL`             | Alumnx Gemini proxy base URL (given in the brief).                 |
| `DATABASE_URL`                | Supabase Postgres **session-pooler** connection string.            |
| `JOBS_MCP_URL`                | Alumnx Jobs MCP endpoint (given in the brief).                     |
| `BUDGET_CAP_INR`              | Spend cap in rupees, default 45.                                   |
| `DAILY_MESSAGE_LIMIT`         | Chat messages per user per 24 hours, default 40.                   |
| `RESUME_DAILY_LIMIT`          | Resume uploads per user per 24 hours, default 5.                   |
| `ADMIN_USERNAME`              | Login for the dashboard (separate from chat users).                |
| `ADMIN_PASSWORD`              | Strong password you choose for the dashboard.                      |
| `SESSION_SECRET`              | 64 random hex chars that sign the admin cookie.                    |
| `COOKIE_SECURE`               | `1` on the deployed https site, blank for localhost.               |

The deployed grader login is sent on the submission form, never in this README or the video.

---

## Repository layout

```
main.py             FastAPI app: auth, conversations, chat, resume, feedback, admin router
config.py           Reads .env (the only place secrets touch).
db.py               SQLAlchemy models + logging context for the LLM wrapper.
llm.py              Single Gemini wrapper (rate limit, retries, token logging, spend cap).
pricing.py          Dated price table, so cost is actual not estimated.
prompts.py          Every system prompt and user-facing message (one place to tune).
chunker.py          Document-aware chunking for the Knowledge Base.
rag.py              Query embedding + pgvector retrieval with weak-match fallback.
agent.py            LangGraph for chat: router → retrieve → answer / follow-up.
resume.py           PDF / DOCX text extraction (in memory only, never to disk).
jobs.py             Alumnx Jobs MCP client with an allow-list, parser, skill matcher.
resume_flow.py      LangGraph for resume: parse → search → filter → rank.
sentiment.py        Agent 6: judges sentiment on dashboard load, never during chat.
admin.py            Dashboard API: signed-cookie login + analytics queries.
auth.py             Chat login (scrypt, server-side sessions, rate limiters).
ingest.py           Knowledge Base ingest (document-aware, idempotent).
static/             Chat UI (index.html), dashboard UI (admin.html), one CSS and one JS each.
eval/               kb_eval.json (30 questions with expected facts) and the latest results.md / results.json.
samples/            Made-up test resumes (no real people).
scripts/            CLI utilities: eval_kb (the evaluation), chat_cli, resume_cli, smoke_test, mcp_probe, clean_kb.
render.yaml         Render deployment blueprint (no secrets: values are set in Render's dashboard).
knowledge_base.md   Cleaned export of the Alumnx Overview document (the only grounding source).
```

---

## License

Code in this repository is for the Alumnx AI Labs FDE Talent Hunt evaluation. The Knowledge Base
(`knowledge_base.md`) is sourced from Alumnx AI Labs. All other content belongs to its respective owners.
