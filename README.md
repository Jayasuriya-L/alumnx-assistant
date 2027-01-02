# Alumnx AI Labs Assistant

A WhatsApp-style AI assistant for **Alumnx AI Labs**. It answers questions from the Alumnx Knowledge Base,
turns an uploaded resume into five explained job matches from the Alumnx Jobs portal, and shows the team
what people ask, how satisfied they are and what every answer costs.

Built solo for the Alumnx AI Labs **FDE Talent Hunt** (29 Dec 2026 – 3 Jan 2027).

| | |
|---|---|
| **Live app** | **https://alumnx-assistant-oriu.onrender.com** · admin dashboard at [`/admin`](https://alumnx-assistant-oriu.onrender.com/admin) (see the note below if the page is slow or shows an error) |
| **Architecture** | [`architecture.png`](architecture.png) · full design rationale in [`Alumnx_FDE_Talent_Hunt_Design.pdf`](Alumnx_FDE_Talent_Hunt_Design.pdf) |
| **Evaluation** | [`eval/results.md`](eval/results.md): **30 / 30** questions correct |
| **Video** | _link added after recording_ |

> **First visit: please wait, or refresh once.** The app runs on Render's **free plan**, which puts it to
> sleep after 15 minutes without visitors. The next visit wakes it up, which takes **about 50 seconds**.
> During that time the page may load slowly, or Render may show a **"502 Bad Gateway"** page. This page
> comes from the hosting, not from the app. **Wait a few seconds and refresh the browser.** Once the app
> is awake it answers at normal speed, and it stays awake while it is being used.

**Contents:** [The problem](#1-the-problem) · [What it does](#2-what-it-does) · [How it works](#3-how-it-works) ·
[Design decisions](#4-design-decisions-and-why) · [Evaluation](#5-evaluation) · [Security](#6-security) ·
[Observability](#7-observability) · [Run it locally](#8-run-it-locally) · [Deploy](#9-deploy-to-render) ·
[Repository layout](#10-repository-layout) · [Limitations](#11-limitations-and-next-steps)

---

## 1. The problem

Alumnx AI Labs runs a live AI training program (the AI FDE Accelerator), a one-on-one mentorship program
and a jobs board. Three needs come up again and again:

1. **The same questions, every day.** Prospective learners ask about fees, cohort dates, the curriculum,
   who teaches and placement support, mostly on WhatsApp. The answers must be **correct and come only from
   Alumnx's own information**: a made-up fee or date is worse than no answer.
2. **Job seekers want jobs that fit them.** The Alumnx Jobs portal can be searched through an MCP server, but
   a raw list of search results does not tell a person *which* jobs fit, *why*, or *what to learn next*.
3. **The team cannot see what is happening.** What do people ask about? Were they satisfied? What does each
   answer cost?

The constraints that shaped the design:

- Gemini is available only through an **Alumnx proxy with ₹50 of credit**, which has to cover development,
  the evaluation and the graders' testing. The proxy allows 30 requests a minute, 4,096 output tokens and
  200 KB per request.
- **Resumes contain personal data** and must be handled carefully.
- The Jobs MCP server also offers a `post_job` tool that **must never be called**.

## 2. What it does

**For users** (the chat at `/`, which looks and feels like WhatsApp):

- **Ask anything about Alumnx.** You get a short, correct answer from the Knowledge Base, or an honest
  "I don't have that information yet…" with the support contact, never a guess.
- **Conversation memory.** Follow-ups such as *"And with placement support?"* are understood, and every
  chat is saved and listed in the sidebar, so it is still there next time you log in.
- **Resume to jobs.** Tap the paperclip and upload a PDF or Word resume. The assistant says which skills it
  read, then shows **5 job cards**: a fit label, *why it fits*, *skills to add*, and the link to the job on
  Alumnx Jobs. You can then ask follow-up questions about those jobs.
- **Feedback and cost.** 😊 😐 🙁 buttons sit under every reply, and the ⓘ button shows the tokens and the
  cost of each answer, step by step.

**For the Alumnx team** (the dashboard at `/admin`; open without a login on the live demo, as the organisers asked):

- Totals: conversations, queries, tokens and cost, for the last 7 days, the last 30 days or all time.
- **Question types**: what people ask about (programs, admission, jobs, careers, other).
- **Sentiment**: overall, and **Human-Provided vs AI-Evaluated kept separate**.
- **Cost by pipeline step**, plus tokens and cost per day.
- **Every conversation**: open one to see its messages, the step-by-step token cost, the AI's reason for
  its sentiment verdict, and a trace of how each reply was produced.

## 3. How it works

### 3.1 Architecture

![Architecture](architecture.png)

Six small **agents** (LLM steps) on **Gemini 3.1 Flash-Lite**, wired together with **LangGraph**. Everything
that does not need judgment (embeddings, vector search, Jobs portal calls, filtering, scoring and database
writes) is plain Python, so it is predictable, testable and free.

| # | Agent | What it does | Output |
|---|---|---|---|
| 1 | **Router** | Reads the message and the recent chat; picks the path, the question type for the dashboard, and rewrites follow-ups into a standalone search query | JSON |
| 2 | **Knowledge answer** | Answers from the 4 retrieved Knowledge Base passages only, or gives the honest refusal | Text |
| 3 | **Resume parser** | Turns resume text into a skills profile (no name, e-mail or phone) | JSON |
| 4 | **Job ranker** | Chooses the best 5 of up to 20 candidate jobs, with a fit label and skills to add | JSON (job ids only) |
| 5 | **Job follow-up** | Answers questions about the jobs already shown, from the saved profile; no new search | Text |
| 6 | **Sentiment** | Judges Happy / Neutral / Not happy for conversations where no button was pressed | JSON |

### 3.2 Answering a question (path A)

```
message ─▶ Router (1) ─▶ embed the query ─▶ pgvector: 4 closest passages ─▶ Answer (2) ─▶ reply
```

1. The **router** decides the intent (knowledge, greeting, jobs, or job follow-up) and turns a follow-up
   such as *"does it cost more with placement?"* into a full query, e.g. *"fee of the AI FDE Accelerator
   with Placement Support"*.
2. The company name is **removed from the search query**. Every question is about Alumnx, and leaving the
   name in makes the general "About Alumnx" sections outrank the passage that holds the answer.
3. The query is embedded (`gemini-embedding-001`, 768 dimensions) and the **4 closest passages** are
   fetched from pgvector (HNSW cosine index).
4. If even the best passage is a weak match (similarity below 0.60), the About and Contact passages are
   added, so the answer can redirect politely instead of guessing.
5. The **answer agent** writes under 100 words using only those passages, copying numbers and dates
   exactly. If the passages do not contain the answer, it replies with a fixed refusal and the support
   contact.
6. Code removes repeated "Would you like to know…?" offers that the small model tends to add.
7. The reply is saved together with the passages used, the search query and the tokens and cost per step.

**Preparing the Knowledge Base** (once, with `python ingest.py`): the Alumnx overview document
([`knowledge_base.md`](knowledge_base.md)) is split by its headings. Sections up to 300 tokens stay whole;
longer ones are packed into ~250-token chunks with a 40-token overlap; tables become readable lines. That
gives 51 chunks, which are embedded and stored. Re-running only embeds chunks that changed.

### 3.3 Turning a resume into job matches (path B)

```
upload ─▶ file checks ─▶ read text in memory ─▶ Resume parser (3) ─▶ Alumnx Jobs MCP
       ─▶ filter + skill match (code) ─▶ Job ranker (4) ─▶ code checks ─▶ 5 job cards
```

1. **File checks**: the browser checks the type and size at once; the server checks again: PDF or .docx
   only, at most 5 MB (checked before the upload is even read), a real file signature (a renamed file is
   caught), and at most 10 pages.
2. The text is extracted **in memory**, and the file bytes are deleted right away. The file is never written
   to disk and never stored.
3. **Agent 3** builds a profile: a headline, years of experience (worked out from the dates), level, up to
   25 skills, target roles and 3 search keywords. Code then strips anything that looks like an e-mail or a
   phone number.
4. **Jobs portal** (plain code): one resume search (up to 20 jobs) plus up to 3 keyword searches (up to 8
   each). Only the two search tools are allowed, and any link that is not on `alumnx.com` is discarded.
5. **Filter and score** (plain code):
   - remove duplicates, and **remove unpaid or equity-only roles**;
   - remove jobs at the wrong level: asking for more than 2 years beyond the candidate's experience, topping
     out more than 2 years below it, or internships for someone with 2+ years;
   - match skills by whole words (so *Java* never matches *JavaScript*), and count **umbrella skills**: a
     job asking for *Generative AI* is covered by *OpenAI* or *LangChain*; *Computer Vision* by *OpenCV* or
     *YOLO*;
   - score each job on 70% skill overlap and 30% seniority fit, and keep the top 20.
6. **Agent 4** returns only **job ids, a fit label and skills to add**.
7. **Code checks every part of that answer:**
   - unknown job ids are dropped, so the model cannot invent a job;
   - links come from the portal data, never from the model;
   - the fit label is capped by the real overlap: **Strong** needs 3+ matched skills covering at least half
     the job, **Good** needs 2+ (or 40%), anything less is a **Stretch role**;
   - *skills to add* must come from the job's real list of missing skills;
   - at most 2 jobs per company, never the same title twice;
   - the **"why it fits" sentence is written by code** from the matched and missing skills, so it cannot
     claim a skill the resume does not have.
8. The intro line is also written by code. It says "best-matching jobs" when there are real matches, and
   "I couldn't find a close match… here are 5 stretch roles" when there are not. Its skills list always
   includes every skill a card mentions, so each claim can be checked.
9. The profile and the 5 jobs are saved on the conversation, so follow-ups work without a new search.

### 3.4 Follow-up questions about the jobs (path C)

When jobs have already been shown, the router sends questions such as *"Which of these jobs fits me best?"*
to **agent 5**. It answers from the saved profile and the 5 jobs, with no new portal search: cheaper, and
consistent with what the user saw.

### 3.5 Feedback and sentiment

- The 😊 😐 🙁 buttons store **Human-Provided** feedback on the reply they belong to. Tapping the same button
  again removes it.
- **Agent 6** runs when the dashboard opens, and only for conversations that have **no button press** and a
  latest reply not yet judged, once per change. Its verdict and a one-line reason are stored in a separate
  column (**AI-Evaluated**). If a person later presses a button, the human feedback wins.
- Why at dashboard time and not during the chat: the chat is never slowed down, users get the chance to
  press a button first, and nothing is spent when nobody is looking.

### 3.6 Cost tracking

- Every Gemini call goes through one wrapper ([`llm.py`](llm.py)), which records the **real** token counts
  (input, cached, output, thinking), the pipeline step, the time taken and the cost. The cost comes from a
  dated price table ([`pricing.py`](pricing.py)), so the dashboard shows the actual cost, not an estimate.
- Users see the cost of each answer (the ⓘ button) and of the whole conversation. The team sees it per step,
  per day and per conversation.
- **Typical measured costs:** about **₹0.05 per question**, **₹0.12–0.14 per resume** (parser + ranker),
  ₹0.05 per job follow-up and ₹0.01 per sentiment verdict. The 30-question evaluation cost ₹1.62 in total.
- **Guard rails:** a hard spend cap (₹45 of the ₹50) after which the app replies politely instead of calling
  Gemini; per-user daily limits (40 messages, 5 resume uploads); a rate limiter kept under the proxy's
  limit; a 40-second timeout on every call, and longer back-off when the proxy says it is busy.

## 4. Design decisions (and why)

| Decision | Why | Alternative not chosen |
|---|---|---|
| **RAG over the Knowledge Base** | Answers stay grounded in Alumnx's own text, and updating the document updates the answers | Fine-tuning: expensive, slow to update, and it can still invent facts |
| **pgvector inside Supabase Postgres** | One database for users, chats, cost logs *and* vectors: one service to deploy, back up and secure | Chroma / FAISS: a second store to run and keep in sync |
| **Chunking by document headings** | A fee table or a schedule stays in one piece, so retrieval returns complete facts | Fixed-size chunks that cut tables in half |
| **A separate router agent** | One cheap JSON call picks the path, the dashboard category and a standalone query, so every other prompt stays short and focused | One big prompt that tries to do everything |
| **LLM for judgment, code for facts** | In the job flow the model only chooses; links, labels, skills to add and the explanation come from portal data via code, so it cannot make anything up | Trusting the model's free text (tested: it overclaimed skills and repeated companies) |
| **Gemini 3.1 Flash-Lite for every agent** | The cheapest allowed model; each task is narrow, and the evaluation shows 30 / 30 | A larger model: more cost for no measured gain |
| **Sentiment at dashboard time** | No slowdown in chat; users can press a button first; no cost when nobody is looking | Judging every reply live |
| **LangGraph** | Each path is an explicit graph of small steps, so it is easy to follow, test and extend | Hand-written if/else chains |
| **Plain HTML, CSS and JavaScript** | No build step, fast to load, and easy to check that no user text is ever inserted as HTML | A front-end framework |

## 5. Evaluation

30 questions with expected answers copied from the Knowledge Base ([`eval/kb_eval.json`](eval/kb_eval.json)):
facts from every section, follow-ups that need the conversation, questions the Knowledge Base cannot answer
(refunds, EMIs, discounts, salaries), off-topic requests and a prompt-injection attempt.
Latest run ([`eval/results.md`](eval/results.md)):

| Metric | Result |
|---|---|
| All checks pass | **30 / 30** |
| Retrieval@4 (the passage with the answer was retrieved) | 20 / 20 |
| Answer contains the expected facts | 21 / 21 |
| Correct refusals (not in the KB, off-topic, injection) | 8 / 8, and 0 answerable questions refused |
| Router intent · question type | 27 / 27 · 22 / 22 |
| Time spent in Gemini per reply | 2.1 s average · 2.5 s p95 |
| Cost | ₹1.62 for the whole run · ₹0.054 per question |

The evaluation found two real problems, both fixed: the router added the company name to search queries,
which hid the cohort dates (the right passage was found for 9 of 12 probe questions before the fix and 12 of
12 after), and the proxy's per-minute limit was hit once (the app now stays further below it and backs off
longer). The job flow was tested with real and made-up resumes, including a Java developer for whom the
portal has mostly AI roles: every card stays truthful, and the app says when no close match exists.

Run it again with `python scripts/eval_kb.py` (about ₹2, a few minutes because it respects the proxy's limit).

## 6. Security

**Check it yourself:** with the server running, `python scripts/security_check.py` (or
`python scripts/security_check.py https://<live-url>`) attacks the app with 22 checks and prints PASS/FAIL.
All 22 pass.

| Area | What is in place |
|---|---|
| **Secrets** | `.env` was git-ignored before the first commit; no key, database URL or MCP URL appears in any source file (all are read in [`config.py`](config.py)); the API key and MCP URL are removed from error messages and logs. Supabase's public Data API is switched off, so the tables can only be reached through this server. |
| **Passwords** | Salted scrypt hashes (16 MiB of memory per hash). Common passwords and passwords containing the username are refused. |
| **Sessions** | Random 256-bit tokens; the database stores only their SHA-256 hash. Cookie is HttpOnly, SameSite and Secure on https; sessions expire after 7 days and logout ends them on the server. |
| **Login** | Wrong password and unknown user get the same message and take the same time, so usernames cannot be discovered. Guessing is limited per IP *and* per account (and in total for the admin), so faking an IP address does not help. Sign-ups are limited too. |
| **Access control** | Every API route needs a login; a user can only read, write to or rate their own conversations (anything else answers 404). The admin dashboard has its own login and signed cookie (SameSite=Strict, 4-hour expiry); a chat login cannot open it. **On the live demo the dashboard is open without a login**, because the organisers asked for open access: one setting (`ADMIN_PUBLIC=1`) does this, and setting it to `0` brings the admin login back with no code change. |
| **Jobs MCP** | An allow-list in code permits only the two search tools: the agent can never call `post_job`. |
| **Resumes** | Read in memory, never written to disk, file bytes discarded after reading; only the skills profile is kept, with name, e-mail and phone removed. |
| **Input & output** | Request size checked before reading; text length and file type, signature, size and pages validated before any AI call; errors return a short message, never a stack trace. User text is treated as data in every prompt and shown as plain text in the page (no `innerHTML`), so a crafted message cannot inject HTML or pull out the system prompt (tested in the evaluation). |
| **Browser** | A strict Content-Security-Policy (only our own scripts, no plugins, no framing), `nosniff`, `X-Frame-Options: DENY`, a Permissions-Policy, `Cache-Control: no-store` on API data, and HSTS on https. API docs are switched off. |
| **Abuse & cost** | Per-user daily limits, a hard spend cap, timeouts and bounded retries. |
| **Monitoring** | New accounts, failed and locked logins and admin logins are written to the server log, never with a password. |

## 7. Observability

Each chat message and resume upload writes **one trace line** to the server log, tagged with the message id:

```
chat 2339c28a | intent=knowledge category=admission_cohorts | router query='When is the next cohort start date?'
| searched='When is the next cohort start date' | best=0.652 sections=[12, 13, 15, 16] | 266 chars
| router=875ms embed_query=656ms answer=858ms | Rs 0.0607 | total 3094ms
```

A refusal shows `REFUSAL` instead of the reply length. Resume lines show the portal numbers (found / unique /
paid / right level), the fit of each card, and every correction the code made to the ranker's answer. The same
details appear on the dashboard under each reply when a conversation is opened, so a wrong answer can be traced
to the exact step that caused it.

## 8. Run it locally

### Prerequisites

- **Python 3.10 or newer** (developed and tested on 3.10.11) and **Git**
- A free **Supabase** project (Postgres; the app enables pgvector itself)
- The **Gemini proxy key** and your personal **Alumnx Jobs MCP URL** from the FDE Talent Hunt

### Step 1: get the code

```bash
git clone https://github.com/Jayasuriya-L/alumnx-assistant.git
cd alumnx-assistant
```

### Step 2: create a virtual environment and install the dependencies

Windows, Command Prompt:
```bat
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

Windows, PowerShell:
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

macOS / Linux:
```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

Your prompt now starts with `(venv)`. Activate the venv again in every new terminal.

### Step 3: set up the database

1. Create a project at [supabase.com](https://supabase.com) (any region; one close to your users is best).
2. Open **Connect** and copy the **Session pooler** connection string (it works on IPv4 networks; the
   "Direct connection" string needs IPv6). Put your database password into it.
3. Optional but recommended: switch off the project's **Data API**, so the tables can only be reached
   through this app.

The tables and the pgvector extension are created automatically the first time the app starts.

### Step 4: create `.env`

```bat
copy .env.example .env
```
(macOS / Linux: `cp .env.example .env`). Then open `.env` and fill it in:

| Variable | What to put |
|---|---|
| `GEMINI_FDE_TALENT_HUNT_KEY` | Your Gemini proxy key (`GEMINI_API_KEY` is accepted too) |
| `GEMINI_BASE_URL` | The Alumnx proxy URL (already filled in `.env.example`) |
| `DATABASE_URL` | The Supabase **Session pooler** string from step 3 |
| `JOBS_MCP_URL` | Your personal Alumnx Jobs MCP URL |
| `ADMIN_USERNAME` | Any username for the dashboard, e.g. `admin` |
| `ADMIN_PASSWORD` | A strong password (see the command below) |
| `SESSION_SECRET` | 64 random characters (see the command below) |
| `BUDGET_CAP_INR` | Spend cap in rupees (default 45) |
| `DAILY_MESSAGE_LIMIT` / `RESUME_DAILY_LIMIT` | Per-user daily limits (defaults 40 and 5) |
| `COOKIE_SECURE` | Leave empty locally; set `1` on the https deployment |
| `ADMIN_PUBLIC` | `1` opens the dashboard without an admin login (used on the live demo); empty or `0` requires the admin password |

Generate a strong admin password and session secret:
```bash
python -c "import secrets; print(secrets.token_urlsafe(16))"
python -c "import secrets; print(secrets.token_hex(32))"
```

Check that the Gemini key and the Jobs MCP URL work (both are quick; the second one uses no Gemini credit):
```bash
python scripts/smoke_test.py
python scripts/mcp_probe.py
```

### Step 5: load the Knowledge Base

```bash
python ingest.py --dry-run     # preview the 51 chunks: no database, no API call, no cost
python ingest.py               # embed and store them (about ₹0.10, once)
```

### Step 6: start the app

```bash
uvicorn main:app --reload --port 8000
```

Wait for `Application startup complete.`, then open:

- **Chat:** http://localhost:8000 (click *Create account*)
- **Admin dashboard:** http://localhost:8000/admin (sign in with `ADMIN_USERNAME` / `ADMIN_PASSWORD`, or set `ADMIN_PUBLIC=1` to open it without a login)

Stop the server with **Ctrl + C**.

### Try it

- *What is the fee for the Standard Accelerator?* → ₹20,060 incl. GST
- then *And with placement support?* → ₹25,000 (the follow-up is understood from the conversation)
- *When is the next cohort?* → 18 Jan to 26 Feb 2027
- *Can I pay in EMIs?* → the honest refusal with the support contact
- Tap the paperclip and upload [`samples/sample_resume.pdf`](samples/sample_resume.pdf) (a made-up resume),
  then ask *Which of these jobs fits me best?*
- Press 😊 under a reply, then open the dashboard and click the conversation.

### Useful commands

| Command | What it does | Cost |
|---|---|---|
| `python ingest.py --dry-run` | Shows how the Knowledge Base is chunked | free |
| `python scripts/smoke_test.py` | Checks the Gemini proxy key (one tiny call of each kind) | ~₹0 |
| `python scripts/mcp_probe.py` | Lists the Jobs MCP tools and runs one keyword search | free |
| `python scripts/chat_cli.py "What is the fee?" "And with placement support?"` | Chat in the terminal, showing the router decision, passages, tokens and cost | ~₹0.05 per message |
| `python scripts/resume_cli.py samples/sample_resume.pdf "Which job fits me best?"` | Runs the resume pipeline in the terminal | ~₹0.13 |
| `python scripts/eval_kb.py` | Runs the 30-question evaluation and writes `eval/results.md` | ~₹2 |
| `python scripts/security_check.py [URL]` | Runs the 22 security checks against a running server | ~₹0.04 |

### Troubleshooting

| Problem | Fix |
|---|---|
| `ConfigError: … is not set` at start-up | A value is missing in `.env` (step 4) |
| Database connection fails or times out | Use the **Session pooler** string, not "Direct connection"; check the password inside the URL |
| `address already in use` / port 8000 busy | Another server is running: stop it with Ctrl + C, or use `--port 8001` |
| PowerShell says running scripts is disabled | Skip activation and run `.\venv\Scripts\python.exe -m uvicorn main:app --reload --port 8000` |
| Every question gets the refusal | The Knowledge Base is not loaded yet: run `python ingest.py` |
| "Daily limit … reached" while testing | Raise `DAILY_MESSAGE_LIMIT` / `RESUME_DAILY_LIMIT` in `.env` and restart |

## 9. Deploy to Render

The repository includes a blueprint, [`render.yaml`](render.yaml) (it contains no secrets).

1. Push the repository to GitHub.
2. On [render.com](https://render.com): **New → Blueprint**, pick the repository and apply.
3. On the service's **Environment** page, add the values marked `sync: false` (the same ones as in `.env`).
   `COOKIE_SECURE=1` is already set, so cookies are https-only.
4. If `DATABASE_URL` points at the same Supabase database you used locally, the Knowledge Base is already
   loaded. For a new database, open the service's **Shell** once and run `python ingest.py`.
5. The free plan sleeps after 15 idle minutes, and the first visit then takes 30–60 seconds. A free uptime
   monitor that opens `/health` every 10 minutes keeps it awake.

The grader test login is shared on the submission form, never in this README or in the video.

## 10. Repository layout

```
main.py             FastAPI app: login, conversations, chat, resume upload, feedback, security headers, trace logs
agent.py            LangGraph for chat: router -> retrieve -> answer, or job follow-up
resume_flow.py      LangGraph for resumes: parse -> search -> filter -> rank, plus all the code checks
rag.py              Query embedding and pgvector retrieval with the weak-match fallback
jobs.py             Alumnx Jobs MCP client: allow-list, result parser, de-duplication, skill matching
resume.py           PDF / DOCX text extraction, in memory only
sentiment.py        Agent 6: judges sentiment when the dashboard opens
admin.py            Dashboard API: separate signed-cookie login and the analytics queries
auth.py             Chat accounts: scrypt hashing, sessions, password rules, rate limiters
llm.py              The only code that calls Gemini: rate limit, timeout, retries, token logging, spend cap
pricing.py          Dated price table, so costs are actual, not estimated
prompts.py          Every prompt and every fixed reply, in one place
chunker.py          Splits the Knowledge Base by headings
ingest.py           Builds the Knowledge Base index (re-run safe)
db.py               Database models and the cost-log hook
config.py           Reads .env: the only place secrets are touched
static/             Chat page (index.html, app.js, style.css) and dashboard (admin.html, admin.js, admin.css)
eval/               The 30 evaluation questions and the latest results
scripts/            Command-line tools (see "Useful commands")
samples/            Made-up resumes for testing
knowledge_base.md   The Alumnx overview document: the only source of truth for answers
render.yaml         Render deployment blueprint
```

**Technology:** Python 3.10 · FastAPI + Uvicorn · LangGraph · Gemini 3.1 Flash-Lite and gemini-embedding-001
through the Alumnx proxy · PostgreSQL + pgvector on Supabase · SQLAlchemy · Alumnx Jobs MCP · pypdf and
python-docx · plain HTML, CSS and JavaScript · Chart.js (self-hosted) · Render.

## 11. Limitations and next steps

- The answers are only as fresh as `knowledge_base.md`. When Alumnx updates the source document, re-export
  it (`scripts/clean_kb.py`) and re-run `python ingest.py`.
- The Alumnx Jobs portal lists mostly AI and Python roles, so resumes from other fields often get "stretch"
  roles; the assistant says so openly instead of overselling.
- Rate limits live in the server's memory: right for one server, but several servers would need a shared
  store such as Redis.
- No e-mail verification or password reset, because there is no e-mail system in scope.
- Possible next steps: hybrid keyword + vector search, streaming replies, and a WhatsApp Business channel
  using the same back end.

---

Built for the Alumnx AI Labs FDE Talent Hunt. The Knowledge Base content belongs to Alumnx AI Labs.
