"use strict";
/* Alumnx AI Labs Assistant: front-end logic. Vanilla JS, no framework, no build step.
   Safety: all message text is inserted with textContent / text nodes, never innerHTML,
   so a message containing HTML or script can never run as code. */
(function () {
  const $ = (id) => document.getElementById(id);
  const el = {
    auth: $("auth"), app: $("app"), authForm: $("auth-form"), authUser: $("auth-username"),
    authPass: $("auth-password"), authError: $("auth-error"), authSubmit: $("auth-submit"),
    tabLogin: $("tab-login"), tabRegister: $("tab-register"),
    sidebar: $("sidebar"), scrim: $("scrim"), convList: $("conv-list"), newChat: $("new-chat-btn"),
    logout: $("logout-btn"), userName: $("user-name"), userInitial: $("user-initial"), menu: $("menu-btn"),
    messages: $("messages"), composer: $("composer"), input: $("input"), send: $("send-btn"),
    attach: $("attach-btn"), usagePill: $("usage-pill"), usagePop: $("usage-pop"), toast: $("toast"),
    fileInput: $("file-input"),
  };

  const MAX_RESUME_BYTES = 5 * 1024 * 1024;   // same limit as the server (it checks again)

  const S = {
    mode: "login",          // login | register
    user: null,
    conversations: [],
    currentId: null,        // null = a new chat that has no messages yet
    messages: [],
    totals: null,
    sending: false,
    busyLabel: null,        // extra line under the typing dots (used while a resume is analysed)
    notice: null,           // {text, error} shown at the bottom of the chat
    openDetails: new Set(), // assistant message ids whose token/cost details are expanded
  };

  const STEP_LABELS = {
    router: "Router", embed_query: "Embed question", answer: "Answer", resume_parse: "Resume parser",
    job_ranker: "Job ranker", followup: "Follow-up", sentiment: "Sentiment",
  };
  const SUGGESTIONS = [
    "What programs does Alumnx offer?",
    "What is the fee for the Standard Accelerator?",
    "When is the next cohort?",
    "How do I become an FDE?",
  ];
  // Offered under a fresh set of job recommendations.
  const JOB_FOLLOWUPS = [
    "Which of these jobs fits me best?",
    "What skills should I learn first?",
    "How do I improve my resume for these roles?",
  ];
  const FIT_LABELS = { strong: "Strong match", good: "Good match", stretch: "Stretch role" };

  // ---------------------------------------------------------------------------------- helpers
  async function api(path, options) {
    options = options || {};
    let res;
    try {
      res = await fetch(path, {
        method: options.method || "GET",
        // For a file upload (options.form) the browser sets the multipart Content-Type itself.
        headers: options.body ? { "Content-Type": "application/json" } : {},
        body: options.form ? options.form : options.body ? JSON.stringify(options.body) : undefined,
        credentials: "same-origin",
      });
    } catch (e) {
      throw new Error("Can't reach the server. Check your connection and try again.");
    }
    let data = null;
    try { data = await res.json(); } catch (e) { /* no JSON body */ }
    if (!res.ok) {
      if (res.status === 401 && !path.startsWith("/api/auth/")) showAuth("Your session expired. Please log in again.");
      const err = new Error((data && data.detail) || "Something went wrong. Please try again.");
      err.status = res.status;
      throw err;
    }
    return data;
  }

  const fmtNum = (n) => Number(n || 0).toLocaleString("en-IN");
  const fmtInr = (x) => "₹" + x.toFixed(x >= 1 ? 2 : x >= 0.01 ? 3 : 4);
  const fmtUsd = (x) => "$" + x.toFixed(x >= 0.01 ? 4 : 5);
  const fmtTime = (iso) => new Date(iso).toLocaleTimeString([], { hour: "numeric", minute: "2-digit" });
  const fmtDate = (iso) => new Date(iso).toLocaleDateString("en-US", { month: "short", day: "numeric", year: "numeric" });
  function fmtListTime(iso) {
    const d = new Date(iso), now = new Date();
    return d.toDateString() === now.toDateString()
      ? fmtTime(iso)
      : d.toLocaleDateString("en-US", { month: "short", day: "numeric" });
  }

  function toast(text) {
    el.toast.textContent = text;
    el.toast.classList.remove("hidden");
    clearTimeout(toast.t);
    toast.t = setTimeout(() => el.toast.classList.add("hidden"), 3200);
  }

  function make(tag, className, text) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined) node.textContent = text;
    return node;
  }

  // Turn URLs, e-mails and alumnx.com into links, safely (text nodes + anchors, no innerHTML).
  const LINK_RE = /(https?:\/\/[^\s<>"']+|[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}|(?:www\.)?alumnx\.com(?:\/[^\s<>"']*)?)/gi;
  function appendRichText(parent, text) {
    let last = 0;
    for (const m of text.matchAll(LINK_RE)) {
      const raw = m[0].replace(/[.,;:!?)]+$/, "");       // keep trailing punctuation out of the link
      if (m.index > last) parent.append(text.slice(last, m.index));
      const a = make("a", "", raw);
      a.href = raw.includes("@") ? "mailto:" + raw : /^https?:/i.test(raw) ? raw : "https://" + raw;
      a.target = "_blank";
      a.rel = "noopener noreferrer";
      parent.append(a);
      last = m.index + raw.length;
    }
    if (last < text.length) parent.append(text.slice(last));
  }

  // ---------------------------------------------------------------------------------- rendering
  function fmtSize(bytes) {
    return bytes >= 1048576 ? (bytes / 1048576).toFixed(1) + " MB" : Math.max(1, Math.round(bytes / 1024)) + " KB";
  }

  // Only real https links on alumnx.com get a clickable link (the server checks too).
  function safeJobUrl(link) {
    try {
      const u = new URL(link);
      const ok = u.protocol === "https:" && (u.hostname === "alumnx.com" || u.hostname.endsWith(".alumnx.com"));
      return ok ? u.href : null;
    } catch (e) { return null; }
  }

  // The user's "file sent" bubble: a PDF / DOC tile with name and size, like WhatsApp.
  function fileBody(m) {
    const p = m.payload || {};
    const box = make("div", "file");
    const type = (p.type || "").toLowerCase() === "pdf" ? "pdf" : "doc";
    box.append(make("div", "file-icon " + type, type === "pdf" ? "PDF" : "DOC"));
    const info = make("div", "file-info");
    info.append(make("div", "file-name", p.filename || m.content));
    info.append(make("div", "file-sub", (type === "pdf" ? "PDF" : "Word") + (p.size ? " · " + fmtSize(p.size) : "")));
    box.append(info);
    return box;
  }

  function jobCard(c) {
    const url = safeJobUrl(c.link);
    const card = make("div", "job-card");
    const head = make("div", "job-head");
    head.append(make("span", "job-rank", String(c.rank)));
    const titleBox = make("div", "job-titlebox");
    const title = make(url ? "a" : "span", "job-title", c.title);
    if (url) { title.href = url; title.target = "_blank"; title.rel = "noopener noreferrer"; }
    titleBox.append(title);
    const where = (c.locations || []).join(", ");
    const sub = [c.company, where, c.mode, c.experience].filter(Boolean).join("  ·  ");
    if (sub) titleBox.append(make("div", "job-sub", sub));
    head.append(titleBox);
    if (FIT_LABELS[c.fit]) head.append(make("span", "fit fit-" + c.fit, FIT_LABELS[c.fit]));
    card.append(head);
    if (c.why_it_fits) {
      const why = make("div", "job-why");
      why.append(make("b", "", "Why it fits: "), c.why_it_fits);
      card.append(why);
    }
    if (c.skills_to_add && c.skills_to_add.length) {
      const add = make("div", "job-add");
      add.append(make("b", "", "Skills to add: "));
      c.skills_to_add.forEach((s) => add.append(make("span", "skill-chip", s)));
      card.append(add);
    }
    if (url) {
      const view = make("a", "job-view", "View job ↗");
      view.href = url; view.target = "_blank"; view.rel = "noopener noreferrer";
      card.append(view);
    }
    return card;
  }

  // ---- feedback buttons: the user's own rating of a reply (saved as "Human-Provided" feedback) ----
  const FEEDBACK = [["happy", "😊", "Happy"], ["neutral", "😐", "Neutral"], ["not_happy", "🙁", "Not happy"]];

  function feedbackButtons(m) {
    const group = make("div", "fb-group");
    group.setAttribute("role", "group");
    group.setAttribute("aria-label", "Rate this reply");
    FEEDBACK.forEach(([value, icon, label]) => {
      const active = m.feedback === value;
      const b = make("button", "fb" + (active ? " active" : ""), icon);
      b.type = "button";
      b.title = label;
      b.setAttribute("aria-label", label);
      b.setAttribute("aria-pressed", active ? "true" : "false");
      b.addEventListener("click", () => rate(m, active ? null : value));   // tapping the chosen one again clears it
      group.append(b);
    });
    return group;
  }

  async function rate(m, value) {
    const before = m.feedback;
    m.feedback = value;                       // show the choice immediately, undo if the server refuses
    renderMessages(false);
    try {
      await api("/api/messages/" + m.id + "/feedback", { method: "PUT", body: { value } });
      if (value) toast("Thanks for your feedback!");
    } catch (err) {
      m.feedback = before;
      renderMessages(false);
      if (err.status !== 401) toast(err.message);
    }
  }

  function bubbleRow(m) {
    const row = make("div", "row " + (m.role === "user" ? "out" : "in"));
    const bubble = make("div", "bubble" + (m.kind === "file" ? " file-bubble" : ""));
    let body;
    if (m.kind === "file") {
      body = fileBody(m);
    } else {
      body = make("div", "text");
      appendRichText(body, m.content);
    }
    const meta = make("div", "meta");
    meta.append(make("span", "", fmtTime(m.created_at)));
    if (m.role === "user") meta.append(make("span", "ticks" + (m.pending ? " pending" : ""), m.pending ? "✓" : "✓✓"));
    bubble.append(body, meta);
    row.append(bubble);

    if (m.kind === "jobs" && m.payload && Array.isArray(m.payload.cards) && m.payload.cards.length) {
      const list = make("div", "job-list");
      m.payload.cards.forEach((c) => list.append(jobCard(c)));
      row.append(list);
    }

    if (m.role === "assistant") {
      const bar = make("div", "action-bar");
      bar.append(feedbackButtons(m));
      const hasUsage = m.usage && m.usage.steps && m.usage.steps.length;
      if (hasUsage) {
        const btn = make("button", "usage-btn",
          `ⓘ ${fmtNum(m.usage.input_tokens)} in · ${fmtNum(m.usage.output_tokens)} out · ${fmtInr(m.usage.cost_inr)}`);
        btn.type = "button";
        btn.title = "Tokens and cost for this question";
        btn.addEventListener("click", () => {
          if (S.openDetails.has(m.id)) S.openDetails.delete(m.id); else S.openDetails.add(m.id);
          renderMessages(false);
        });
        bar.append(btn);
      }
      row.append(bar);
      if (hasUsage && S.openDetails.has(m.id)) row.append(usageDetails(m));
    }
    return row;
  }

  function usageTable(usage) {
    const table = make("table", "usage");
    const head = make("tr");
    ["Step", "In", "Out", "Cost"].forEach((h, i) => head.append(make("th", i ? "num" : "", h)));
    table.append(head);
    usage.steps.forEach((s) => {
      const tr = make("tr");
      const est = s.estimated ? "~" : "";
      tr.append(make("td", "", STEP_LABELS[s.step] || s.step), make("td", "num", est + fmtNum(s.input_tokens)),
        make("td", "num", fmtNum(s.output_tokens)), make("td", "num", fmtInr(s.cost_inr)));
      table.append(tr);
    });
    const total = make("tr", "total");
    total.append(make("td", "", "Total"), make("td", "num", fmtNum(usage.input_tokens)),
      make("td", "num", fmtNum(usage.output_tokens)), make("td", "num", fmtInr(usage.cost_inr)));
    table.append(total);
    return table;
  }

  function usageDetails(m) {
    const box = make("div", "usage-details");
    box.append(usageTable(m.usage));
    const anyEstimated = m.usage.steps.some((s) => s.estimated);
    box.append(make("div", "sources", "Estimated cost in USD: " + fmtUsd(m.usage.cost_usd) +
      (anyEstimated ? "  (~ = estimated tokens)" : "")));
    const p = m.payload || {};
    if (p.sources && p.sources.length) {
      const names = [];
      p.sources.forEach((s) => {
        const short = s.section.split(" > ").slice(-2).join(" › ");
        if (!names.includes(short)) names.push(short);
      });
      const line = make("div", "sources");
      line.append(make("b", "", "Answered from: "), names.join("  •  "));
      if (p.used_fallback) line.append("  (weak match, so the About and Contact sections were added)");
      box.append(line);
    }
    return box;
  }

  function welcomeBlock(box) {
    box.append(make("div", "date-chip", fmtDate(new Date().toISOString())));
    const row = make("div", "row in");
    const bubble = make("div", "bubble");
    bubble.append(make("div", "text",
      "Hi! I'm the Alumnx AI Labs Assistant. Ask me about our programs, fees, cohorts, Vijender or AI careers. " +
      "You can also tap the paperclip to upload your resume and I'll find matching jobs."));
    row.append(bubble);
    const chips = make("div", "chips");
    SUGGESTIONS.forEach((q) => {
      const c = make("button", "chip", q);
      c.type = "button";
      c.addEventListener("click", () => send(q));
      chips.append(c);
    });
    const up = make("button", "chip chip-upload", "📎 Upload my resume to find jobs");
    up.type = "button";
    up.addEventListener("click", openFilePicker);
    chips.append(up);
    row.append(chips);
    box.append(row);
  }

  function renderMessages(scroll) {
    const box = el.messages;
    const keep = box.scrollTop;
    box.textContent = "";
    let lastDay = "";
    if (S.messages.length === 0) welcomeBlock(box);
    S.messages.forEach((m) => {
      const day = fmtDate(m.created_at);
      if (day !== lastDay) { box.append(make("div", "date-chip", day)); lastDay = day; }
      box.append(bubbleRow(m));
    });
    if (S.sending) {
      const row = make("div", "row in");
      const bubble = make("div", "bubble");
      const dots = make("div", "typing");
      dots.append(make("i"), make("i"), make("i"));
      bubble.append(dots);
      if (S.busyLabel) bubble.append(make("div", "busy-label", S.busyLabel));
      row.append(bubble);
      box.append(row);
    } else if (S.messages.length && S.messages[S.messages.length - 1].kind === "jobs") {
      // Right after job recommendations: one-tap follow-up questions.
      const last = S.messages[S.messages.length - 1];
      if (last.payload && last.payload.cards && last.payload.cards.length) {
        const chips = make("div", "chips");
        JOB_FOLLOWUPS.forEach((q) => {
          const c = make("button", "chip", q);
          c.type = "button";
          c.addEventListener("click", () => send(q));
          chips.append(c);
        });
        box.append(chips);
      }
    }
    if (S.notice) box.append(make("div", "system-note" + (S.notice.error ? " error" : ""), S.notice.text));
    if (scroll === false) box.scrollTop = keep; else box.scrollTop = box.scrollHeight;
    renderUsagePill();
  }

  function renderUsagePill() {
    const t = S.totals;
    if (!t || !t.queries) { el.usagePill.classList.add("hidden"); el.usagePop.classList.add("hidden"); return; }
    el.usagePill.textContent = `ⓘ ${fmtNum(t.input_tokens + t.output_tokens)} tokens · ${fmtInr(t.cost_inr)}`;
    el.usagePill.classList.remove("hidden");
    el.usagePop.textContent = "";
    el.usagePop.append(make("h3", "", `This conversation: ${t.queries} question${t.queries === 1 ? "" : "s"}`));
    el.usagePop.append(usageTable(t));
    el.usagePop.append(make("div", "sources", "Estimated cost in USD: " + fmtUsd(t.cost_usd)));
  }

  function renderConversations() {
    el.convList.textContent = "";
    if (!S.conversations.length) {
      el.convList.append(make("li", "conv-empty", "No conversations yet. Say hello!"));
      return;
    }
    S.conversations.forEach((c) => {
      const li = make("li", "conv" + (c.id === S.currentId ? " active" : ""));
      const top = make("div", "conv-top");
      top.append(make("div", "conv-title", c.title), make("div", "conv-time", fmtListTime(c.updated_at)));
      li.append(top, make("div", "conv-preview", c.preview || ""));
      li.addEventListener("click", () => openConversation(c.id));
      el.convList.append(li);
    });
  }

  // ---------------------------------------------------------------------------------- actions
  function closeSidebar() { el.sidebar.classList.remove("open"); el.scrim.classList.add("hidden"); }

  async function refreshConversations() {
    const data = await api("/api/conversations");
    S.conversations = data.conversations;
    renderConversations();
  }

  async function openConversation(id) {
    if (S.sending) { toast("Please wait for the reply first."); return; }
    try {
      const data = await api("/api/conversations/" + id);
      S.currentId = id;
      S.messages = data.messages;
      S.totals = data.totals;
      S.notice = null;
      renderConversations();
      renderMessages();
      closeSidebar();
    } catch (err) { toast(err.message); }
  }

  function newChat() {
    if (S.sending) { toast("Please wait for the reply first."); return; }
    S.currentId = null; S.messages = []; S.totals = null; S.notice = null;
    renderConversations();
    renderMessages();
    closeSidebar();
    el.input.focus();
  }

  function setBusy(busy) {
    S.sending = busy;
    el.send.disabled = busy;
    el.attach.disabled = busy;
    if (!busy) S.busyLabel = null;
  }

  // ---- resume upload ----
  function openFilePicker() {
    if (S.sending) { toast("Please wait for the reply first."); return; }
    el.fileInput.click();                     // straight to the picker, like WhatsApp
  }

  // Quick checks in the browser so a wrong file fails instantly (the server checks everything again).
  function checkResumeFile(file) {
    const name = (file.name || "").toLowerCase();
    if (name.endsWith(".doc")) return "Old .doc files aren't supported. Please save it as .docx or PDF and try again.";
    if (!name.endsWith(".pdf") && !name.endsWith(".docx")) return "Please upload a PDF or Word (.docx) resume.";
    if (file.size === 0) return "That file is empty.";
    if (file.size > MAX_RESUME_BYTES) return "That file is too large. Please upload a resume under 5 MB.";
    return null;
  }

  async function uploadResume(file) {
    if (!file || S.sending) return;
    const problem = checkResumeFile(file);
    if (problem) { S.notice = { text: problem, error: true }; renderMessages(); return; }
    S.notice = null;
    const type = file.name.toLowerCase().endsWith(".pdf") ? "pdf" : "docx";
    S.messages.push({
      id: "pending", role: "user", kind: "file", content: file.name, created_at: new Date().toISOString(),
      pending: true, payload: { filename: file.name, size: file.size, type },
    });
    S.busyLabel = "Reading your resume and searching Alumnx Jobs… about 10 seconds. Your file is deleted right after reading.";
    setBusy(true);
    renderMessages();
    try {
      const form = new FormData();
      form.append("file", file);
      if (S.currentId) form.append("conversation_id", S.currentId);
      const data = await api("/api/resume", { method: "POST", form });
      S.currentId = data.conversation.id;
      S.messages = S.messages.filter((m) => m.id !== "pending");
      S.messages.push(data.user_message, data.assistant_message);
      S.totals = data.totals;
      await refreshConversations();
    } catch (err) {
      S.messages = S.messages.filter((m) => m.id !== "pending");
      if (err.status !== 401) S.notice = { text: err.message, error: true };
    } finally {
      setBusy(false);
      renderMessages();
    }
  }

  function autosize() {
    el.input.style.height = "auto";
    el.input.style.height = Math.min(el.input.scrollHeight, 120) + "px";
  }

  async function send(raw) {
    const text = (raw || "").trim();
    if (!text || S.sending) return;
    S.notice = null;
    el.input.value = "";
    autosize();
    S.messages.push({ id: "pending", role: "user", content: text, created_at: new Date().toISOString(), pending: true });
    setBusy(true);
    renderMessages();
    try {
      const data = await api("/api/chat", { method: "POST", body: { conversation_id: S.currentId, text } });
      S.currentId = data.conversation.id;
      S.messages = S.messages.filter((m) => m.id !== "pending");
      S.messages.push(data.user_message, data.assistant_message);
      S.totals = data.totals;
      await refreshConversations();
    } catch (err) {
      S.messages = S.messages.filter((m) => m.id !== "pending");
      if (err.status !== 401) {
        S.notice = { text: err.message, error: true };
        el.input.value = text;      // give the text back so nothing is lost
        autosize();
      }
    } finally {
      setBusy(false);
      renderMessages();
      el.input.focus();
    }
  }

  // ---------------------------------------------------------------------------------- auth
  function setMode(mode) {
    S.mode = mode;
    el.tabLogin.classList.toggle("active", mode === "login");
    el.tabRegister.classList.toggle("active", mode === "register");
    el.authSubmit.textContent = mode === "login" ? "Log in" : "Create account";
    el.authPass.autocomplete = mode === "login" ? "current-password" : "new-password";
    el.authError.textContent = "";
  }

  function showAuth(message) {
    S.user = null; S.conversations = []; S.currentId = null; S.messages = []; S.totals = null;
    el.app.classList.add("hidden");
    el.auth.classList.remove("hidden");
    setMode("login");
    if (message) el.authError.textContent = message;
    el.authUser.focus();
  }

  async function enterApp(username) {
    S.user = username;
    el.userName.textContent = username;
    el.userInitial.textContent = username.charAt(0);
    el.auth.classList.add("hidden");
    el.app.classList.remove("hidden");
    await refreshConversations();
    if (S.conversations.length) await openConversation(S.conversations[0].id); else newChat();
    el.input.focus();
  }

  async function submitAuth(e) {
    e.preventDefault();
    el.authError.textContent = "";
    el.authSubmit.disabled = true;
    try {
      const path = S.mode === "login" ? "/api/auth/login" : "/api/auth/register";
      const data = await api(path, { method: "POST", body: { username: el.authUser.value, password: el.authPass.value } });
      el.authPass.value = "";
      await enterApp(data.username);
    } catch (err) {
      el.authError.textContent = err.message;
    } finally {
      el.authSubmit.disabled = false;
    }
  }

  // ---------------------------------------------------------------------------------- wiring
  el.tabLogin.addEventListener("click", () => setMode("login"));
  el.tabRegister.addEventListener("click", () => setMode("register"));
  el.authForm.addEventListener("submit", submitAuth);
  el.composer.addEventListener("submit", (e) => { e.preventDefault(); send(el.input.value); });
  el.input.addEventListener("input", autosize);
  el.input.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey && !e.isComposing) { e.preventDefault(); el.composer.requestSubmit(); }
  });
  el.newChat.addEventListener("click", newChat);
  el.attach.addEventListener("click", openFilePicker);
  el.fileInput.addEventListener("change", () => {
    const file = el.fileInput.files && el.fileInput.files[0];
    el.fileInput.value = "";                   // so choosing the same file again still fires "change"
    uploadResume(file);
  });
  el.menu.addEventListener("click", () => { el.sidebar.classList.add("open"); el.scrim.classList.remove("hidden"); });
  el.scrim.addEventListener("click", closeSidebar);
  el.usagePill.addEventListener("click", (e) => { e.stopPropagation(); el.usagePop.classList.toggle("hidden"); });
  document.addEventListener("click", (e) => {
    if (!el.usagePop.contains(e.target) && e.target !== el.usagePill) el.usagePop.classList.add("hidden");
  });
  el.logout.addEventListener("click", async () => {
    try { await api("/api/auth/logout", { method: "POST" }); } catch (e) { /* log out locally anyway */ }
    showAuth();
  });

  (async function init() {
    try {
      const me = await api("/api/auth/me");
      await enterApp(me.username);
    } catch (e) {
      showAuth();
    }
  })();
})();
