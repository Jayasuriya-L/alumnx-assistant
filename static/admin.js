"use strict";
/* Admin dashboard logic. Vanilla JS + Chart.js (served from /static/vendor, no CDN).
   Safety: all text goes in through textContent / text nodes, never innerHTML. */
(function () {
  const $ = (id) => document.getElementById(id);

  // One validated palette (see admin.css). Text always wears the ink colours, never a series colour.
  const INK = "#191919", INK2 = "#666666", GRID = "#e7e7e7", SURFACE = "#ffffff";
  const BLUE = "#257de0", ORANGE = "#f47230", GOOD = "#0aac23", MID = "#9c9c9c", BAD = "#dc3c3d";
  const SENT_KEYS = ["happy", "neutral", "not_happy"];
  const SENT = {
    happy: { label: "Happy", icon: "😊", color: GOOD },
    neutral: { label: "Neutral", icon: "😐", color: MID },
    not_happy: { label: "Not happy", icon: "🙁", color: BAD },
  };
  const STEP_LABELS = {
    router: "Router", embed_query: "Embed question", answer: "Answer", resume_parse: "Resume parser",
    job_ranker: "Job ranker", followup: "Follow-up", sentiment: "Sentiment", embed_doc: "KB embedding",
  };
  const S = { period: "7d", charts: {}, evaluating: false };

  // ------------------------------------------------------------------------------------ helpers
  const fmt = (n) => Number(n || 0).toLocaleString("en-IN");
  const inr = (x) => "₹" + Number(x || 0).toFixed(x >= 100 ? 2 : x >= 1 ? 3 : 4);
  const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
  const when = (iso) => new Date(iso).toLocaleString("en-IN", {
    day: "numeric", month: "short", hour: "numeric", minute: "2-digit", timeZone: "Asia/Kolkata",
  });
  const dayLabel = (iso) => new Date(iso + "T00:00:00").toLocaleDateString("en-US", { month: "short", day: "numeric" });

  function make(tag, className, text) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined) node.textContent = text;
    return node;
  }

  async function api(path, options) {
    options = options || {};
    let res;
    try {
      res = await fetch(path, {
        method: options.method || "GET",
        headers: options.body ? { "Content-Type": "application/json" } : {},
        body: options.body ? JSON.stringify(options.body) : undefined,
        credentials: "same-origin",
      });
    } catch (e) { throw new Error("Can't reach the server."); }
    let data = null;
    try { data = await res.json(); } catch (e) { /* no body */ }
    if (!res.ok) {
      const err = new Error((data && data.detail) || "Something went wrong.");
      err.status = res.status;
      if (res.status === 401 && path !== "/api/admin/login" && path !== "/api/admin/me") showLogin();
      throw err;
    }
    return data;
  }

  function setStatus(text) { $("status").textContent = text; }

  // ------------------------------------------------------------------------------------ chart helpers
  Chart.defaults.font.family = 'system-ui, -apple-system, "Segoe UI", Roboto, sans-serif';
  Chart.defaults.font.size = 12;
  Chart.defaults.color = INK2;
  Chart.defaults.borderColor = GRID;

  // Draws one number at the end of each bar (the value at the tip), in ink colour.
  const tipLabels = {
    id: "tipLabels",
    afterDatasetsDraw(chart, _args, opts) {
      if (!opts || !opts.enabled) return;
      const ctx = chart.ctx;
      ctx.save();
      ctx.font = '600 12px system-ui, sans-serif';
      ctx.fillStyle = INK;
      chart.data.datasets.forEach((ds, di) => {
        chart.getDatasetMeta(di).data.forEach((bar, i) => {
          const v = ds.data[i];
          if (!v) return;
          const text = opts.format ? opts.format(v) : String(v);
          if (chart.options.indexAxis === "y") {
            ctx.textAlign = "left"; ctx.textBaseline = "middle"; ctx.fillText(text, bar.x + 6, bar.y);
          } else {
            ctx.textAlign = "center"; ctx.textBaseline = "bottom"; ctx.fillText(text, bar.x, bar.y - 4);
          }
        });
      });
      ctx.restore();
    },
  };

  function draw(key, canvasId, config) {
    if (S.charts[key]) S.charts[key].destroy();
    config.plugins = (config.plugins || []).concat([tipLabels]);
    config.options = Object.assign({ responsive: true, maintainAspectRatio: false, animation: { duration: 250 } }, config.options);
    S.charts[key] = new Chart($(canvasId).getContext("2d"), config);
  }

  // Shows a message instead of an empty plot when there is nothing to draw.
  function setEmpty(canvasId, isEmpty, message) {
    const canvas = $(canvasId);
    const wrap = canvas.parentElement;
    let note = wrap.querySelector(".empty");
    if (isEmpty && !note) { note = make("div", "empty", message || "No data yet."); wrap.append(note); }
    if (note) { note.textContent = message || "No data yet."; note.classList.toggle("hidden", !isEmpty); }
    canvas.classList.toggle("hidden", isEmpty);
  }

  function fillTable(table, headers, rows, totalRow) {
    table.textContent = "";
    const head = make("tr");
    headers.forEach((h, i) => head.append(make("th", i ? "num" : "", h)));
    const thead = make("thead"); thead.append(head);
    const tbody = make("tbody");
    rows.concat(totalRow ? [totalRow] : []).forEach((r, idx) => {
      const tr = make("tr", totalRow && idx === rows.length ? "total" : "");
      r.forEach((cell, i) => tr.append(make("td", i ? "num" : "", String(cell))));
      tbody.append(tr);
    });
    table.append(thead, tbody);
  }

  const linearScale = (extra) => Object.assign({
    beginAtZero: true, grid: { color: GRID, drawTicks: false }, border: { display: false },
    ticks: { color: INK2, precision: 0, padding: 6 },
  }, extra || {});

  // ------------------------------------------------------------------------------------ rendering
  function renderKpis(d) {
    const k = d.kpis, src = d.sentiment.source_counts;
    $("k-conv").textContent = fmt(k.conversations);
    $("k-conv-sub").textContent = `${fmt(src.human)} human-rated · ${fmt(src.ai)} AI-judged`;
    $("k-queries").textContent = fmt(k.queries);
    $("k-queries-sub").textContent = `${fmt(k.avg_tokens_per_query)} tokens per query`;
    $("k-tokens").textContent = fmt(k.tokens);
    $("k-tokens-sub").textContent = `${fmt(k.input_tokens)} in · ${fmt(k.output_tokens)} out`;
    $("k-cost").textContent = inr(k.cost_inr);
    $("k-cost-sub").textContent = `$${k.cost_usd.toFixed(4)} · ${inr(k.avg_cost_per_conversation)} per conversation`;
  }

  function renderTypes(d) {
    const rows = d.categories.slice().sort((a, b) => b.count - a.count);
    const empty = rows.every((r) => !r.count);
    setEmpty("ch-types", empty, "No questions yet.");
    fillTable($("tb-types"), ["Type", "Questions"], rows.map((r) => [r.label, fmt(r.count)]));
    if (empty) { if (S.charts.types) { S.charts.types.destroy(); delete S.charts.types; } return; }
    draw("types", "ch-types", {
      type: "bar",
      data: { labels: rows.map((r) => r.label), datasets: [{
        data: rows.map((r) => r.count), backgroundColor: BLUE, barThickness: 18, maxBarThickness: 24,
        borderRadius: { topRight: 4, bottomRight: 4, topLeft: 0, bottomLeft: 0 }, borderSkipped: false,
      }] },
      options: {
        indexAxis: "y", layout: { padding: { right: 36 } },
        plugins: { legend: { display: false }, tipLabels: { enabled: true, format: fmt } },
        scales: { x: linearScale(), y: { grid: { display: false }, border: { color: GRID }, ticks: { color: INK } } },
      },
    });
  }

  function renderSentiment(d) {
    const o = d.sentiment.overall, total = SENT_KEYS.reduce((a, k) => a + o[k], 0);
    setEmpty("ch-sent", total === 0, "No rated conversations yet.");
    const legend = $("lg-sent");
    legend.textContent = "";
    SENT_KEYS.forEach((k) => {
      const li = make("li");
      const sw = make("span", "sw"); sw.style.background = SENT[k].color;
      li.append(sw, make("span", "", `${SENT[k].icon} ${SENT[k].label}`), make("span", "n", fmt(o[k])),
        make("span", "pct", total ? Math.round((100 * o[k]) / total) + "%" : "–"));
      legend.append(li);
    });
    const un = make("li");
    const sw = make("span", "sw"); sw.style.background = "#e0e0e0";
    un.append(sw, make("span", "", "Not rated yet"), make("span", "n", fmt(d.sentiment.unrated)), make("span", "pct", ""));
    legend.append(un);
    fillTable($("tb-sent"), ["Sentiment", "Conversations"],
      SENT_KEYS.map((k) => [`${SENT[k].icon} ${SENT[k].label}`, fmt(o[k])]).concat([["Not rated yet", fmt(d.sentiment.unrated)]]));
    if (total === 0) { if (S.charts.sent) { S.charts.sent.destroy(); delete S.charts.sent; } return; }
    draw("sent", "ch-sent", {
      type: "doughnut",
      data: { labels: SENT_KEYS.map((k) => SENT[k].label), datasets: [{
        data: SENT_KEYS.map((k) => o[k]), backgroundColor: SENT_KEYS.map((k) => SENT[k].color),
        borderColor: SURFACE, borderWidth: 2, hoverOffset: 4,
      }] },
      options: { cutout: "62%", plugins: { legend: { display: false } } },
    });
  }

  function renderSource(d) {
    const s = d.sentiment, c = s.source_counts;
    $("src-line").textContent =
      `${fmt(c.human)} conversation${c.human === 1 ? "" : "s"} rated with the buttons (Human-Provided) · ` +
      `${fmt(c.ai)} judged by the sentiment agent (AI-Evaluated) · ${fmt(c.none)} not rated yet`;
    const legend = $("lg-src");
    legend.textContent = "";
    [["Human-Provided", BLUE], ["AI-Evaluated", ORANGE]].forEach(([name, color]) => {
      const li = make("li"); const sw = make("span", "sw"); sw.style.background = color;
      li.append(sw, make("span", "", name)); legend.append(li);
    });
    const empty = c.human + c.ai === 0;
    setEmpty("ch-src", empty, "No rated conversations yet.");
    fillTable($("tb-src"), ["Sentiment", "Human-Provided", "AI-Evaluated"],
      SENT_KEYS.map((k) => [`${SENT[k].icon} ${SENT[k].label}`, fmt(s.human[k]), fmt(s.ai[k])]));
    if (empty) { if (S.charts.src) { S.charts.src.destroy(); delete S.charts.src; } return; }
    draw("src", "ch-src", {
      type: "bar",
      data: { labels: SENT_KEYS.map((k) => `${SENT[k].icon} ${SENT[k].label}`), datasets: [
        { label: "Human-Provided", data: SENT_KEYS.map((k) => s.human[k]), backgroundColor: BLUE },
        { label: "AI-Evaluated", data: SENT_KEYS.map((k) => s.ai[k]), backgroundColor: ORANGE },
      ].map((ds) => Object.assign(ds, {
        maxBarThickness: 24, borderRadius: { topLeft: 4, topRight: 4, bottomLeft: 0, bottomRight: 0 }, borderSkipped: false,
      })) },
      options: {
        layout: { padding: { top: 18 } },
        plugins: { legend: { display: false }, tipLabels: { enabled: true, format: fmt } },
        scales: { x: { grid: { display: false }, border: { color: GRID }, ticks: { color: INK } }, y: linearScale() },
      },
    });
  }

  function renderSteps(d) {
    const rows = d.steps.map((x) => ({ ...x, label: STEP_LABELS[x.step] || x.step }));
    const empty = rows.length === 0;
    setEmpty("ch-steps", empty, "No calls logged yet.");
    const tin = rows.reduce((a, x) => a + x.input_tokens, 0), tout = rows.reduce((a, x) => a + x.output_tokens, 0);
    const tc = rows.reduce((a, x) => a + x.cost_inr, 0), tn = rows.reduce((a, x) => a + x.calls, 0);
    fillTable($("tb-steps"), ["Step", "Calls", "Tokens in", "Tokens out", "Cost"],
      rows.map((x) => [x.label, fmt(x.calls), fmt(x.input_tokens), fmt(x.output_tokens), inr(x.cost_inr)]),
      ["Total", fmt(tn), fmt(tin), fmt(tout), inr(tc)]);
    if (empty) { if (S.charts.steps) { S.charts.steps.destroy(); delete S.charts.steps; } return; }
    draw("steps", "ch-steps", {
      type: "bar",
      data: { labels: rows.map((x) => x.label), datasets: [{
        data: rows.map((x) => x.cost_inr), backgroundColor: BLUE, barThickness: 16, maxBarThickness: 24,
        borderRadius: { topRight: 4, bottomRight: 4, topLeft: 0, bottomLeft: 0 }, borderSkipped: false,
      }] },
      options: {
        indexAxis: "y", layout: { padding: { right: 56 } },
        plugins: { legend: { display: false }, tipLabels: { enabled: true, format: inr },
          tooltip: { callbacks: { label: (c) => ` ${inr(c.parsed.x)} · ${fmt(rows[c.dataIndex].input_tokens + rows[c.dataIndex].output_tokens)} tokens` } } },
        scales: {
          x: linearScale({ ticks: { color: INK2, callback: (v) => "₹" + v, maxTicksLimit: 5 } }),
          y: { grid: { display: false }, border: { color: GRID }, ticks: { color: INK } },
        },
      },
    });
  }

  function lineChart(key, canvasId, tableId, d, field, color, fillColor, valueFmt, yTitle) {
    const days = d.trend;
    fillTable($(tableId), ["Date", yTitle], days.map((x) => [dayLabel(x.date), valueFmt(x[field])]));
    const hasData = days.some((x) => x[field] > 0);
    setEmpty(canvasId, !hasData, "No activity in this period.");
    if (!hasData) { if (S.charts[key]) { S.charts[key].destroy(); delete S.charts[key]; } return; }
    draw(key, canvasId, {
      type: "line",
      data: { labels: days.map((x) => dayLabel(x.date)), datasets: [{
        data: days.map((x) => x[field]), borderColor: color, backgroundColor: fillColor, fill: true, tension: 0.25,
        borderWidth: 2, pointRadius: days.length <= 14 ? 4 : 0, pointHoverRadius: 6, pointBackgroundColor: color,
        pointBorderColor: SURFACE, pointBorderWidth: 2,
      }] },
      options: {
        interaction: { mode: "index", intersect: false },
        plugins: { legend: { display: false }, tooltip: { callbacks: { label: (c) => " " + valueFmt(c.parsed.y) } } },
        scales: {
          x: { grid: { display: false }, border: { color: GRID }, ticks: { color: INK2, maxTicksLimit: 8, maxRotation: 0 } },
          y: linearScale({ ticks: { color: INK2, callback: (v) => valueFmt(v), maxTicksLimit: 5, precision: undefined } }),
        },
      },
    });
  }

  function sentimentBadge(sentiment, pending) {
    if (!sentiment) return make("span", "s-none", pending ? "⏳ Judging…" : "— Not rated");
    const s = SENT[sentiment];
    return make("span", "badge s-" + sentiment, `${s.icon} ${s.label}`);
  }
  function sourceChip(source) {
    if (source === "human") return make("span", "chip src-human", "Human-Provided");
    if (source === "ai") return make("span", "chip src-ai", "AI-Evaluated");
    return make("span", "s-none", "—");
  }

  function renderConversations(d) {
    $("conv-count").textContent = d.conversations_total > d.conversations.length
      ? `Showing ${d.conversations.length} of ${fmt(d.conversations_total)} · times in IST`
      : `${fmt(d.conversations_total)} total · times in IST`;
    const body = $("conv-table").querySelector("tbody");
    body.textContent = "";
    if (!d.conversations.length) {
      const tr = make("tr"); const td = make("td", "muted", "No conversations in this period yet.");
      td.colSpan = 9; tr.append(td); body.append(tr); return;
    }
    d.conversations.forEach((c) => {
      const tr = make("tr");
      tr.tabIndex = 0;
      const cell = (node, cls) => { const td = make("td", cls || ""); td.append(node); return td; };
      tr.append(
        make("td", "", when(c.updated_at)), make("td", "", c.user), make("td", "title", c.title),
        make("td", "num", fmt(c.queries)), cell(sentimentBadge(c.sentiment, c.pending)), cell(sourceChip(c.source)),
        make("td", "num", fmt(c.input_tokens)), make("td", "num", fmt(c.output_tokens)), make("td", "num", inr(c.cost_inr)));
      tr.addEventListener("click", () => openDetail(c.id));
      tr.addEventListener("keydown", (e) => { if (e.key === "Enter") openDetail(c.id); });
      body.append(tr);
    });
  }

  // One section failing (bad data, Chart.js hiccup, old browser) must not blank the rest of the page.
  function safely(name, fn) {
    try { fn(); } catch (err) { console.error("render error in", name, err); }
  }

  function renderAll(d) {
    safely("kpis", () => renderKpis(d));
    safely("types", () => renderTypes(d));
    safely("sentiment", () => renderSentiment(d));
    safely("source", () => renderSource(d));
    safely("steps", () => renderSteps(d));
    safely("tokens", () => lineChart("tokens", "ch-tokens", "tb-tokens", d, "tokens", BLUE, "rgba(37,125,224,0.10)", fmt, "Tokens"));
    safely("cost", () => lineChart("cost", "ch-cost", "tb-cost", d, "cost_inr", ORANGE, "rgba(244,114,48,0.10)", inr, "Cost"));
    safely("conversations", () => renderConversations(d));
  }

  // ------------------------------------------------------------------------------------ conversation detail
  async function openDetail(id) {
    try {
      const d = await api("/api/admin/conversations/" + id);
      $("d-title").textContent = d.title;
      const body = $("d-body");
      body.textContent = "";
      body.append(make("div", "muted", `${d.user} · started ${when(d.created_at)} IST`));
      body.append(make("h3", "", "Tokens and cost by step"));
      const table = make("table");
      fillTable(table, ["Step", "Calls", "Tokens in", "Tokens out", "Cost"],
        d.steps.map((x) => [STEP_LABELS[x.step] || x.step, fmt(x.calls), fmt(x.input_tokens), fmt(x.output_tokens), inr(x.cost_inr)]),
        ["Total", "", fmt(d.totals.input_tokens), fmt(d.totals.output_tokens), inr(d.totals.cost_inr)]);
      body.append(table);
      body.append(make("h3", "", "Messages"));
      d.messages.forEach((m) => {
        const box = make("div", "msg");
        box.append(make("div", "who", (m.role === "user" ? "User" : "Assistant") + " · " + when(m.created_at)));
        box.append(make("div", "txt", m.kind === "file" ? "📄 " + m.text : m.text));
        const tags = make("div", "tags");
        if (m.category) tags.append(make("span", "chip s-neutral", m.category.replace(/_/g, " ")));
        if (m.feedback) tags.append(make("span", "chip src-human", "Human-Provided"), sentimentBadge(m.feedback));
        if (m.ai_sentiment) {
          tags.append(make("span", "chip src-ai", "AI-Evaluated"), sentimentBadge(m.ai_sentiment));
          if (m.ai_reason) tags.append(make("span", "muted", "“" + m.ai_reason + "”"));
        }
        if (tags.childNodes.length) box.append(tags);
        if (m.debug) box.append(debugBlock(m.debug));
        body.append(box);
      });
      $("drawer").classList.remove("hidden");
      $("drawer-scrim").classList.remove("hidden");
      $("drawer").scrollTop = 0;
    } catch (err) { if (err.status !== 401) setStatus(err.message); }
  }
  // "How this reply was made": router decision, search, sections used, and code corrections.
  function debugBlock(d) {
    const box = make("div", "debug");
    const line = (label, value, cls) => {
      const row = make("div", cls || "");
      row.append(make("b", "", label + ": "), String(value));
      box.append(row);
    };
    if (d.intent) line("Route", d.intent);
    if (d.standalone_query) line("Router query", "“" + d.standalone_query + "”");
    if (d.search_query && d.search_query !== d.standalone_query) line("Searched", "“" + d.search_query + "”");
    if (d.top_similarity !== undefined) {
      line("Best match", Number(d.top_similarity).toFixed(3) + (d.used_fallback ? " (weak match: About + Contact added)" : ""));
    }
    if (d.sources && d.sources.length) {
      line("Sections", d.sources.map((s) => s.section.split(" > ").slice(-1)[0] +
        (s.similarity !== null && s.similarity !== undefined ? " (" + Number(s.similarity).toFixed(2) + ")" : " (fallback)")).join(" · "));
    }
    if (d.stats) {
      const s = d.stats;
      line("Portal", `found ${s.found ?? "-"} · unique ${s.unique ?? "-"} · paid ${s.paid ?? "-"} · right level ${s.level_fit ?? "-"}`);
    }
    if (d.trace) {
      const t = d.trace, fixes = [];
      if (t.ranker_failed) fixes.push("ranker failed, code ranking used");
      if (t.dropped_unknown_ids && t.dropped_unknown_ids.length) fixes.push("unknown job ids dropped: " + t.dropped_unknown_ids.join(", "));
      if (t.labels_lowered && t.labels_lowered.length) fixes.push("labels lowered: " + t.labels_lowered.join("; "));
      if (t.skipped_for_variety && t.skipped_for_variety.length) fixes.push("skipped for variety: " + t.skipped_for_variety.join("; "));
      if (t.topped_up) fixes.push(t.topped_up + " topped up from code ranking");
      line("Code corrections", fixes.length ? fixes.join(" | ") : "none");
    }
    if (d.notes && d.notes.length) line("Notes", d.notes.join("; "));
    if (d.error) line("Error", d.error, "debug-error");
    return box;
  }

  function closeDetail() { $("drawer").classList.add("hidden"); $("drawer-scrim").classList.add("hidden"); }

  // ------------------------------------------------------------------------------------ loading + AI sentiment
  async function load(skipEvaluate) {
    setStatus("Loading…");
    try {
      const d = await api("/api/admin/summary?period=" + S.period);
      renderAll(d);
      const time = new Date().toLocaleTimeString("en-IN", { hour: "numeric", minute: "2-digit", timeZone: "Asia/Kolkata" });
      setStatus(`Updated ${time} IST`);
      if (!skipEvaluate) evaluatePending(d);
    } catch (err) { if (err.status !== 401) setStatus(err.message); }
  }

  // Agent 6 runs here, not in the chat: judge every conversation that has no button press and no verdict yet.
  async function evaluatePending(d) {
    if (S.evaluating || !d.sentiment.pending) return;
    S.evaluating = true;
    try {
      let remaining = d.sentiment.pending, rounds = 0, progressed = false;
      while (remaining > 0 && rounds < 8) {
        setStatus(`Judging ${remaining} conversation${remaining === 1 ? "" : "s"} with the sentiment agent…`);
        const r = await api("/api/admin/evaluate", { method: "POST" });
        rounds++;
        if (r.budget_stopped) { setStatus("Spend limit reached, so some conversations were not judged."); break; }
        if (r.busy) { await sleep(2500); continue; }          // another tab is already judging: wait for it
        if (!r.evaluated) break;                              // no progress (errors): stop instead of looping
        progressed = true;
        remaining = r.remaining;
      }
      if (progressed) await load(true);                       // show the new verdicts
      else if (remaining > 0) setStatus("Some conversations could not be judged right now.");
    } catch (err) {
      if (err.status !== 401) setStatus(err.message);
    } finally { S.evaluating = false; }
  }

  // ------------------------------------------------------------------------------------ screens + wiring
  function showLogin() {
    $("dash").classList.add("hidden");
    $("login").classList.remove("hidden");
    $("login-user").focus();
  }
  function showDash() {
    $("login").classList.add("hidden");
    $("dash").classList.remove("hidden");
    load();
  }

  $("login-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    $("login-error").textContent = "";
    $("login-submit").disabled = true;
    try {
      await api("/api/admin/login", { method: "POST", body: { username: $("login-user").value, password: $("login-pass").value } });
      $("login-pass").value = "";
      showDash();
    } catch (err) { $("login-error").textContent = err.message; }
    finally { $("login-submit").disabled = false; }
  });
  $("logout").addEventListener("click", async () => {
    try { await api("/api/admin/logout", { method: "POST" }); } catch (e) { /* leave anyway */ }
    Object.values(S.charts).forEach((c) => c.destroy());
    S.charts = {};
    closeDetail();
    showLogin();
  });
  $("refresh").addEventListener("click", () => load());
  document.querySelectorAll(".seg button").forEach((b) => b.addEventListener("click", () => {
    document.querySelectorAll(".seg button").forEach((x) => x.classList.toggle("active", x === b));
    S.period = b.dataset.period;
    load();
  }));
  document.querySelectorAll("[data-toggle]").forEach((b) => b.addEventListener("click", () => {
    const card = $(b.dataset.toggle);
    const showing = card.classList.toggle("show-table");
    b.textContent = showing ? "Chart" : "Table";
  }));
  $("d-close").addEventListener("click", closeDetail);
  $("drawer-scrim").addEventListener("click", closeDetail);
  document.addEventListener("keydown", (e) => { if (e.key === "Escape") closeDetail(); });

  (async function init() {
    try {
      const me = await api("/api/admin/me");
      if (me && me.public) $("logout").classList.add("hidden");   // open access: nothing to log out of
      showDash();
    } catch (err) {
      if (err.status === 404) $("disabled").classList.remove("hidden"); else showLogin();
    }
  })();
})();
