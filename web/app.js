/* WindCARE : interface de surveillance (vanilla JS + Plotly) */
const $ = (s) => document.querySelector(s);
const $$ = (s) => [...document.querySelectorAll(s)];
const css = (v) => getComputedStyle(document.documentElement).getPropertyValue(v).trim();
const fmt = (x, d = 1) => (x === null || x === undefined || Number.isNaN(x) ? "–" : Number(x).toLocaleString("fr-FR", { minimumFractionDigits: d, maximumFractionDigits: d }));
const dt = (x) => new Date(x).toLocaleString("fr-FR", { dateStyle: "short", timeStyle: "short" });
const api = async (url) => { const r = await fetch(url); if (!r.ok) throw new Error(`${r.status} ${url}`); return r.json(); };

const state = { model: null, events: [], farm: "", label: "", q: "", current: null, es: null, split: "test", results: null, detail: null };
const LABELS = {};
const ICON = {
  ok: '<svg viewBox="0 0 24 24"><path d="M5 12.5l4.5 4.5L19 7.5"/></svg>',
  fa: '<svg viewBox="0 0 24 24"><path d="M12 4l9 16H3z"/><path d="M12 10v4M12 17.5v.01"/></svg>',
  miss: '<svg viewBox="0 0 24 24"><circle cx="12" cy="12" r="8"/><path d="M8 12h8"/></svg>',
  calm: '<svg viewBox="0 0 24 24"><circle cx="12" cy="12" r="8"/></svg>',
};

// ------------------------------------------------------------------ theme
(function initTheme() {
  try { const t = localStorage.getItem("windcare-theme"); if (t) document.documentElement.dataset.theme = t; } catch (e) {}
  $("#theme").addEventListener("click", () => {
    const dark = document.documentElement.dataset.theme === "dark" ||
      (!document.documentElement.dataset.theme && matchMedia("(prefers-color-scheme: dark)").matches);
    document.documentElement.dataset.theme = dark ? "light" : "dark";
    try { localStorage.setItem("windcare-theme", document.documentElement.dataset.theme); } catch (e) {}
    if (state.current) renderEvent(state.current.id, false);
    if (state.results) renderResults();
  });
})();

function baseLayout(extra = {}) {
  return Object.assign({
    paper_bgcolor: css("--surface"), plot_bgcolor: css("--surface"),
    font: { family: css("--sans"), color: css("--ink-2"), size: 12 },
    margin: { l: 56, r: 18, t: 24, b: 40 },
    hoverlabel: { bgcolor: css("--surface"), bordercolor: css("--base"), font: { color: css("--ink"), family: css("--sans") } },
    showlegend: false,
  }, extra);
}
const axis = (extra = {}) => Object.assign({ gridcolor: css("--grid"), linecolor: css("--base"), zerolinecolor: css("--base"),
  tickfont: { color: css("--muted"), size: 11 }, showline: true, ticks: "", automargin: true }, extra);
const PLOT_CFG = { locale: "fr", displaylogo: false, responsive: true, modeBarButtonsToRemove: ["lasso2d", "select2d", "autoScale2d"] };

// ------------------------------------------------------------------ status d'un evenement
function eventStatus(e) {
  if (e.detected === undefined || e.detected === null) return { cls: "calm", text: "non évalué" };
  if (e.event_label === "anomaly") {
    if (e.detected) return { cls: "ok", text: e.lead_time_days >= 0 ? `détectée ${fmt(e.lead_time_days)} j avant` : "détectée" };
    return { cls: "miss", text: "manquée" };
  }
  return e.detected ? { cls: "fa", text: "fausse alerte" } : { cls: "calm", text: "aucune alerte" };
}

// ------------------------------------------------------------------ liste
function renderList() {
  const q = state.q.toLowerCase();
  const rows = state.events.filter((e) => (!state.farm || e.farm === state.farm) && (!state.label || e.event_label === state.label) &&
    (!q || `${e.event_id} t${e.asset_id} ${e.event_description}`.toLowerCase().includes(q)));
  $("#count").textContent = `${rows.length} événement${rows.length > 1 ? "s" : ""}`;
  $("#events").innerHTML = rows.map((e, i) => {
    const st = eventStatus(e);
    return `<li data-id="${e.event_id}" class="${state.current && state.current.id === e.event_id ? "active" : ""}" style="animation-delay:${Math.min(i, 30) * 12}ms">
      <span class="ev-id">#${e.event_id}</span>
      <span class="ev-meta">Parc ${e.farm} · T${e.asset_id}</span>
      <span class="pill ${st.cls}">${ICON[st.cls]}${st.text}</span>
      <span class="ev-desc">${e.event_description || (e.event_label === "normal" ? "Fonctionnement normal" : "Panne sans description")}</span>
    </li>`;
  }).join("");
  $$("#events li").forEach((li) => li.addEventListener("click", () => selectEvent(+li.dataset.id)));
}

async function loadEvents() {
  const r = await api(`/api/events?model=${state.model}`);
  state.events = r.events;
  renderList();
}

// ------------------------------------------------------------------ evenement
async function selectEvent(id) {
  stopReplay();
  state.current = { id };
  $$("#events li").forEach((li) => li.classList.toggle("active", +li.dataset.id === id));
  await renderEvent(id, true);
}

async function renderEvent(id, fetchData) {
  if (fetchData || !state.current.tl) {
    const [tl, sens] = await Promise.all([api(`/api/events/${id}/timeline?model=${state.model}`), api(`/api/events/${id}/sensors?model=${state.model}`)]);
    state.current = { id, tl, sens };
  }
  const { tl, sens } = state.current;
  const ev = tl.event;
  $("#empty").hidden = true; $("#detail").hidden = false; $("#alert-banner").hidden = true;
  $("#ev-eyebrow").textContent = `Événement #${id} · Parc ${ev.farm} · turbine ${ev.asset_id} · ${LABELS[state.model] || state.model}`;
  $("#ev-title").textContent = ev.event_label === "anomaly" ? (ev.event_description || "Panne") : "Période de fonctionnement normal";
  $("#ev-desc").textContent = ev.event_label === "anomaly"
    ? `Fenêtre d'anomalie du ${dt(ev.event_start)} au ${dt(ev.event_end)} (panne inscrite au journal).`
    : `Fenêtre évaluée du ${dt(ev.event_start)} au ${dt(ev.event_end)} : aucune alerte ne devrait être levée.`;
  $("#pdf").href = `/api/events/${id}/report.pdf?model=${state.model}`;

  const fa = tl.first_alarm;
  const maxCrit = Math.max(...tl.series.criticality);
  let cls, txt;
  if (ev.event_label === "anomaly") {
    if (fa && fa.lead_time_h >= 0) { cls = "ok"; txt = `Alerte levée ${fmt(fa.lead_time_h / 24)} jours avant la panne, le ${dt(fa.ts)}.`; }
    else { cls = "miss"; txt = "Panne non détectée avant son apparition : l'écart n'a pas atteint 12 h de criticité nette."; }
  } else {
    if (fa) { cls = "fa"; txt = `Fausse alerte le ${dt(fa.ts)} sur une période normale.`; }
    else { cls = "ok"; txt = "Aucune fausse alerte sur cette période normale."; }
  }
  $("#verdict").className = `verdict ${cls}`;
  $("#verdict").innerHTML = `${ICON[cls === "miss" ? "miss" : cls]}<span>${txt}</span>`;
  $("#t-lead").textContent = ev.event_label === "anomaly" && fa && fa.lead_time_h >= 0 ? `${fmt(fa.lead_time_h / 24)} j` : "–";
  $("#t-lead-note").textContent = ev.event_label === "anomaly" ? "avant la panne du journal" : "sans objet (période normale)";
  $("#t-crit").textContent = maxCrit;
  $("#t-thr").textContent = fmt(tl.threshold, 2);
  $("#t-thr-note").textContent = `quantile ${tl.detection.threshold_quantile} de la validation`;
  $("#t-days").textContent = `${fmt(tl.series.ts.length / 144, 0)} j`;
  const nn = tl.series.status_normal.filter((x) => !x).length;
  $("#t-days-note").textContent = `${fmt((100 * nn) / tl.series.ts.length, 0)} % hors fonctionnement normal`;

  drawTimeline(tl);
  drawSensors(sens);
  drawSeries(id, sens);
}

function runs(ts, flags) {
  const out = []; let start = null;
  flags.forEach((f, i) => {
    if (f && start === null) start = i;
    if ((!f || i === flags.length - 1) && start !== null) { out.push([ts[start], ts[f ? i : i - 1]]); start = null; }
  });
  return out;
}

function timelineShapes(tl, alarmTs) {
  const ev = tl.event; const s = tl.series;
  const shapes = [
    { type: "rect", xref: "x", yref: "paper", x0: ev.event_start, x1: ev.event_end, y0: 0, y1: 1, fillcolor: css("--band"), line: { width: 0 }, layer: "below" },
    { type: "line", xref: "paper", yref: "y", x0: 0, x1: 1, y0: tl.threshold, y1: tl.threshold, line: { color: css("--ink-2"), width: 1 } },
    { type: "line", xref: "paper", yref: "y3", x0: 0, x1: 1, y0: tl.criticality_threshold, y1: tl.criticality_threshold, line: { color: css("--ink-2"), width: 1 } },
    { type: "line", xref: "x", yref: "paper", x0: ev.event_end, x1: ev.event_end, y0: 0, y1: 1, line: { color: css("--ink"), width: 1.2 } },
  ];
  runs(s.ts, s.status_normal.map((x) => !x)).forEach(([a, b]) =>
    shapes.push({ type: "rect", xref: "x", yref: "y2", x0: a, x1: b, y0: 0, y1: 1, fillcolor: css("--muted"), line: { width: 0 } }));
  if (alarmTs) shapes.push({ type: "line", xref: "x", yref: "paper", x0: alarmTs, x1: alarmTs, y0: 0, y1: 1, line: { color: css("--critical"), width: 1.6 } });
  return shapes;
}

function timelineAnnotations(tl, alarmTs) {
  const ev = tl.event;
  const a = [
    { xref: "paper", yref: "y", x: 0, y: tl.threshold, text: "seuil", showarrow: false, xanchor: "left", yanchor: "bottom", font: { size: 11, color: css("--ink-2") } },
    { xref: "paper", yref: "y3", x: 0, y: tl.criticality_threshold, text: "alerte (72 = 12 h)", showarrow: false, xanchor: "left", yanchor: "bottom", font: { size: 11, color: css("--ink-2") } },
    { xref: "x", yref: "paper", x: ev.event_start, y: 1, text: ev.event_label === "anomaly" ? "fenêtre d'anomalie (journal)" : "fenêtre évaluée", showarrow: false, xanchor: "left", yanchor: "bottom", font: { size: 11, color: css("--ink-2") } },
    { xref: "x", yref: "paper", x: ev.event_end, y: 1, text: ev.event_label === "anomaly" ? "panne" : "fin", showarrow: false, xanchor: "left", yanchor: "bottom", font: { size: 11, color: css("--ink") } },
    { xref: "paper", yref: "y2", x: 0, y: 0.5, text: "hors normal", showarrow: false, xanchor: "right", xshift: -4, font: { size: 10, color: css("--muted") } },
  ];
  if (alarmTs) a.push({ xref: "x", yref: "y3", x: alarmTs, y: tl.criticality_threshold, text: "▲ alerte", showarrow: false, xanchor: "left", yanchor: "top", font: { size: 12, color: css("--critical") } });
  return a;
}

function drawTimeline(tl, live = false) {
  const s = tl.series;
  const alarmTs = tl.first_alarm ? tl.first_alarm.ts : null;
  const traces = [
    { x: tl.history.ts, y: tl.history.score, name: "Référence (fin d'apprentissage)", mode: "lines", line: { color: css("--muted"), width: 1.2 }, xaxis: "x", yaxis: "y",
      hovertemplate: "%{y:.2f}<extra>référence</extra>" },
    { x: live ? [] : s.ts, y: live ? [] : s.score, name: "Score d'anomalie", mode: "lines", line: { color: css("--series-1"), width: 1.6 }, xaxis: "x", yaxis: "y",
      hovertemplate: "%{y:.2f}<extra>score</extra>" },
    { x: live ? [] : s.ts, y: live ? [] : s.criticality, name: "Criticité", mode: "lines", line: { color: css("--series-1"), width: 1.6 }, xaxis: "x", yaxis: "y3",
      hovertemplate: "%{y}<extra>criticité</extra>" },
  ];
  const allX = tl.history.ts.concat(s.ts);
  const ymax = Math.max(tl.threshold * 1.6, ...s.score.filter((v) => v !== null)) * 1.05;
  const cmax = Math.max(tl.criticality_threshold * 1.6, ...s.criticality) * 1.05;
  const layout = baseLayout({
    margin: { l: 76, r: 18, t: 26, b: 36 },
    hovermode: "x unified",
    xaxis: axis({ anchor: "y3", type: "date", range: [allX[0], allX[allX.length - 1]], showspikes: true, spikemode: "across", spikecolor: css("--base"), spikethickness: 1, spikedash: "solid" }),
    yaxis: axis({ domain: [0.46, 1], title: { text: "Score", font: { size: 11, color: css("--muted") } }, range: [0, ymax], rangemode: "tozero" }),
    yaxis2: axis({ domain: [0.385, 0.415], anchor: "x", showticklabels: false, showgrid: false, showline: false, range: [0, 1], fixedrange: true }),
    yaxis3: axis({ domain: [0, 0.34], anchor: "x", title: { text: "Criticité", font: { size: 11, color: css("--muted") } }, range: [0, cmax] }),
    shapes: timelineShapes(tl, live ? null : alarmTs),
    annotations: timelineAnnotations(tl, live ? null : alarmTs),
  });
  Plotly.react("timeline", traces, layout, PLOT_CFG);
}

function drawSensors(sens) {
  const rows = sens.sensors.slice(0, 8).reverse();
  const trace = {
    type: "bar", orientation: "h", x: rows.map((r) => 100 * r.share), y: rows.map((r) => `${r.description.slice(0, 38)}  ·  ${r.sensor}`),
    marker: { color: css("--series-1") }, width: 0.62,
    customdata: rows.map((r) => [r.subsystem_label, r.mean_z > 0 ? "plus haut que prévu" : "plus bas que prévu", r.unit]),
    hovertemplate: "<b>%{y}</b><br>%{x:.1f} % de l'écart<br>%{customdata[0]}<br>%{customdata[1]}<extra></extra>",
    text: rows.map((r) => `${fmt(100 * r.share)} %`), textposition: "outside", cliponaxis: false, textfont: { color: css("--ink-2"), size: 11 },
  };
  Plotly.react("sensors", [trace], baseLayout({
    margin: { l: 10, r: 46, t: 6, b: 30 }, bargap: 0.35,
    xaxis: axis({ title: { text: "part de l'écart (%)", font: { size: 11, color: css("--muted") } }, rangemode: "tozero" }),
    yaxis: axis({ automargin: true, showline: false, tickfont: { size: 11, color: css("--ink-2") } }),
  }), PLOT_CFG);
  $("#sensors-note").textContent = `24 h avant ${state.current.tl.first_alarm ? "l'alerte" : "la fin de fenêtre"}`;
  $("#subsystems").innerHTML = sens.subsystems.slice(0, 5).map((s) => `<span>${s.label}<b>${fmt(100 * s.share, 0)} %</b></span>`).join("");
}

function movingAvg(a, w) {
  const out = []; let sum = 0; const q = [];
  a.forEach((v) => { const x = v ?? 0; q.push(x); sum += x; if (q.length > w) sum -= q.shift(); out.push(sum / q.length); });
  return out;
}

async function drawSeries(id, sens) {
  const feats = sens.sensors.slice(0, 3).map((s) => s.feature);
  if (!feats.length) return;
  const r = await api(`/api/events/${id}/sensor-series?model=${state.model}&features=${encodeURIComponent(feats.join(","))}`);
  if (!state.current || state.current.id !== id) return;
  const colors = [css("--series-1"), css("--series-2"), css("--series-3")];
  const traces = r.features.map((f, i) => ({
    x: r.ts, y: movingAvg(f.z, 36), name: `${f.description.slice(0, 34)}`, mode: "lines", line: { color: colors[i], width: 1.6 },
    hovertemplate: `%{y:.2f} σ<extra>${f.description.slice(0, 30)}</extra>`,
  }));
  const ev = state.current.tl.event;
  Plotly.react("series", traces, baseLayout({
    showlegend: true, legend: { orientation: "h", y: 1.12, x: 0, font: { size: 11, color: css("--ink-2") } },
    margin: { l: 46, r: 14, t: 34, b: 34 }, hovermode: "x unified",
    xaxis: axis({ type: "date" }), yaxis: axis({ title: { text: "écart (σ, moy. 6 h)", font: { size: 11, color: css("--muted") } }, zeroline: true }),
    shapes: [{ type: "rect", xref: "x", yref: "paper", x0: ev.event_start, x1: ev.event_end, y0: 0, y1: 1, fillcolor: css("--band"), line: { width: 0 }, layer: "below" },
      { type: "line", xref: "x", yref: "paper", x0: ev.event_end, x1: ev.event_end, y0: 0, y1: 1, line: { color: css("--ink"), width: 1.2 } }],
  }), PLOT_CFG);
}

// ------------------------------------------------------------------ rejeu
function stopReplay() {
  if (state.es) { state.es.close(); state.es = null; }
  $("#replay-status").hidden = true; $("#replay").disabled = false;
}

function startReplay() {
  if (!state.current) return;
  stopReplay();
  const { id, tl } = state.current;
  drawTimeline(tl, true);
  $("#alert-banner").hidden = true;
  $("#replay-status").hidden = false; $("#replay").disabled = true;
  $("#replay-text").textContent = "Rejeu en cours";
  const es = new EventSource(`/api/events/${id}/replay?model=${state.model}&rows_per_tick=12&delay=0.03`);
  state.es = es;
  es.addEventListener("start", (e) => { const d = JSON.parse(e.data); $("#replay-text").textContent = `Flux SCADA rejoué (${d.source})`; });
  es.addEventListener("tick", (e) => {
    const d = JSON.parse(e.data);
    const xs = d.rows.map((r) => r.ts);
    Plotly.extendTraces("timeline", { x: [xs, xs], y: [d.rows.map((r) => r.score), d.rows.map((r) => r.criticality)] }, [1, 2]);
    $("#replay-bar").style.width = `${100 * d.progress}%`;
    const last = d.rows[d.rows.length - 1];
    $("#t-crit").textContent = last.criticality;
  });
  es.addEventListener("alert", (e) => {
    const a = JSON.parse(e.data);
    const ev = tl.event;
    const shapes = timelineShapes(tl, a.raised_at); const ann = timelineAnnotations(tl, a.raised_at);
    Plotly.relayout("timeline", { shapes, annotations: ann });
    const lead = ev.event_label === "anomaly" && a.lead_time_h >= 0 ? `La panne surviendra ${fmt(a.lead_time_h / 24)} jours plus tard (journal).` : "";
    $("#alert-banner").innerHTML = `<span class="badge">${ICON.fa}ALERTE</span>
      <div><b>Turbine ${ev.asset_id}, parc ${ev.farm} — ${dt(a.raised_at)}</b> · criticité ${a.criticality}. ${lead}
      <ul>${a.top_sensors.map((s) => `<li>${s.description} (${s.sensor}) — ${fmt(100 * s.share, 0)} % de l'écart</li>`).join("")}</ul></div>`;
    $("#alert-banner").hidden = false;
  });
  es.addEventListener("end", () => { $("#replay-text").textContent = "Rejeu terminé"; es.close(); state.es = null; $("#replay").disabled = false; });
  es.onerror = () => { if (state.es) { $("#replay-text").textContent = "Flux interrompu"; stopReplay(); $("#replay-status").hidden = false; } };
}

// ------------------------------------------------------------------ resultats
async function loadResults() {
  try {
    const [r, d] = await Promise.all([api("/api/results"), api("/api/results/events")]);
    state.results = r.summary; state.detail = d.events;
  } catch (e) { $("#results-table").innerHTML = "<tr><td>Aucun résultat : lancer l'évaluation.</td></tr>"; return; }
  renderResults();
}

function renderResults() {
  const rows = state.results.filter((r) => r.split === state.split).sort((a, b) => b.care - a.care);
  const best = rows[0] ? rows[0].model : null;
  const bars = [...rows].reverse();
  Plotly.react("care-bars", [{
    type: "bar", orientation: "h", x: bars.map((r) => r.care), y: bars.map((r) => r.label), marker: { color: css("--series-1") }, width: 0.6,
    text: bars.map((r) => fmt(r.care, 3)), textposition: "outside", cliponaxis: false, textfont: { color: css("--ink-2") },
    hovertemplate: "<b>%{y}</b><br>CARE %{x:.3f}<extra></extra>",
  }], baseLayout({ margin: { l: 10, r: 50, t: 6, b: 30 }, xaxis: axis({ range: [0, 1] }), yaxis: axis({ automargin: true, showline: false }) }), PLOT_CFG);

  const det = state.detail.filter((e) => e.event_label === "anomaly" && e.detected && (state.split === "all" || e.split === state.split));
  const order = rows.map((r) => r.model);
  Plotly.react("lead-dots", [{
    type: "scatter", mode: "markers", x: det.map((e) => e.lead_time_days), y: det.map((e) => LABELS[e.model] || e.model),
    marker: { color: css("--series-1"), size: 8, opacity: 0.75, line: { color: css("--surface"), width: 2 } },
    customdata: det.map((e) => [e.event_id, e.description || ""]),
    hovertemplate: "#%{customdata[0]} %{customdata[1]}<br>%{x:.1f} jours avant la panne<extra></extra>",
  }], baseLayout({ margin: { l: 10, r: 14, t: 6, b: 34 }, xaxis: axis({ title: { text: "jours avant la panne", font: { size: 11, color: css("--muted") } }, rangemode: "tozero" }),
    yaxis: axis({ automargin: true, showline: false, categoryorder: "array", categoryarray: [...order].reverse().map((m) => LABELS[m] || m) }) }), PLOT_CFG);

  const cols = [["label", "Modèle", 0], ["care", "CARE", 3], ["coverage", "Couverture", 3], ["accuracy", "Exactitude", 3], ["reliability", "Fiabilité", 3],
    ["earliness", "Précocité", 3], ["detected_anomalies", "Pannes détectées", -1], ["false_alarm_events", "Périodes normales en alerte", -1],
    ["mean_lead_time_days", "Avance moy. (j)", 1], ["false_alarms_per_turbine_year", "Fausses alertes / turbine / an", 1]];
  $("#results-table").innerHTML = `<thead><tr>${cols.map(([k, t, d]) => `<th class="${d !== 0 ? "num" : ""}">${t}</th>`).join("")}</tr></thead><tbody>` +
    rows.map((r) => `<tr class="${r.model === best ? "best" : ""}">${cols.map(([k, , d]) => {
      if (d === 0) return `<td>${r[k]}</td>`;
      if (k === "detected_anomalies") return `<td class="num">${r.detected_anomalies} / ${r.n_anomalies}</td>`;
      if (k === "false_alarm_events") return `<td class="num">${r.false_alarm_events} / ${r.n_normal}</td>`;
      return `<td class="num">${fmt(r[k], d)}</td>`;
    }).join("")}</tr>`).join("") + "</tbody>";
}

// ------------------------------------------------------------------ import d'un fichier
function fillImportEvents() {
  const sel = $("#imp-event");
  const cur = sel.value;
  sel.innerHTML = state.events.map((e) => `<option value="${e.event_id}">#${e.event_id} · Parc ${e.farm} · turbine ${e.asset_id}${e.event_description ? " — " + e.event_description.slice(0, 48) : ""}</option>`).join("");
  if (cur) sel.value = cur;
  updateSampleLink();
}
function updateSampleLink() { $("#imp-sample").href = `/api/events/${$("#imp-event").value}/sample.csv`; }

async function runImport(ev) {
  ev.preventDefault();
  const f = $("#imp-file").files[0];
  if (!f) return;
  const eid = $("#imp-event").value;
  $("#imp-go").disabled = true;
  $("#imp-status").textContent = `Analyse de ${f.name} (${fmt(f.size / 1e6)} Mo)…`;
  try {
    const fd = new FormData(); fd.append("file", f);
    const r = await fetch(`/api/events/${eid}/score?model=${state.model}`, { method: "POST", body: fd });
    const body = await r.json();
    if (!r.ok) throw new Error(body.detail || r.status);
    renderImport(body);
    $("#imp-status").textContent = "";
  } catch (e) {
    $("#imp-status").textContent = `Échec : ${e.message}`;
    $("#imp-result").hidden = true;
  } finally { $("#imp-go").disabled = false; }
}

function renderImport(res) {
  $("#imp-result").hidden = false;
  const fa = res.first_alarm;
  $("#imp-verdict").className = `verdict ${fa ? "fa" : "ok"}`;
  $("#imp-verdict").innerHTML = fa
    ? `${ICON.fa}<span>Alerte le ${dt(fa.ts)} : l'écart au comportement normal dure depuis 12 h nettes. Inspecter en priorité : ${fa.top_sensors[0].subsystem_label}.</span>`
    : `${ICON.ok}<span>Aucune alerte sur la période importée : le comportement reste conforme au normal appris.</span>`;
  $("#imp-rows").textContent = res.n_rows.toLocaleString("fr-FR");
  $("#imp-span").textContent = `${dt(res.ts[0])} → ${dt(res.ts[res.ts.length - 1])}`;
  $("#imp-alarm").textContent = fa ? dt(fa.ts).split(" ")[0] : "aucune";
  $("#imp-alarm-note").textContent = fa ? dt(fa.ts).split(" ")[1] || "" : "";
  $("#imp-crit").textContent = res.max_criticality;
  $("#imp-thr").textContent = fmt(res.threshold, 2);
  $("#imp-model").textContent = LABELS[res.model] || res.model;
  const warmEnd = res.ts[Math.max(0, res.warmup_rows - 1)];
  const shapes = [
    { type: "rect", xref: "x", yref: "paper", x0: res.ts[0], x1: warmEnd, y0: 0, y1: 1, fillcolor: css("--band"), line: { width: 0 }, layer: "below" },
    { type: "line", xref: "paper", yref: "y", x0: 0, x1: 1, y0: res.threshold, y1: res.threshold, line: { color: css("--ink-2"), width: 1 } },
    { type: "line", xref: "paper", yref: "y3", x0: 0, x1: 1, y0: res.criticality_threshold, y1: res.criticality_threshold, line: { color: css("--ink-2"), width: 1 } },
  ];
  runs(res.ts, res.status_normal.map((x) => !x)).forEach(([a, b]) =>
    shapes.push({ type: "rect", xref: "x", yref: "y2", x0: a, x1: b, y0: 0, y1: 1, fillcolor: css("--muted"), line: { width: 0 } }));
  const ann = [
    { xref: "paper", yref: "y", x: 0, y: res.threshold, text: "seuil", showarrow: false, xanchor: "left", yanchor: "bottom", font: { size: 11, color: css("--ink-2") } },
    { xref: "paper", yref: "y3", x: 0, y: res.criticality_threshold, text: "alerte (72 = 12 h)", showarrow: false, xanchor: "left", yanchor: "bottom", font: { size: 11, color: css("--ink-2") } },
    { xref: "x", yref: "paper", x: res.ts[0], y: 1, text: "amorçage", showarrow: false, xanchor: "left", yanchor: "bottom", font: { size: 11, color: css("--muted") } },
    { xref: "paper", yref: "y2", x: 0, y: 0.5, text: "hors normal", showarrow: false, xanchor: "right", xshift: -4, font: { size: 10, color: css("--muted") } },
  ];
  if (fa) {
    shapes.push({ type: "line", xref: "x", yref: "paper", x0: fa.ts, x1: fa.ts, y0: 0, y1: 1, line: { color: css("--critical"), width: 1.6 } });
    ann.push({ xref: "x", yref: "y3", x: fa.ts, y: res.criticality_threshold, text: "▲ alerte", showarrow: false, xanchor: "left", yanchor: "top", font: { size: 12, color: css("--critical") } });
  }
  const ymax = Math.max(res.threshold * 1.6, ...res.score.filter((v) => v !== null)) * 1.05;
  Plotly.react("imp-timeline", [
    { x: res.ts, y: res.score, mode: "lines", line: { color: css("--series-1"), width: 1.6 }, yaxis: "y", hovertemplate: "%{y:.2f}<extra>score</extra>" },
    { x: res.ts, y: res.criticality, mode: "lines", line: { color: css("--series-1"), width: 1.6 }, yaxis: "y3", hovertemplate: "%{y}<extra>criticité</extra>" },
  ], baseLayout({
    margin: { l: 76, r: 18, t: 26, b: 36 }, hovermode: "x unified",
    xaxis: axis({ anchor: "y3", type: "date", showspikes: true, spikemode: "across", spikecolor: css("--base"), spikethickness: 1, spikedash: "solid" }),
    yaxis: axis({ domain: [0.46, 1], title: { text: "Score", font: { size: 11, color: css("--muted") } }, range: [0, ymax] }),
    yaxis2: axis({ domain: [0.385, 0.415], anchor: "x", showticklabels: false, showgrid: false, showline: false, range: [0, 1], fixedrange: true }),
    yaxis3: axis({ domain: [0, 0.34], anchor: "x", title: { text: "Criticité", font: { size: 11, color: css("--muted") } }, range: [0, Math.max(res.criticality_threshold * 1.6, res.max_criticality) * 1.05] }),
    shapes, annotations: ann,
  }), PLOT_CFG);
  $("#imp-sensors-card").hidden = !fa;
  if (fa) {
    $("#imp-sensors").innerHTML = `<thead><tr><th>Capteur</th><th>Description</th><th>Sous-système</th><th class="num">Part de l'écart</th></tr></thead><tbody>` +
      fa.top_sensors.map((s) => `<tr><td>${s.sensor}</td><td>${s.description}</td><td>${s.subsystem_label}</td><td class="num">${fmt(100 * s.share)} %</td></tr>`).join("") + "</tbody>";
  }
}

// ------------------------------------------------------------------ init
async function init() {
  const m = await api("/api/models");
  m.models.forEach((x) => (LABELS[x.model] = x.label));
  state.model = m.default;
  $("#model").innerHTML = m.models.map((x) => `<option value="${x.model}" ${x.model === m.default ? "selected" : ""}>${x.label}${x.care_test != null ? ` — CARE test ${fmt(x.care_test, 3)}` : ""}</option>`).join("");
  $("#model").addEventListener("change", async (e) => {
    state.model = e.target.value; await loadEvents();
    if (state.current) selectEvent(state.current.id);
  });
  $$("#farm-chips .chip").forEach((c) => c.addEventListener("click", () => { $$("#farm-chips .chip").forEach((x) => x.classList.remove("active")); c.classList.add("active"); state.farm = c.dataset.farm; renderList(); }));
  $$("#label-chips .chip").forEach((c) => c.addEventListener("click", () => { $$("#label-chips .chip").forEach((x) => x.classList.remove("active")); c.classList.add("active"); state.label = c.dataset.label; renderList(); }));
  $$("#split-chips .chip").forEach((c) => c.addEventListener("click", () => { $$("#split-chips .chip").forEach((x) => x.classList.remove("active")); c.classList.add("active"); state.split = c.dataset.split; renderResults(); }));
  $("#search").addEventListener("input", (e) => { state.q = e.target.value; renderList(); });
  $("#replay").addEventListener("click", startReplay);
  $("#replay-stop").addEventListener("click", () => { stopReplay(); if (state.current) drawTimeline(state.current.tl); });
  $$(".tab").forEach((t) => t.addEventListener("click", () => {
    $$(".tab").forEach((x) => x.classList.toggle("active", x === t));
    $$(".tab-panel").forEach((p) => p.classList.toggle("active", p.id === `tab-${t.dataset.tab}`));
    if (t.dataset.tab === "results" && !state.results) loadResults();
    window.dispatchEvent(new Event("resize"));
  }));
  $("#imp-form").addEventListener("submit", runImport);
  $("#imp-event").addEventListener("change", updateSampleLink);
  await loadEvents();
  fillImportEvents();
  $("#imp-event").value = "34"; updateSampleLink();
  const first = state.events.find((e) => e.event_label === "anomaly" && e.detected) || state.events[0];
  if (first) selectEvent(first.event_id);
}
init().catch((e) => { $("#empty").innerHTML = `<h1>API indisponible</h1><p class="desc">${e.message}</p>`; });
