"use strict";
/* ANN Benchmark – frontend bez build koraka (čist JavaScript). */

const $ = (sel, el = document) => el.querySelector(sel);
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const nf = (v, d = 0) => Number(v).toLocaleString("sr-Latn-RS", { minimumFractionDigits: d, maximumFractionDigits: d });
const COLORS = ["#E67E22", "#2E74B5", "#8E44AD", "#27AE60", "#C0392B", "#16A085", "#7F8C8D"];
const FLAT_COLOR = "#4B5563";
const TARGETS = [0.8, 0.9, 0.95, 0.99];

async function api(path, opts = {}) {
  const res = await fetch(path, { headers: { "Content-Type": "application/json" }, ...opts });
  if (!res.ok) {
    let msg = res.statusText;
    try { msg = (await res.json()).detail || msg; } catch (_) { /* nije JSON */ }
    throw new Error(msg);
  }
  return res.json();
}

function notice(el, html, isError = false) {
  el.innerHTML = html;
  el.classList.toggle("error", isError);
  el.classList.remove("hidden");
}

/* ------------------------------------------------------------------ tooltip */
const tip = $("#tooltip");
function showTip(evt, html) {
  tip.innerHTML = html;
  tip.classList.remove("hidden");
  tip.style.left = Math.min(evt.clientX + 14, window.innerWidth - 290) + "px";
  tip.style.top = evt.clientY + 14 + "px";
}
function hideTip() { tip.classList.add("hidden"); }

/* ------------------------------------------------------------------ navigacija */
const VIEWS = ["rezultati", "pretraga", "eksperiment"];
function route() {
  const v = location.hash.slice(1);
  const view = VIEWS.includes(v) ? v : "rezultati";
  for (const name of VIEWS) $("#view-" + name).classList.toggle("hidden", name !== view);
  document.querySelectorAll(".tabs a").forEach((a) => a.classList.toggle("active", a.dataset.view === view));
  if (view === "rezultati") loadFiles();
  if (view === "pretraga") demoStatus();
  if (view === "eksperiment") initExperiment();
}
window.addEventListener("hashchange", route);

/* ================================================================== REZULTATI */
const R = { files: [], file: null, rows: [], meta: {}, target: 0.9, paramIndex: null, onlyPareto: false, colors: {} };
const isFlat = (r) => String(r.factory || "").trim().toUpperCase() === "FLAT";

async function loadFiles() {
  try {
    R.files = await api("/api/results/files");
  } catch (e) {
    notice($("#res-plot-links"), "Greška: " + esc(e.message), true);
    return;
  }
  const sel = $("#res-file");
  sel.innerHTML = R.files.map((f) => `<option value="${esc(f.name)}">results/${esc(f.name)}</option>`).join("");
  const empty = R.files.length === 0;
  $("#res-empty").classList.toggle("hidden", !empty);
  $("#res-content").classList.toggle("hidden", empty);
  $("#res-download").classList.toggle("hidden", empty);
  $("#res-plots").classList.toggle("hidden", empty);
  if (empty) return;
  if (!R.file || !R.files.some((f) => f.name === R.file)) R.file = R.files[0].name;
  sel.value = R.file;
  await loadResults();
}

async function loadResults() {
  const data = await api("/api/results?file=" + encodeURIComponent(R.file));
  R.rows = data.rows;
  R.meta = data.meta || {};
  R.colors = {};
  let i = 0;
  for (const r of R.rows) {
    if (R.colors[r.index]) continue;
    R.colors[r.index] = isFlat(r) ? FLAT_COLOR : COLORS[i++ % COLORS.length];
  }
  const sweepable = indexNames().filter((n) => R.rows.filter((r) => r.index === n && r.sweep_param).length > 1);
  if (!sweepable.includes(R.paramIndex)) R.paramIndex = sweepable[0] || null;
  $("#res-download").href = "/api/results/download?file=" + encodeURIComponent(R.file);
  renderResults();
}

function indexNames() {
  const seen = [];
  for (const r of R.rows) if (!seen.includes(r.index)) seen.push(r.index);
  return seen;
}

function bestPerIndex(target) {
  const best = {};
  for (const r of R.rows) {
    if (r.recall + 1e-9 < target) continue;
    if (!best[r.index] || r.qps > best[r.index].qps) best[r.index] = r;
  }
  return Object.values(best).sort((a, b) => b.qps - a.qps);
}

function renderResults() {
  const m = R.meta;
  $("#res-meta").textContent = R.rows.length
    ? `${m.dataset} · ${nf(m.n_base)} vektora · d = ${nf(m.dim)} · ${nf(m.n_queries)} upita · k = ${nf(m.k)} · ${nf(m.threads)} nit(i) · medijana od ${nf(m.repeats)} ponavljanja`
    : "Fajl nema redova.";
  $("#res-targets").innerHTML = TARGETS.map((t) =>
    `<button class="pill${t === R.target ? " active" : ""}" data-target="${t}">≥ ${nf(t, 2)}</button>`).join("");
  renderKpis();
  renderMainChart();
  renderParam();
  renderTable();
}

function renderKpis() {
  const best = bestPerIndex(R.target);
  const flat = R.rows.filter(isFlat).sort((a, b) => b.qps - a.qps)[0];
  if (!best.length) {
    $("#kpi-fast").textContent = "nijedan";
    $("#kpi-fast-sub").textContent = `nijedan indeks ne dostiže odziv ≥ ${nf(R.target, 2)}`;
    $("#kpi-speedup").textContent = "–";
    $("#kpi-mem").textContent = "–";
    $("#kpi-mem-sub").textContent = "";
  } else {
    const fast = best[0];
    $("#kpi-fast").textContent = fast.index;
    $("#kpi-fast-sub").textContent = `${nf(fast.qps)} upita/s pri odzivu ${nf(fast.recall, 3)} (${fast.params})`;
    $("#kpi-speedup").textContent = flat && !isFlat(fast) ? "×" + nf(fast.qps / flat.qps, 1) : "–";
    const mem = [...best].sort((a, b) => a.memory_mb - b.memory_mb)[0];
    $("#kpi-mem").textContent = nf(mem.memory_mb, 1) + " MB";
    $("#kpi-mem-sub").textContent = isFlat(mem) ? "Flat – bez kompresije i dodatnih struktura"
      : mem.index + (flat ? ` · Flat zauzima ${nf(flat.memory_mb, 1)} MB` : "");
  }
  const slow = [...R.rows].sort((a, b) => b.build_s - a.build_s)[0];
  $("#kpi-build").textContent = slow ? nf(slow.build_s, 1) + " s" : "–";
  $("#kpi-build-sub").textContent = slow ? slow.index + " · treniranje + dodavanje" : "";
}

function renderMainChart() {
  const W = 720, H = 340, L = 74, Rr = 20, T = 20, B = 44;
  const rows = R.rows;
  if (!rows.length) { $("#chart-main").innerHTML = ""; return; }
  const minR = Math.min(...rows.map((r) => r.recall));
  const xmin = Math.max(0, Math.min(0.5, Math.floor(minR * 10) / 10)), xmax = 1.0;
  const qs = rows.map((r) => r.qps).filter((q) => q > 0);
  let lo = Math.floor(Math.log10(Math.min(...qs))), hi = Math.ceil(Math.log10(Math.max(...qs)));
  if (hi === lo) hi = lo + 1;
  const x = (v) => L + ((v - xmin) / (xmax - xmin)) * (W - L - Rr);
  const y = (q) => T + (1 - (Math.log10(Math.max(q, 1e-9)) - lo) / (hi - lo)) * (H - T - B);
  let s = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Grafik odziva i broja upita u sekundi">`;
  for (let p = lo; p <= hi; p++) {
    s += `<path d="M${L} ${y(10 ** p)}H${W - Rr}" stroke="#EDF0F5"/>`;
    s += `<text x="${L - 8}" y="${y(10 ** p) + 4}" text-anchor="end" font-size="11" fill="#6B7280">${nf(10 ** p)}</text>`;
  }
  const step = xmax - xmin > 0.3 ? 0.1 : 0.05;
  for (let v = xmin; v <= xmax + 1e-9; v += step) {
    s += `<text x="${x(v)}" y="${H - 22}" text-anchor="middle" font-size="11" fill="#6B7280">${nf(v, step < 0.1 ? 2 : 1)}</text>`;
  }
  s += `<path d="M${L} ${T}V${H - B}H${W - Rr}" fill="none" stroke="#9CA3AF"/>`;
  s += `<text x="${(L + W - Rr) / 2}" y="${H - 4}" text-anchor="middle" font-size="12" fill="#374151">odziv (recall@k)</text>`;
  s += `<text x="16" y="${(T + H - B) / 2}" transform="rotate(-90 16 ${(T + H - B) / 2})" text-anchor="middle" font-size="12" fill="#374151">upita u sekundi</text>`;
  if (R.target >= xmin) {
    s += `<path d="M${x(R.target)} ${T}V${H - B}" stroke="#1F3864" stroke-dasharray="4 4"/>`;
    s += `<text x="${x(R.target) - 6}" y="${T + 12}" text-anchor="end" font-size="12" font-weight="600" fill="#1F3864">cilj ${nf(R.target, 2)}</text>`;
  }
  let legend = "";
  for (const name of indexNames()) {
    const g = rows.filter((r) => r.index === name).sort((a, b) => a.recall - b.recall);
    const c = R.colors[name];
    if (g.length > 1) {
      s += `<path d="${g.map((r, i) => (i ? "L" : "M") + x(r.recall).toFixed(1) + " " + y(r.qps).toFixed(1)).join("")}" fill="none" stroke="${c}" stroke-width="2.5"/>`;
    }
    for (const r of g) {
      const idx = R.rows.indexOf(r);
      s += `<circle cx="${x(r.recall).toFixed(1)}" cy="${y(r.qps).toFixed(1)}" r="${g.length > 1 ? 4.5 : 6}" fill="${c}" data-row="${idx}" style="cursor:pointer"/>`;
    }
    legend += g.length > 1
      ? `<span><i class="sw" style="background:${c}"></i>${esc(name)}</span>`
      : `<span><i class="sw dot" style="background:${c}"></i>${esc(name)}</span>`;
  }
  s += "</svg>";
  $("#chart-main").innerHTML = s;
  $("#chart-legend").innerHTML = legend;
}

function renderParam() {
  const names = indexNames().filter((n) => R.rows.filter((r) => r.index === n && r.sweep_param).length > 1);
  $("#param-switch").innerHTML = names.map((n) => {
    const p = R.rows.find((r) => r.index === n).sweep_param;
    return `<button class="${n === R.paramIndex ? "active" : ""}" data-index="${esc(n)}">${esc(p)} (${esc(n)})</button>`;
  }).join("");
  if (!R.paramIndex) {
    $("#chart-param").innerHTML = `<p class="muted">Nema indeksa sa više vrednosti parametra.</p>`;
    $("#param-max").textContent = "–";
    return;
  }
  const g = R.rows.filter((r) => r.index === R.paramIndex).sort((a, b) => Number(a.sweep_value) - Number(b.sweep_value));
  const W = 300, H = 180, L = 34, Rr = 10, T = 10, B = 34;
  const n = g.length, maxQ = Math.max(...g.map((r) => r.qps));
  const x = (i) => L + (n === 1 ? 0.5 : i / (n - 1)) * (W - L - Rr);
  const y = (v) => T + (1 - v) * (H - T - B);
  let s = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Uticaj parametra na odziv i brzinu">`;
  s += `<path d="M${L} ${T}V${H - B}H${W - Rr}" fill="none" stroke="#9CA3AF"/>`;
  for (const v of [0, 0.5, 1]) s += `<text x="${L - 6}" y="${y(v) + 4}" text-anchor="end" font-size="10" fill="#6B7280">${nf(v, 1)}</text>`;
  s += `<path d="${g.map((r, i) => (i ? "L" : "M") + x(i) + " " + y(r.recall)).join("")}" fill="none" stroke="#2E74B5" stroke-width="2.5"/>`;
  s += `<path d="${g.map((r, i) => (i ? "L" : "M") + x(i) + " " + y(r.qps / maxQ)).join("")}" fill="none" stroke="#E67E22" stroke-width="2.5" stroke-dasharray="6 4"/>`;
  g.forEach((r, i) => {
    s += `<text x="${x(i)}" y="${H - B + 16}" text-anchor="middle" font-size="10" fill="#6B7280">${esc(r.sweep_value)}</text>`;
    s += `<circle cx="${x(i)}" cy="${y(r.recall)}" r="3.5" fill="#2E74B5" data-row="${R.rows.indexOf(r)}" style="cursor:pointer"/>`;
  });
  s += `<text x="${(L + W - Rr) / 2}" y="${H - 4}" text-anchor="middle" font-size="11" fill="#374151">${esc(g[0].sweep_param)}</text></svg>`;
  $("#chart-param").innerHTML = s;
  $("#param-max").textContent = nf(maxQ) + " upita/s";
}

function renderTable() {
  const best = bestPerIndex(R.target)[0];
  const order = indexNames();
  const rows = R.rows
    .map((r, i) => ({ ...r, _i: i }))
    .filter((r) => !R.onlyPareto || r.pareto)
    .sort((a, b) => order.indexOf(a.index) - order.indexOf(b.index) || Number(a.sweep_value || 0) - Number(b.sweep_value || 0));
  $("#res-table tbody").innerHTML = rows.map((r) => `
    <tr id="row-${r._i}" class="${best && best === R.rows[r._i] ? "best" : ""}">
      <th scope="row"><span class="dot" style="background:${R.colors[r.index]};width:9px;height:9px;margin-right:8px"></span>${esc(r.index)}${r.pareto ? '<span class="tag">Pareto</span>' : ""}</th>
      <td>${esc(r.params)}</td>
      <td class="num">${nf(r.recall, 3)}</td>
      <td class="num qps">${nf(r.qps)}</td>
      <td class="num">${nf(r.latency_p50_ms, 2)} ms</td>
      <td class="num">${nf(r.memory_mb, 1)} MB</td>
      <td class="num">${nf(r.build_s, 1)} s</td>
    </tr>`).join("") || `<tr><td colspan="7" class="muted">Nema redova.</td></tr>`;
}

function rowTip(r) {
  return `<b>${esc(r.index)}</b> · ${esc(r.params)}<br>odziv ${nf(r.recall, 3)} · ${nf(r.qps)} upita/s<br>p50 ${nf(r.latency_p50_ms, 2)} ms · ${nf(r.memory_mb, 1)} MB`;
}

function bindResults() {
  $("#res-file").addEventListener("change", (e) => { R.file = e.target.value; $("#res-plot-links").classList.add("hidden"); loadResults(); });
  $("#res-targets").addEventListener("click", (e) => {
    const b = e.target.closest("[data-target]");
    if (!b) return;
    R.target = Number(b.dataset.target);
    renderResults();
  });
  $("#param-switch").addEventListener("click", (e) => {
    const b = e.target.closest("[data-index]");
    if (!b) return;
    R.paramIndex = b.dataset.index;
    renderParam();
  });
  $("#only-pareto").addEventListener("change", (e) => { R.onlyPareto = e.target.checked; renderTable(); });
  for (const id of ["#chart-main", "#chart-param"]) {
    const el = $(id);
    el.addEventListener("mousemove", (e) => {
      const c = e.target.closest("[data-row]");
      if (c) showTip(e, rowTip(R.rows[Number(c.dataset.row)])); else hideTip();
    });
    el.addEventListener("mouseleave", hideTip);
    el.addEventListener("click", (e) => {
      const c = e.target.closest("[data-row]");
      if (!c) return;
      if (R.onlyPareto) { R.onlyPareto = false; $("#only-pareto").checked = false; renderTable(); }
      const tr = $("#row-" + c.dataset.row);
      if (tr) {
        tr.scrollIntoView({ behavior: "smooth", block: "center" });
        tr.querySelectorAll("th,td").forEach((td) => { td.style.background = "#DCE8F7"; setTimeout(() => { td.style.background = ""; }, 1500); });
      }
    });
  }
  $("#res-plots").addEventListener("click", async () => {
    const btn = $("#res-plots");
    btn.disabled = true;
    try {
      const res = await api("/api/plots", { method: "POST", body: JSON.stringify({ file: R.file, target: R.target }) });
      notice($("#res-plot-links"), "<b>Napravljeno:</b> " + res.files.map((f) => `<a href="${esc(f.url)}" target="_blank" rel="noopener">${esc(f.name)}</a>`).join(" · "));
    } catch (e) {
      notice($("#res-plot-links"), "Greška: " + esc(e.message), true);
    } finally {
      btn.disabled = false;
    }
  });
}

/* ================================================================== PRETRAGA */
const DEMO_COLS = [["flat", FLAT_COLOR], ["hnsw", "#E67E22"], ["ivfpq", "#8E44AD"]];

async function demoStatus() {
  try {
    const st = await api("/api/demo/status");
    $("#demo-meta").textContent = st.ready
      ? `Isti upit se šalje u tri indeksa. Kolekcija: ${nf(st.n)} rečenica · model ${st.model.split("/").pop()} · d = ${st.dim}`
      : "Isti upit se šalje u tri indeksa. Model i indeksi se učitavaju pri prvoj pretrazi (prvi put može da potraje).";
    if (st.error) notice($("#demo-msg"), "Demo nije spreman: " + esc(st.error), true);
  } catch (e) {
    notice($("#demo-msg"), "Greška: " + esc(e.message), true);
  }
}

function renderDemo(res) {
  const flat = res.indexes.flat;
  const flatIds = new Set(flat.results.map((r) => r.id));
  const k = flat.results.length;
  $("#demo-cols").innerHTML = DEMO_COLS.map(([key, color]) => {
    const col = res.indexes[key];
    const isRef = key === "flat";
    const overlap = col.results.filter((r) => flatIds.has(r.id)).length;
    const items = col.results.map((r, i) => {
      const miss = !isRef && !flatIds.has(r.id);
      const w = Math.max(0, Math.min(1, r.score)) * 100;
      return `<li class="${miss ? "miss" : ""}"><span class="rank">${i + 1}</span><div class="res-body">
        <span class="res-text">${esc(r.text)}</span>
        <div class="res-meta"><span class="bar"><i style="width:${w.toFixed(0)}%"></i></span>sličnost ${nf(r.score, 3)}
        ${miss ? '<span class="miss-tag">nije u tačnih top ' + k + "</span>" : ""}</div></div></li>`;
    }).join("");
    return `<section class="card col">
      <div class="col-head"><span class="dot" style="background:${color}"></span><h2>${esc(col.label)}</h2>${isRef ? '<span class="badge">referenca</span>' : ""}</div>
      <p class="muted" style="margin:0">${esc(col.desc)}</p>
      <div class="mini"><div><span>VREME ODGOVORA</span><b>${nf(col.ms, 2)} ms</b></div>
        <div><span>POKLAPANJE SA TAČNIM</span><b>${overlap} / ${k}</b></div></div>
      <ol class="results">${items}</ol></section>`;
  }).join("");
}

function bindDemo() {
  $("#demo-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    const query = $("#demo-query").value.trim();
    if (!query) return;
    const btn = $("#demo-go");
    btn.disabled = true;
    notice($("#demo-msg"), "Pretraga u toku… (prvi put se učitavaju model i indeksi)");
    try {
      const res = await api("/api/demo/search", { method: "POST", body: JSON.stringify({ query, k: Number($("#demo-k").value) }) });
      $("#demo-msg").classList.add("hidden");
      renderDemo(res);
      demoStatus();
    } catch (err) {
      notice($("#demo-msg"), "Greška: " + esc(err.message), true);
    } finally {
      btn.disabled = false;
    }
  });
}

/* ================================================================== EKSPERIMENT */
const X = { cfg: null, polling: null, wasRunning: false };
const PARAMS = ["", "nprobe", "efSearch", "quantizer_efSearch", "k_factor"];

const parseList = (s) => String(s).split(/[,;\s]+/).map((v) => v.trim()).filter(Boolean).map(Number).filter(Number.isFinite);
function parseKV(s) {
  const out = {};
  for (const part of String(s).split(/[,;]+/)) {
    const [k, v] = part.split("=").map((t) => (t || "").trim());
    if (k && v !== "" && Number.isFinite(Number(v))) out[k] = Number(v);
  }
  return out;
}
const kvText = (o) => Object.entries(o || {}).map(([k, v]) => `${k}=${v}`).join(", ");

async function initExperiment() {
  if (!X.cfg) {
    try {
      X.cfg = await api("/api/config");
      fillForm(X.cfg);
    } catch (e) {
      notice($("#exp-msg"), "Konfiguracija nije učitana: " + esc(e.message), true);
    }
  }
  pollOnce();
}

function fillForm(cfg) {
  const ds = cfg.dataset || {};
  $("#ds-name").value = ds.name || "sift1m";
  $("#ds-nbase").value = ds.n_base ?? "";
  $("#ds-nq").value = ds.n_queries ?? "";
  $("#ds-path").value = ds.path ?? ds.base ?? "";
  $("#ds-dim").value = ds.dim ?? 128;
  $("#cfg-k").value = cfg.k;
  $("#cfg-threads").value = cfg.threads;
  $("#cfg-repeats").value = cfg.repeats;
  $("#cfg-maxtrain").value = cfg.max_train;
  $("#idx-list").innerHTML = "";
  (cfg.indexes || []).forEach(addIndexRow);
}

function addIndexRow(ic = {}) {
  const div = document.createElement("div");
  div.className = "idx" + (ic.enabled === false ? " off" : "");
  const opts = PARAMS.map((p) => `<option value="${p}"${(ic.param || "") === p ? " selected" : ""}>${p || "bez parametra"}</option>`).join("");
  div.innerHTML = `
    <input type="checkbox" class="i-enabled" aria-label="Uključi indeks" ${ic.enabled === false ? "" : "checked"}>
    <div class="idx-grid">
      <label class="field">NAZIV<input class="i-name" value="${esc(ic.name || "")}"></label>
      <label class="field">FACTORY<input class="i-factory" value="${esc(ic.factory || "")}" placeholder="npr. IVF4096,Flat"></label>
      <label class="field">PARAMETAR<select class="i-param">${opts}</select></label>
      <label class="field">VREDNOSTI<input class="i-values" value="${esc((ic.values || []).join(", "))}" placeholder="npr. 1, 4, 16, 64"></label>
      <label class="field">FIKSNO PRI PRETRAZI<input class="i-fixed" value="${esc(kvText(ic.search_params))}" placeholder="npr. k_factor=4"></label>
      <label class="field">IZGRADNJA<input class="i-build" value="${esc(kvText(ic.build))}" placeholder="npr. efConstruction=40"></label>
    </div>
    <button type="button" class="btn btn-icon i-remove" aria-label="Ukloni indeks">✕</button>`;
  div.querySelector(".i-enabled").addEventListener("change", (e) => div.classList.toggle("off", !e.target.checked));
  div.querySelector(".i-remove").addEventListener("click", () => div.remove());
  $("#idx-list").appendChild(div);
}

function collectConfig() {
  const base = X.cfg || {};
  const name = $("#ds-name").value;
  const ds = { name };
  const nb = $("#ds-nbase").value, nq = $("#ds-nq").value, path = $("#ds-path").value.trim();
  if (nb) ds.n_base = Number(nb); else if (name === "random") ds.n_base = 100000;
  if (nq) ds.n_queries = Number(nq);
  if (name === "random") ds.dim = Number($("#ds-dim").value || 128);
  if (path) { if (name === "npy") ds.base = path; else ds.path = path; }
  const indexes = [...document.querySelectorAll("#idx-list .idx")].map((div) => {
    const ic = {
      name: div.querySelector(".i-name").value.trim() || div.querySelector(".i-factory").value.trim(),
      factory: div.querySelector(".i-factory").value.trim(),
      enabled: div.querySelector(".i-enabled").checked,
      search_params: parseKV(div.querySelector(".i-fixed").value),
      build: parseKV(div.querySelector(".i-build").value),
    };
    const p = div.querySelector(".i-param").value;
    if (p) { ic.param = p; ic.values = parseList(div.querySelector(".i-values").value); }
    return ic;
  }).filter((ic) => ic.factory);
  return {
    ...base, dataset: ds,
    k: Number($("#cfg-k").value), threads: Number($("#cfg-threads").value),
    repeats: Number($("#cfg-repeats").value), max_train: Number($("#cfg-maxtrain").value),
    indexes,
  };
}

function stepIcon(status) {
  if (status === "done") return '<span class="st-icon st-done"><svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="#fff" stroke-width="3" aria-hidden="true"><path d="M5 12l5 5L20 7"/></svg></span>';
  if (status === "running") return '<span class="st-icon st-run"><i></i></span>';
  if (status === "error") return '<span class="st-icon st-error">!</span>';
  return '<span class="st-icon st-wait"></span>';
}

function renderStatus(st) {
  if (st.steps.length) {
    $("#exp-steps").innerHTML = st.steps.map((s) => `
      <li class="${s.status === "waiting" ? "waiting" : ""}">${stepIcon(s.status)}
        <div class="st-body"><span class="st-title">${esc(s.title)}</span><span class="st-detail">${esc(s.detail || (s.status === "waiting" ? "čeka" : ""))}</span>
        ${s.status === "running" && s.progress != null ? `<span class="progress"><i style="width:${Math.round(s.progress * 100)}%"></i></span>` : ""}</div></li>`).join("");
  }
  const log = $("#exp-log");
  const atBottom = log.scrollTop + log.clientHeight >= log.scrollHeight - 20;
  log.textContent = st.log.join("\n");
  if (atBottom) log.scrollTop = log.scrollHeight;
  const badge = $("#exp-badge");
  badge.className = "badge";
  if (st.running) { badge.textContent = "u toku"; badge.classList.add("run"); }
  else if (st.error) { badge.textContent = st.error === "zaustavljeno" ? "zaustavljeno" : "greška"; badge.classList.add("err"); }
  else if (st.finished) { badge.textContent = "završeno"; badge.classList.add("ok"); }
  else badge.textContent = "nije pokrenut";
  $("#exp-start").disabled = st.running;
  $("#exp-stop").disabled = !st.running;
  if (X.wasRunning && !st.running) {
    if (st.output && !st.error) {
      R.file = st.output;
      notice($("#exp-msg"), `Eksperiment je završen: results/${esc(st.output)} · <a href="#rezultati">Otvori rezultate</a>`);
    } else if (st.error) {
      notice($("#exp-msg"), "Eksperiment nije završen: " + esc(st.error), st.error !== "zaustavljeno");
    }
  }
  X.wasRunning = st.running;
  if (st.running && !X.polling) X.polling = setInterval(pollOnce, 1000);
  if (!st.running && X.polling) { clearInterval(X.polling); X.polling = null; }
}

async function pollOnce() {
  try { renderStatus(await api("/api/experiment/status")); } catch (_) { /* server se možda restartuje */ }
}

function bindExperiment() {
  $("#idx-add").addEventListener("click", () => addIndexRow({ enabled: true }));
  $("#exp-save").addEventListener("click", async () => {
    try {
      const cfg = collectConfig();
      await api("/api/config", { method: "POST", body: JSON.stringify(cfg) });
      X.cfg = cfg;
      notice($("#exp-msg"), "Konfiguracija je sačuvana u config/experiment.yaml.");
    } catch (e) {
      notice($("#exp-msg"), "Greška: " + esc(e.message), true);
    }
  });
  $("#exp-start").addEventListener("click", async () => {
    const cfg = collectConfig();
    if (!cfg.indexes.some((i) => i.enabled)) { notice($("#exp-msg"), "Uključi bar jedan indeks.", true); return; }
    try {
      $("#exp-msg").classList.add("hidden");
      renderStatus(await api("/api/experiment/start", { method: "POST", body: JSON.stringify(cfg) }));
    } catch (e) {
      notice($("#exp-msg"), "Greška: " + esc(e.message), true);
    }
  });
  $("#exp-stop").addEventListener("click", async () => {
    try { renderStatus(await api("/api/experiment/stop", { method: "POST" })); } catch (e) { notice($("#exp-msg"), esc(e.message), true); }
  });
}

/* ------------------------------------------------------------------ start */
bindResults();
bindDemo();
bindExperiment();
route();
