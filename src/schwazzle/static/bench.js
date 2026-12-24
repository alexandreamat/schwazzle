// The bench page: does the score rank speakers as American listeners did? Every speaker the
// score was fitted on (benchview.py, written by bench/fit.py): the listeners' rating against
// the score from a fit that never saw them, or against one dimension alone; the speakers the
// two disagree on most; every one to hear and to open in the Lab.
// Shares the page's globals (index.html, live.js, lab.js): $, api, esc, C, palette,
// showScreen, decode, playSpan, problem, setStatus, renderDrill, drill.

const bench = { data: null, view: "score", focus: null };
const BENCH_GROUP = { learner: "Learners", native: "American natives" };
const benchColor = (g) => (g === "native" ? C.native : C.accent);

async function openBench() {
  showScreen("bench");
  palette();
  if (!bench.data) {
    $("bench-body").innerHTML = '<p class="muted spin">Loading the bench…</p>';
    try {
      bench.data = await api("/api/bench");
    } catch (e) {
      $("bench-body").innerHTML = "";
      return problem($("bench-status"), e.code || "BENCH", e.message);
    }
  }
  drawBench();
}

// x: the listeners' rating; y: the score, or one dimension's distance in native spreads.
function benchPoints() {
  const { speakers, spread } = bench.data, k = bench.view;
  return speakers.map((s) => ({
    s, x: s.rating,
    y: k === "score" ? s.score : s.distances?.[k] == null ? null : s.distances[k] / spread[k],
  })).filter((p) => p.y != null);
}

function drawBench() {
  palette();
  const d = bench.data, f = d.fitted, dims = d.dimensions.filter((m) => m.id in d.spread);
  const chip = (id, name) => `<button class="chip" data-view="${id}" aria-pressed="${bench.view === id}">${esc(name)}</button>`;
  const learners = d.speakers.filter((s) => s.group === "learner"), natives = d.speakers.filter((s) => s.group === "native");
  $("bench-body").innerHTML = `
    <p class="explain">${learners.length} learners and ${natives.length} American natives from the Speech Accent Archive, all reading “Please call Stella”. 1,143 American listeners rated the learners from 1 (very foreign) to 7 (native-like), shown here as 0 to 100 (Wieling et al. 2014). Every score comes from a fit that never saw that speaker.</p>
    <div class="chips">${chip("score", "The score")}${dims.map((m) => chip(m.id, m.name)).join("")}</div>
    <div class="card">${benchScatter(benchPoints())}</div>
    <div id="bench-pick"></div>
    <h3>Where the score and the listeners disagree most</h3>
    <div id="bench-list"></div>
    <p class="small muted">Fitted ${f.speakers} speakers; learners left out: r = ${f.learners_left_out_r}, ρ = ${f.learners_left_out_rho}; whole language family left out: r = ${f.families_learners_left_out_r ?? "–"}.</p>`;
  for (const b of $("bench-body").querySelectorAll("[data-view]")) b.addEventListener("click", () => { bench.view = b.dataset.view; drawBench(); });
  for (const c of $("bench-body").querySelectorAll("[data-pick]")) c.addEventListener("click", () => { bench.focus = c.dataset.pick; drawBench(); });
  benchPick();
  benchList();
}

// A scatter, each dot a speaker: full ticks, axis titles with units, the chart's title, and
// r over the learners (natives all share one rating, so they would only inflate it).
function benchScatter(pts) {
  const W = 520, H = 400, L = 48, B = 46, T = 34, R = 12, score = bench.view === "score";
  const dim = bench.data.dimensions.find((m) => m.id === bench.view);
  const ys = score ? [0, 20, 40, 60, 80, 100] : niceTicks(0, Math.max(...pts.map((p) => p.y), 1), 5);
  const y1 = ys.at(-1), X = (v) => L + v / 100 * (W - L - R), Y = (v) => H - B - v / y1 * (H - B - T);
  const lr = pts.filter((p) => p.s.group === "learner"), r = pearson(lr.map((p) => p.x), lr.map((p) => p.y));
  let s = "";
  for (const v of [0, 20, 40, 60, 80, 100]) s += `<line x1="${X(v)}" x2="${X(v)}" y1="${Y(0)}" y2="${Y(y1)}" stroke="${C.grid}"/><text x="${X(v)}" y="${Y(0) + 15}" text-anchor="middle" style="font-size:11px;fill:${C.muted}">${v}</text>`;
  for (const v of ys) s += `<line x1="${L}" x2="${W - R}" y1="${Y(v)}" y2="${Y(v)}" stroke="${C.grid}"/><text x="${L - 6}" y="${Y(v) + 4}" text-anchor="end" style="font-size:11px;fill:${C.muted}">${fmtTick(v)}</text>`;
  if (score) s += `<line x1="${X(0)}" y1="${Y(0)}" x2="${X(100)}" y2="${Y(100)}" stroke="${C.axis}" stroke-dasharray="5 4"/>`;
  for (const p of [...pts].sort((a, b) => (a.s.group === "native") - (b.s.group === "native"))) {
    const on = bench.focus === p.s.speaker, cx = X(p.x).toFixed(1), cy = Y(Math.min(p.y, y1)).toFixed(1);
    s += `<circle cx="${cx}" cy="${cy}" r="${on ? 7 : 4}" fill="${benchColor(p.s.group)}" fill-opacity=".75" stroke="${on ? C.fg : C.bg}" stroke-width="${on ? 2.5 : 1}"/>`;
    s += `<circle data-pick="${esc(p.s.speaker)}" cx="${cx}" cy="${cy}" r="10" fill="transparent" style="cursor:pointer"><title>${esc(p.s.speaker)}</title></circle>`;
  }
  const title = score ? "The score against the listeners" : `${dim.name} alone against the listeners`;
  const alone = score ? "" : `, ρ = ${(bench.data.alone[bench.view] ?? NaN).toFixed(2)}`;
  s += `<text x="${L}" y="18" style="font-size:14px;font-weight:700;fill:${C.fg}">${esc(title)}</text>`;
  s += `<text x="${W - R}" y="18" text-anchor="end" style="font-size:12px;fill:${C.fg}">learners r = ${Number.isNaN(r) ? "–" : r.toFixed(2)}${alone}</text>`;
  s += `<text x="${(L + W - R) / 2}" y="${H - 8}" text-anchor="middle" style="font-size:11.5px;fill:${C.fg}">American listeners' rating (%)</text>`;
  const yTitle = score ? "Schwazzle score (%)" : `${dim.name}: distance from the model (native spreads)`;
  s += `<text transform="translate(13 ${(Y(0) + Y(y1)) / 2}) rotate(-90)" text-anchor="middle" style="font-size:11.5px;fill:${C.fg}">${esc(yTitle)}</text>`;
  const legend = Object.entries(BENCH_GROUP).map(([g, n]) => `<span><i style="background:${benchColor(g)}"></i>${n}</span>`).join("");
  return `<div class="bench-chart"><svg viewBox="0 0 ${W} ${H}">${s}</svg>
    <div class="legend small">${legend}${score ? "<span>dashed: perfect agreement</span>" : ""}</div>
    ${score ? "" : `<p class="small muted">Measured as: ${esc(dim.unit)}. Divided by how much natives vary on it.</p>`}</div>`;
}

// The tapped speaker: who, both numbers, to hear and to open.
function benchPick() {
  const box = $("bench-pick"), s = bench.data.speakers.find((x) => x.speaker === bench.focus);
  if (!s) return (box.innerHTML = "");
  box.innerHTML = `<div class="card">${benchRow(s)}</div>`;
  benchBind(box);
}

function benchRow(s) {
  const bar = (v, col) => `<span class="bench-bar"><i style="width:${v}%;background:${col}"></i></span><span class="small">${Math.round(v)}</span>`;
  const lang = s.language && s.language !== "english" ? `, ${esc(s.language)}` : "";
  return `<div><b>${esc(s.speaker)}</b> <span class="muted small">${esc(BENCH_GROUP[s.group])}${lang}</span></div>
    <div class="bench-bars"><span class="small muted">Listeners</span>${bar(s.rating, C.muted)}<span class="small muted">Score</span>${bar(s.score, benchColor(s.group))}</div>
    ${s.attempt ? `<div class="row"><button class="secondary grow" data-play="${esc(s.attempt)}">▶ Listen</button><button class="secondary grow" data-lab="${esc(s.speaker)}">Open in the Lab</button></div>` : ""}`;
}

function benchBind(box) {
  for (const b of box.querySelectorAll("[data-play]")) b.addEventListener("click", () => benchPlay(b.dataset.play, b));
  for (const b of box.querySelectorAll("[data-lab]")) b.addEventListener("click", () => benchOpenInLab(bench.data.speakers.find((s) => s.speaker === b.dataset.lab)));
}

// The learners furthest from the listeners either way, and the natives the score puts lowest.
function benchList() {
  const sp = bench.data.speakers.filter((s) => s.score != null);
  const off = sp.filter((s) => s.group === "learner").sort((a, b) => Math.abs(b.score - b.rating) - Math.abs(a.score - a.rating)).slice(0, 8);
  const low = sp.filter((s) => s.group === "native").sort((a, b) => a.score - b.score).slice(0, 4);
  const box = $("bench-list");
  box.innerHTML = [...off, ...low].map((s) => `<div class="bench-row">${benchRow(s)}</div>`).join("");
  benchBind(box);
}

// Round tick values covering lo..hi, about n of them.
function niceTicks(lo, hi, n = 6) {
  const span = hi - lo || 1, raw = span / n, mag = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 2.5, 5, 10].map((k) => k * mag).find((s) => span / s <= n) || 10 * mag;
  const out = [];
  for (let v = Math.floor(lo / step) * step; v <= hi + step * 0.999; v += step) out.push(Math.round(v / step) * step);
  return out;
}

const fmtTick = (v) => (Math.abs(v) >= 10 || Number.isInteger(v) ? String(Math.round(v * 10) / 10) : v.toFixed(Math.abs(v) < 1 ? 2 : 1).replace(/0+$/, "").replace(/\.$/, ""));

function pearson(a, b) {
  const n = a.length, ma = a.reduce((s, v) => s + v, 0) / n, mb = b.reduce((s, v) => s + v, 0) / n;
  let sab = 0, saa = 0, sbb = 0;
  for (let i = 0; i < n; i++) { sab += (a[i] - ma) * (b[i] - mb); saa += (a[i] - ma) ** 2; sbb += (b[i] - mb) ** 2; }
  return saa && sbb ? sab / Math.sqrt(saa * sbb) : NaN;
}

const benchTakes = new Map();  // attempt id -> its saved result (with audio urls)

async function benchTake(id) {
  if (!benchTakes.has(id)) benchTakes.set(id, await api(`/api/bench/attempts/${id}`));
  return benchTakes.get(id);
}

async function benchPlay(id, button) {
  try {
    const d = await benchTake(id);
    await decode(d.you.audio_url);
    playSpan(d.you.audio_url, 0, 1e9, button, "you");
  } catch (e) { problem($("bench-status"), "BENCH-PLAY", e.message); }
}

// A bench speaker's take in the Lab, as if it were yours: the timeline, the scores, the parts.
async function benchOpenInLab(s) {
  try {
    const d = { ...(await benchTake(s.attempt)), bench: { speaker: s.speaker } };
    await openInLab(d, ["Back to the bench", openBench]);
  } catch (e) { problem($("bench-status"), "BENCH-OPEN", e.message); }
}
