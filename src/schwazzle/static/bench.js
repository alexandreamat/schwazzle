// The bench page, a console: the voice bench's natives and learners (benchview.py). What
// the classifier hears (the accents to add up are chosen here), each dimension's distance from
// the native model against it (distance.py), and all of them combined as a vector's length,
// with weights to slide or fit; then every speaker to hear, rate and open in the Lab.
// Shares the page's globals (index.html, live.js, lab.js): $, api, esc, accent, C, palette,
// width, showScreen, decode, renderDrill, drill, result.

const bench = { rows: null, dims: [], accents: null, weights: {}, power: 2, formula: "B", param: null, focus: null, error: "" };

// The classifier's verdict to model: its probabilities of the chosen accents, added up. Western
// native English by default: a native of any of these sounds native; Indian, Jamaican,
// Singaporean... English are left out, as they carry an accent a learner wouldn't aim for.
const WESTERN = ["American", "Canadian", "English", "Irish", "Scottish", "Welsh", "Australian", "New zealand"];
const BENCH_GROUP = { native: "natives (born in the USA)", learner: "learners" };

async function openBench() {
  showScreen("bench");
  palette();
  if (!bench.rows) {
    $("bench-body").innerHTML = '<p class="muted spin">Loading the bench…</p>';
    try {
      const d = await api("/api/bench");
      bench.rows = d.rows.filter((r) => r.group in BENCH_GROUP);
      bench.dims = d.dimensions;
      for (const m of bench.dims) bench.weights[m.id] = 1;
      bench.accents = new Set(WESTERN);
    } catch (e) {
      bench.error = e.message;
    }
  }
  drawBench();
}

// The classifier's score of a row, in %: the chosen accents' probabilities added up.
function benchTarget(r) {
  if (!r.accents || !Object.keys(r.accents).length) return null;
  let s = 0;
  for (const [k, v] of Object.entries(r.accents)) if (bench.accents.has(k)) s += v;
  return 100 * Math.min(1, s);
}

// Each dimension on one scale: the measured distance from the model voice in natives'
// standard deviations (how much natives differ among themselves). 0 only for a perfect match
// with the model.
function benchScales() {
  const out = {};
  for (const m of bench.dims) {
    const v = bench.rows.filter((r) => r.group === "native").map((r) => r.distances?.[m.id]).filter((x) => x != null);
    const mean = v.reduce((a, b) => a + b, 0) / (v.length || 1);
    const sd = Math.sqrt(v.reduce((a, b) => a + (b - mean) ** 2, 0) / (v.length || 1));
    out[m.id] = v.length >= 3 && sd > 0 ? { mean, sd } : null;
  }
  return out;
}

function benchDistance(r, id, scales) {
  const raw = r.distances?.[id], k = scales[id];
  return raw == null || !k ? null : raw / k.sd;
}

// The combined distance: the length of the vector of weighted dimensions, (Σ (w·d)^p)^(1/p).
// p = 2: the usual (Euclidean) length; the higher p, the more the worst dimension decides
// alone; p = ∞: the worst dimension only (one thing gives the accent away).
function benchCombined(r, scales, weights = bench.weights, p = bench.power) {
  if (!r.distances) return null;
  let s = 0, worst = 0, any = false;
  for (const m of bench.dims) {
    const d = benchDistance(r, m.id, scales);
    if (d == null) continue;
    const x = weights[m.id] * d;
    s += x ** p;
    worst = Math.max(worst, x);
    any = true;
  }
  if (!any) return null;
  return p === Infinity ? worst : s ** (1 / p);
}

// Formula A, the listener model: each dimension is a chance to give the accent away, and you
// pass as native only if none does: N = Π e^(−λ·w·d) = e^(−λ Σ w·d), in %. λ puts the
// prediction on the classifier's scale: the one with the least squared error.
function benchSum(r, scales, weights = bench.weights) {
  if (!r.distances) return null;
  let s = 0, any = false;
  for (const m of bench.dims) {
    const d = benchDistance(r, m.id, scales);
    if (d == null) continue;
    s += weights[m.id] * d;
    any = true;
  }
  return any ? s : null;
}

function benchLambda(rows, scales, weights = bench.weights) {
  const pts = rows.map((r) => [benchSum(r, scales, weights), benchTarget(r)]).filter(([x, y]) => x != null && y != null);
  const err = (k) => { const l = Math.exp(k); let e = 0; for (const [x, y] of pts) e += (100 * Math.exp(-l * x) - y) ** 2; return e; };
  let a = -12, b = 3;  // golden-section search on log λ
  for (let i = 0; i < 60; i++) {
    const c = b - (b - a) / 1.618, d = a + (b - a) / 1.618;
    if (err(c) < err(d)) b = d; else a = c;
  }
  return Math.exp((a + b) / 2);
}

// Formula B, the listener model with a threshold: 100 / (1 + e^(D − c)), D = Σ w·d. Below
// the threshold c you are heard as native, above it not, with a smooth switch between
// (logistic regression, the usual model of a listener's yes or no). c: the D with the least
// squared error against the classifier.
const benchLogistic = (x, c) => 100 / (1 + Math.exp(Math.max(-50, Math.min(50, x - c))));

function benchThreshold(rows, scales, weights = bench.weights) {
  const pts = rows.map((r) => [benchSum(r, scales, weights), benchTarget(r)]).filter(([x, y]) => x != null && y != null);
  const err = (c) => { let e = 0; for (const [x, y] of pts) e += (benchLogistic(x, c) - y) ** 2; return e; };
  let a = 0, b = Math.max(1, ...pts.map(([x]) => x));  // golden-section search on c
  for (let i = 0; i < 60; i++) {
    const c = b - (b - a) / 1.618, d = a + (b - a) / 1.618;
    if (err(c) < err(d)) b = d; else a = c;
  }
  return (a + b) / 2;
}

// The formula's own number for the given weights: A's λ or B's c.
function benchParam(rows, scales, weights = bench.weights) {
  return bench.formula === "A" ? benchLambda(rows, scales, weights) : bench.formula === "B" ? benchThreshold(rows, scales, weights) : null;
}

function benchPredicted(r, scales, weights = bench.weights, param = bench.param) {
  const x = benchSum(r, scales, weights);
  if (x == null || param == null) return null;
  return bench.formula === "A" ? 100 * Math.exp(-param * x) : benchLogistic(x, param);
}

const benchPredicts = () => bench.formula !== "C";

// What section 3 plots for a speaker: the predicted % native (A, B), or C's distance.
function benchScore(r, scales, weights = bench.weights, param = bench.param) {
  return benchPredicts() ? benchPredicted(r, scales, weights, param) : benchCombined(r, scales, weights);
}

function drawBench() {
  const body = $("bench-body");
  if (bench.error) return (body.innerHTML = `<p class="bad-t">${esc(bench.error)}</p>`);
  const all = bench.rows || [];
  if (!all.length) {
    body.innerHTML = `<p>The bench hasn't been run on this computer yet. Run it with
      <code>uv run pytest -m bench</code> (about an hour the first time); its speakers then show here.</p>`;
    return;
  }
  const labels = [...new Set(all.flatMap((r) => Object.keys(r.accents || {})))].sort();
  const missing = !all.some((r) => r.distances);
  body.innerHTML = `
    <div class="card"><h3>1. What the classifier hears</h3>
      <p class="small muted">Its probabilities of the ticked accents, added up, for each speaker. Natives should pile up on the right.</p>
      <div class="chips bench-accents">
        <button class="secondary" data-preset="western">Western native English</button>
        <button class="secondary" data-preset="american">American only</button>
        ${labels.map((k) => `<label class="chip"><input type="checkbox" data-accent="${esc(k)}" ${bench.accents.has(k) ? "checked" : ""}> ${esc(k)}</label>`).join("")}
      </div>
      <div id="bench-hist"></div></div>
    <div class="card"><h3>2. Each dimension alone</h3>
      <p class="small muted">Each dot is a speaker; tap one to see and hear them. Across: the measured distance from the model voice, counted in native spreads (how much natives differ among themselves), so the dimensions share one unit. 0 only for a perfect match with the model. Up: the classifier. Line: least squares. r: Pearson correlation.</p>
      ${missing ? '<p class="bad-t small">The bench results have no distances yet: run the bench again.</p>' : ""}
      <div id="bench-dims" class="bench-grid"></div></div>
    <div class="card"><h3>3. All dimensions combined</h3>
      <p class="small muted"><b>B, listener with a threshold:</b> predicted % native = 100 / (1 + e<sup>Σ w·d − c</sup>). The weighted distances add up; below the threshold c you are heard as native, above it not, with a smooth switch between. Any one dimension can push you over: one big distance is enough. c is set automatically; a perfect prediction lies on the dashed diagonal.
      <b>A, listener from 0:</b> 100 × e<sup>−λ Σ w·d</sup>: only a perfect match with the model voice is 100%, so a dimension where natives too sit far from it (vowel position, rhythm) can't get weight without failing the natives.
      <b>C, power mean:</b> distance = (Σ (w·d)<sup>p</sup>)<sup>1/p</sup>; p = 1 adds up, p = ∞ takes only the worst dimension.
      Slide the weights (w), or let the fit pick them: one weight at a time, kept if the prediction gets closer to the classifier (A: smaller error; C: stronger correlation). Left out: each speaker predicted with weights fitted without them, the honest figure.</p>
      <div id="bench-weights" class="bench-weights"></div>
      <div class="row"><label class="small">Formula <select id="bench-formula"><option value="B" ${bench.formula === "B" ? "selected" : ""}>B, listener with a threshold</option><option value="A" ${bench.formula === "A" ? "selected" : ""}>A, listener from 0</option><option value="C" ${bench.formula === "C" ? "selected" : ""}>C, power mean</option></select></label><label class="small" ${benchPredicts() ? "hidden" : ""}>p <select id="bench-power">${[1, 2, 4, 8, Infinity].map((p) => `<option value="${p}" ${p === bench.power ? "selected" : ""}>${p === Infinity ? "∞ (worst only)" : p}</option>`).join("")}</select></label><button id="bench-fit">Fit the weights</button><button class="secondary" id="bench-reset">All weights 1</button><span id="bench-fit-note" class="small muted"></span></div>
      <div class="bench-grid"><div id="bench-combined"></div><div id="bench-combined-hist"></div></div></div>
    <div id="bench-pick" class="card bench-pick" hidden></div>
    <h3>Speakers</h3>
    <p class="small muted">Lowest on the classifier first. Rate how native each one sounds to you.</p>
    <div id="bench-list"></div>`;
  for (const b of body.querySelectorAll("[data-preset]")) {
    b.addEventListener("click", () => { bench.accents = new Set(b.dataset.preset === "western" ? WESTERN : ["American"]); drawBench(); });
  }
  for (const c of body.querySelectorAll("[data-accent]")) {
    c.addEventListener("change", () => { c.checked ? bench.accents.add(c.dataset.accent) : bench.accents.delete(c.dataset.accent); drawBenchCharts(); });
  }
  $("bench-fit").addEventListener("click", () => {
    const scales = benchScales(), rows = all.filter((r) => benchTarget(r) != null && r.distances);
    bench.weights = benchFit(rows, scales);
    $("bench-fit-note").textContent = "Fitting without each speaker in turn…";
    setTimeout(() => {
      const pred = rows.map((r) => {
        const rest = rows.filter((q) => q.speaker !== r.speaker), w = benchFit(rest, scales, bench.formula === "B" ? 6 : 2);
        return [benchScore(r, scales, w, benchParam(rest, scales, w)), benchTarget(r)];
      });
      const r = pearson(pred.map((p) => p[0]), pred.map((p) => p[1]));
      const rms = Math.sqrt(pred.reduce((a, [x, y]) => a + (x - y) ** 2, 0) / pred.length);
      bench.leftOut = benchPredicts() ? `left out: r = ${r.toFixed(2)}, typical miss ${rms.toFixed(0)} points` : `left out: r = ${r.toFixed(2)}`;
      drawBenchWeights();
      drawBenchCharts();
    }, 30);
    drawBenchWeights();
    drawBenchCharts();
  });
  $("bench-formula").addEventListener("change", () => { bench.formula = $("bench-formula").value; bench.leftOut = null; drawBench(); });
  $("bench-power").addEventListener("change", () => { bench.power = Number($("bench-power").value); bench.leftOut = null; drawBenchWeights(); drawBenchCharts(); });
  $("bench-reset").addEventListener("click", () => { for (const m of bench.dims) bench.weights[m.id] = 1; bench.leftOut = null; drawBenchWeights(); drawBenchCharts(); });
  drawBenchWeights();
  drawBenchCharts();
}

function drawBenchWeights() {
  const box = $("bench-weights");
  box.innerHTML = bench.dims.map((m) => `<label><span>${esc(m.name)}</span>
    <input type="range" min="0" max="3" step="0.05" value="${bench.weights[m.id]}" data-weight="${m.id}"><b>${bench.weights[m.id].toFixed(2)}</b></label>`).join("");
  for (const s of box.querySelectorAll("[data-weight]")) {
    s.addEventListener("input", () => {
      bench.weights[s.dataset.weight] = Number(s.value);
      s.nextElementSibling.textContent = Number(s.value).toFixed(2);
      bench.leftOut = null;
      drawBenchCharts();
    });
  }
  $("bench-fit-note").textContent = bench.leftOut || "";
}

// Weights that bring the prediction closest to the classifier, one weight at a time, up or
// down a step, kept if it helps; steps halve. A: the least squared error (λ refitted each
// time); C: the strongest (most negative) correlation. B: by gradient descent.
function benchFit(rows, scales, rounds = 6) {
  if (bench.formula === "B") return benchFitThreshold(rows, scales, rounds * 250);
  const w = {}, ids = bench.dims.map((m) => m.id);
  for (const id of ids) w[id] = 1;
  const y = rows.map(benchTarget);
  const score = bench.formula === "A"
    ? () => { const l = benchLambda(rows, scales, w); let e = 0; rows.forEach((q, i) => { const p = benchPredicted(q, scales, w, l); if (p != null) e += (p - y[i]) ** 2; }); return e; }
    : () => { const r = pearson(rows.map((q) => benchCombined(q, scales, w)), y); return Number.isNaN(r) ? 0 : r; };
  let best = score();
  for (let step = 1, k = 0; k < rounds; k++, step /= 2) {
    for (let again = true, n = 0; again && n < 20; n++) {
      again = false;
      for (const id of ids) {
        for (const d of [step, -step]) {
          const old = w[id];
          w[id] = Math.min(3, Math.max(0, old + d));
          const s = score();
          if (s < best - 1e-6) { best = s; again = true; } else w[id] = old;
        }
      }
    }
  }
  for (const id of ids) w[id] = Math.round(w[id] * 10) / 10;
  return w;
}

// Formula B's weights and threshold together, for the least squared error against the
// classifier: gradient descent (Adam), weights kept within the sliders' 0 to 3.
function benchFitThreshold(rows, scales, steps = 1500) {
  const ids = bench.dims.map((m) => m.id), k = ids.length;
  const X = rows.map((r) => ids.map((id) => benchDistance(r, id, scales) ?? 0)), y = rows.map(benchTarget);
  const th = [...ids.map(() => 0.3), 0];
  th[k] = X.map((x) => x.reduce((a, v) => a + 0.3 * v, 0)).sort((a, b) => a - b)[Math.floor(X.length / 2)];
  const m = th.map(() => 0), v = th.map(() => 0), rate = ids.map(() => 0.01).concat(0.1);
  for (let t = 1; t <= steps; t++) {
    const g = th.map(() => 0);
    X.forEach((x, i) => {
      let z = -th[k];
      for (let j = 0; j < k; j++) z += th[j] * x[j];
      const p = benchLogistic(z, 0), e = 2 * (p - y[i]), slope = -p * (100 - p) / 100;
      for (let j = 0; j < k; j++) g[j] += e * slope * x[j];
      g[k] -= e * slope;
    });
    const lr = t < steps / 2 ? 1 : 0.3;
    for (let j = 0; j <= k; j++) {
      m[j] = 0.9 * m[j] + 0.1 * g[j];
      v[j] = 0.999 * v[j] + 0.001 * g[j] * g[j];
      const mh = m[j] / (1 - 0.9 ** t), vh = v[j] / (1 - 0.999 ** t);
      th[j] -= lr * rate[j] * mh / (Math.sqrt(vh) + 1e-8);
      if (j < k) th[j] = Math.min(3, Math.max(0, th[j]));
    }
  }
  const w = {};
  ids.forEach((id, j) => { w[id] = Math.round(th[j] * 20) / 20; });
  return w;
}

function drawBenchCharts() {
  const rows = bench.rows, scales = benchScales(), target = "classifier (% " + (bench.accents.size === 1 ? [...bench.accents][0] : "native English") + ")";
  $("bench-hist").innerHTML = benchHistogram(rows.map((r) => [benchTarget(r), r.group]), { title: "Classifier score by group", x: target, from: 0, to: 100, bin: 5 });
  $("bench-dims").innerHTML = bench.dims.map((m) => benchScatterSvg(
    rows.map((r) => ({ x: benchDistance(r, m.id, scales), y: benchTarget(r), group: r.group, speaker: r.speaker })),
    { title: m.name, x: "distance from the model voice (native spreads)", y: target, small: true, note: m.unit })).join("");
  bench.param = benchParam(rows.filter((r) => benchTarget(r) != null && r.distances), scales);
  const combined = rows.map((r) => ({ x: benchScore(r, scales), y: benchTarget(r), group: r.group, speaker: r.speaker }));
  if (benchPredicts()) {
    const pts = combined.filter((p) => p.x != null && p.y != null);
    const rms = Math.sqrt(pts.reduce((a, p) => a + (p.x - p.y) ** 2, 0) / (pts.length || 1));
    $("bench-combined").innerHTML = benchScatterSvg(combined, { title: "Predicted % native vs the classifier", x: `${bench.formula === "A" ? `Schwazzle: 100 × e^(−λ Σ w·d), %   (λ = ${bench.param.toPrecision(2)}` : `Schwazzle: 100 / (1 + e^(Σ w·d − c)), %   (c = ${bench.param.toFixed(1)}`}, typical miss ${rms.toFixed(0)} points)`, y: target, xFrom: 0, xTo: 100, diagonal: true, xShort: "predicted %" });
    $("bench-combined-hist").innerHTML = benchHistogram(combined.map((p) => [p.x, p.group]), { title: "Predicted % native by group", x: "Schwazzle's predicted % native", from: 0, to: 100, bin: 5 });
  } else {
    $("bench-combined").innerHTML = benchScatterSvg(combined, { title: "Combined distance vs the classifier", x: "combined distance from the model voice (native spreads)", y: target });
    const top = Math.max(1, ...combined.map((p) => p.x ?? 0));
    $("bench-combined-hist").innerHTML = benchHistogram(combined.map((p) => [p.x, p.group]), { title: "Combined distance by group", x: "combined distance from the model voice (native spreads)", nativeLow: true, from: 0, to: niceTicks(0, top).at(-1), bin: niceTicks(0, top)[1] / 2 });
  }
  benchList($("bench-list"), rows);
  for (const c of $("bench-body").querySelectorAll("[data-pick]")) {
    c.addEventListener("click", () => { bench.focus = c.dataset.pick; drawBenchCharts(); });
  }
  benchPick(scales);
}

// The tapped speaker, kept in view at the bottom: who, what the classifier hears, each
// dimension's raw measurement and its distance beyond the natives; to hear and open.
function benchPick(scales) {
  const box = $("bench-pick"), r = bench.rows.find((x) => x.speaker === bench.focus);
  if (!r) return (box.hidden = true);
  box.hidden = false;
  const f = (v, d = 2) => (v == null ? "–" : v.toFixed(d));
  const dims = bench.dims.map((m) => `<tr><th>${esc(m.name)}</th><td>${f(r.distances?.[m.id], 3)}</td><td>${f(benchDistance(r, m.id, scales), 1)}</td><td class="muted">${esc(m.unit)}</td></tr>`).join("");
  box.innerHTML = `<button class="secondary bench-close" aria-label="Close">✕</button>
    <b>${esc(r.speaker)}</b> <span class="muted small">${esc(BENCH_GROUP[r.group])}${r.language && r.language !== "english" ? ", " + esc(r.language) : ""}</span>
    <div class="small">Classifier: <b>${f(benchTarget(r), 0)}%</b>   ${benchPredicts() ? `Schwazzle predicts: <b>${f(benchPredicted(r, scales), 0)}%</b>` : `Combined distance: <b>${f(benchCombined(r, scales), 1)}</b>`}</div>
    <table class="bench-stats small"><tr><th></th><th>measured</th><th>distance</th><th class="muted">measured as</th></tr>${dims}</table>
    <div class="row">${r.attempt ? `<button data-pick-play="${esc(r.attempt)}">▶ Listen</button><button class="secondary" data-pick-lab="${esc(r.attempt)}">Open in the Lab</button>` : '<span class="small muted">No take to play.</span>'}</div>`;
  box.querySelector(".bench-close").addEventListener("click", () => { bench.focus = null; drawBenchCharts(); });
  box.querySelector("[data-pick-play]")?.addEventListener("click", (e) => benchPlay(r.attempt, e.currentTarget));
  box.querySelector("[data-pick-lab]")?.addEventListener("click", () => benchOpenInLab(r.attempt, r));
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

// A scatter, each point a speaker: ticks on both axes, axis titles, the least-squares line
// and Pearson's r in the title.
function benchScatterSvg(points, o) {
  const pts = points.filter((p) => p.x != null && p.y != null && Number.isFinite(p.x));
  const W = o.small ? 330 : 520, H = o.small ? 290 : 420, L = 46, B = 44, T = 30, R = 10;
  if (pts.length < 3) return `<div class="bench-chart"><b>${esc(o.title)}</b><p class="small muted">Too few speakers measured (${pts.length}).</p></div>`;
  const lo = Math.min(...pts.map((p) => p.x)), hi = Math.max(...pts.map((p) => p.x));
  const xs = o.xTo != null ? niceTicks(o.xFrom, o.xTo, 5) : niceTicks(lo, hi), ys = niceTicks(0, 100, 5);
  const x0 = xs[0], x1 = xs.at(-1), X = (v) => L + (v - x0) / (x1 - x0) * (W - L - R), Y = (v) => H - B - v / 100 * (H - B - T);
  const col = { native: C.ref, learner: C.you };
  const r = pearson(pts.map((p) => p.x), pts.map((p) => p.y));
  const mx = pts.reduce((s, p) => s + p.x, 0) / pts.length, my = pts.reduce((s, p) => s + p.y, 0) / pts.length;
  const slope = pts.reduce((s, p) => s + (p.x - mx) * (p.y - my), 0) / (pts.reduce((s, p) => s + (p.x - mx) ** 2, 0) || 1);
  const line = (v) => my + slope * (v - mx);  // the least-squares line, wherever it falls
  let s = "";
  for (const v of xs) s += `<line x1="${X(v)}" x2="${X(v)}" y1="${Y(0)}" y2="${Y(100)}" stroke="${C.grid}"/><text x="${X(v)}" y="${Y(0) + 14}" text-anchor="middle" style="font-size:10px;fill:${C.muted}">${fmtTick(v)}</text>`;
  for (const v of ys) s += `<line x1="${L}" x2="${W - R}" y1="${Y(v)}" y2="${Y(v)}" stroke="${C.grid}"/><text x="${L - 5}" y="${Y(v) + 4}" text-anchor="end" style="font-size:10px;fill:${C.muted}">${v}</text>`;
  for (const p of pts) {
    const on = bench.focus === p.speaker, cx = X(p.x).toFixed(1), cy = Y(p.y).toFixed(1);
    s += `<circle cx="${cx}" cy="${cy}" r="${on ? 7 : o.small ? 3.2 : 4.5}" fill="${col[p.group]}" fill-opacity=".8" stroke="${on ? C.fg : C.bg}" stroke-width="${on ? 2.5 : 1}"/>`;
    s += `<circle class="hit" data-pick="${esc(p.speaker)}" cx="${cx}" cy="${cy}" r="10" fill="transparent" style="cursor:pointer"><title>${esc(p.speaker)}</title></circle>`;
  }
  if (o.diagonal) s += `<line x1="${X(0)}" y1="${Y(0)}" x2="${X(100)}" y2="${Y(100)}" stroke="${C.axis}" stroke-dasharray="5 4"/>`;
  const clip = "c" + Math.random().toString(36).slice(2);
  s += `<clipPath id="${clip}"><rect x="${L}" y="${Y(100)}" width="${W - L - R}" height="${Y(0) - Y(100)}"/></clipPath>`;
  s += `<line clip-path="url(#${clip})" x1="${X(lo)}" y1="${Y(line(lo))}" x2="${X(hi)}" y2="${Y(line(hi))}" stroke="${C.fg}" stroke-width="2"/>`;
  const a = line(0), b = slope, sign = b < 0 ? "−" : "+";
  s += `<text x="${W - R}" y="${T - 2}" text-anchor="end" style="font-size:10px;fill:${C.muted}">line: ${a.toFixed(0)} ${sign} ${Math.abs(b).toFixed(1)} × ${o.xShort || "distance"}</text>`;
  s += `<text x="${L}" y="16" style="font-size:13px;font-weight:700;fill:${C.fg}">${esc(o.title)}</text>`;
  s += `<text x="${W - R}" y="16" text-anchor="end" style="font-size:13px;font-weight:700;fill:${C.fg}">r = ${Number.isNaN(r) ? "–" : r.toFixed(2)}</text>`;
  s += `<text x="${(L + W - R) / 2}" y="${H - 8}" text-anchor="middle" style="font-size:10.5px;fill:${C.fg}">${esc(o.x)}</text>`;
  s += `<text transform="translate(11 ${(Y(0) + Y(100)) / 2}) rotate(-90)" text-anchor="middle" style="font-size:10.5px;fill:${C.fg}">${esc(o.y)}</text>`;
  return `<div class="bench-chart"><svg viewBox="0 0 ${W} ${H}" style="max-width:${W}px">${s}</svg>${o.note ? `<p class="small muted">Measured as: ${esc(o.note)}</p>` : ""}${o.small ? "" : benchLegend()}</div>`;
}

const benchLegend = () => `<div class="legend small">${Object.entries(BENCH_GROUP).map(([g, n]) => `<span><i style="background:${g === "native" ? C.ref : C.you}"></i>${n}</span>`).join("")}<span>each dot is a speaker</span></div>`;

// Two histograms on one axis: natives and learners, speakers per bin; and how often a random
// native is to the right of a random learner.
function benchHistogram(values, o) {
  const W = 520, H = 260, L = 46, B = 44, T = 30, R = 10, bins = Math.max(1, Math.round((o.to - o.from) / o.bin));
  const count = { native: new Array(bins).fill(0), learner: new Array(bins).fill(0) };
  for (const [v, g] of values) {
    if (v == null || !(g in count)) continue;
    count[g][Math.min(bins - 1, Math.max(0, Math.floor((v - o.from) / o.bin)))] += 1;
  }
  const top = Math.max(1, ...count.native, ...count.learner), ys = niceTicks(0, top, 5).filter((v) => Number.isInteger(v));
  const yMax = ys.at(-1), X = (v) => L + (v - o.from) / (o.to - o.from) * (W - L - R), Y = (v) => H - B - v / yMax * (H - B - T);
  let s = "";
  for (const v of niceTicks(o.from, o.to, 10)) s += `<line x1="${X(v)}" x2="${X(v)}" y1="${Y(0)}" y2="${Y(yMax)}" stroke="${C.grid}"/><text x="${X(v)}" y="${Y(0) + 14}" text-anchor="middle" style="font-size:10px;fill:${C.muted}">${fmtTick(v)}</text>`;
  for (const v of ys) s += `<line x1="${L}" x2="${W - R}" y1="${Y(v)}" y2="${Y(v)}" stroke="${C.grid}"/><text x="${L - 5}" y="${Y(v) + 4}" text-anchor="end" style="font-size:10px;fill:${C.muted}">${v}</text>`;
  for (const [g, c] of [["learner", C.you], ["native", C.ref]]) {
    count[g].forEach((n, i) => { if (n) s += `<rect x="${X(o.from + i * o.bin) + 1}" y="${Y(n)}" width="${X(o.from + o.bin) - X(o.from) - 2}" height="${Y(0) - Y(n)}" fill="${c}" fill-opacity=".55"><title>${n} ${g}s</title></rect>`; });
  }
  const nat = values.filter(([v, g]) => v != null && g === "native").map(([v]) => v), lea = values.filter(([v, g]) => v != null && g === "learner").map(([v]) => v);
  let wins = 0;
  for (const a of nat) for (const b of lea) wins += (o.nativeLow ? a < b : a > b) ? 1 : a === b ? 0.5 : 0;
  const auc = nat.length && lea.length ? wins / (nat.length * lea.length) : NaN;
  s += `<text x="${L}" y="16" style="font-size:13px;font-weight:700;fill:${C.fg}">${esc(o.title)}</text>`;
  s += `<text x="${W - R}" y="16" text-anchor="end" style="font-size:11px;fill:${C.muted}">native ${o.nativeLow ? "left" : "right"} of learner: ${Number.isNaN(auc) ? "–" : Math.round(100 * auc) + "%"} of pairs</text>`;
  s += `<text x="${(L + W - R) / 2}" y="${H - 8}" text-anchor="middle" style="font-size:10.5px;fill:${C.fg}">${esc(o.x)}</text>`;
  s += `<text transform="translate(11 ${(Y(0) + Y(yMax)) / 2}) rotate(-90)" text-anchor="middle" style="font-size:10.5px;fill:${C.fg}">speakers per bin</text>`;
  return `<div class="bench-chart"><svg viewBox="0 0 ${W} ${H}" style="max-width:${W}px">${s}</svg>${benchLegend()}</div>`;
}

function pearson(a, b) {
  const n = a.length, ma = a.reduce((s, v) => s + v, 0) / n, mb = b.reduce((s, v) => s + v, 0) / n;
  let sab = 0, saa = 0, sbb = 0;
  for (let i = 0; i < n; i++) { sab += (a[i] - ma) * (b[i] - mb); saa += (a[i] - ma) ** 2; sbb += (b[i] - mb) ** 2; }
  return saa && sbb ? sab / Math.sqrt(saa * sbb) : NaN;
}

function ranks(v) {  // ties share their mean rank
  const order = v.map((x, i) => [x, i]).sort((p, q) => p[0] - q[0]), out = new Array(v.length);
  for (let i = 0; i < order.length;) {
    let j = i;
    while (j + 1 < order.length && order[j + 1][0] === order[i][0]) j++;
    for (let k = i; k <= j; k++) out[order[k][1]] = (i + j) / 2;
    i = j + 1;
  }
  return out;
}

const RATING_STEPS = [[0, "0 foreign"], [25, "25"], [50, "50"], [75, "75"], [100, "100 native"]];

function benchList(box, rows) {
  const scales = benchScales(), sorted = [...rows].sort((a, b) => (benchTarget(a) ?? 999) - (benchTarget(b) ?? 999));
  box.innerHTML = sorted.map((r) => {
    const t = benchTarget(r), dist = benchPredicts() ? null : benchCombined(r, scales), pred = benchPredicts() ? benchPredicted(r, scales) : null, bar = (v, col) => (v == null ? '<span class="muted small">–</span>' : `<span class="bench-bar"><i style="width:${v}%;background:${col}"></i></span><span class="small">${Math.round(v)}</span>`);
    const rate = RATING_STEPS.map(([v, n]) => `<button class="chip" data-rate="${v}" aria-pressed="${r.rating === v}">${n}</button>`).join("");
    return `<div class="bench-row ${bench.focus === r.speaker ? "focus" : ""}" data-row="${esc(r.speaker)}">
      <div><b>${esc(r.speaker)}</b> <span class="muted small">${esc(BENCH_GROUP[r.group] || r.group)}${r.language && r.language !== "english" ? ", " + esc(r.language) : ""}${r.detail ? ", " + esc(r.detail) : ""}</span></div>
      <div class="bench-bars"><span class="small muted">classifier</span>${bar(t, C.muted)}${benchPredicts() ? `<span class="small muted">Schwazzle</span>${bar(pred, C.you)}` : `<span class="small muted">distance</span><span class="small">${dist == null ? "–" : dist.toFixed(2)}</span><span></span>`}</div>
      ${r.error ? `<p class="small bad-t">Refused: ${esc(r.error)}</p>` : ""}
      <div class="row small">${r.attempt ? `<button class="secondary" data-play="${esc(r.attempt)}">▶ Listen</button><button class="secondary" data-lab="${esc(r.attempt)}">Open in the Lab</button>` : ""}</div>
      <div class="chips bench-rate" data-speaker="${esc(r.speaker)}"><span class="small muted">Your ear:</span>${rate}</div>
    </div>`;
  }).join("");
  for (const b of box.querySelectorAll("[data-play]")) b.addEventListener("click", () => benchPlay(b.dataset.play, b));
  for (const b of box.querySelectorAll("[data-lab]")) b.addEventListener("click", () => benchOpenInLab(b.dataset.lab, rows.find((r) => r.attempt === b.dataset.lab)));
  for (const g of box.querySelectorAll(".bench-rate")) {
    for (const b of g.querySelectorAll("[data-rate]")) {
      b.addEventListener("click", async () => {
        const speaker = g.dataset.speaker, v = Number(b.dataset.rate);
        const same = bench.rows.find((x) => x.speaker === speaker)?.rating === v;
        await api("/api/bench/ratings", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ speaker, rating: same ? null : v }) });
        for (const x of bench.rows) if (x.speaker === speaker) x.rating = same ? null : v;
        for (const c of g.querySelectorAll("[data-rate]")) c.setAttribute("aria-pressed", !same && Number(c.dataset.rate) === v);
      });
    }
  }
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
async function benchOpenInLab(id, row) {
  try {
    const d = { ...(await benchTake(id)), bench: { speaker: row?.speaker || "speaker", classifier: row?.classifier ?? null } };
    await Promise.all([decode(d.reference.audio_url), decode(d.you.audio_url)]);
    showScreen("drill");
    drill.visit += 1;
    drill.kind = "phrases";
    drill.text = d.text;
    drill.ref = d.reference;
    drill.prev = null;
    drill.result = d;
    $("drill-say").textContent = d.text;
    $("drill-ipa").innerHTML = "";
    $("drill-words").innerHTML = "";
    setStatus($("drill-status"), "");
    $("drill-status").insertAdjacentHTML("beforeend", `<p class="small">A bench speaker's take. <a href="#/bench" onclick="openBench(); return false;">↩ Back to the bench</a></p>`);
    renderDrill();
  } catch (e) { problem($("bench-status"), "BENCH-OPEN", e.message); }
}
