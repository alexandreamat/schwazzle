// The bench page: the voice bench's speakers (benchview.py). Does the Schwazzle score agree
// with the accent classifier, and with the owner's ear? A scatter of one against the other
// (each point a speaker), how well they agree, and every speaker to hear, rate and open in
// the Lab.
// Shares the page's globals (index.html, live.js, lab.js): $, api, esc, accent, C, palette,
// width, showScreen, decode, renderDrill, drill, result.

const bench = { rows: null, condition: "clean", x: "classifier", y: "american", focus: null, error: "" };

async function openBench() {
  showScreen("bench");
  palette();
  if (!bench.rows) {
    $("bench-body").innerHTML = '<p class="muted spin">Loading the bench…</p>';
    try {
      bench.rows = (await api("/api/bench")).rows;
    } catch (e) {
      bench.error = e.message;
    }
  }
  drawBench();
}

const BENCH_GROUP = { native: "natives", learner: "learners", synthetic: "Kokoro voices" };

function benchValue(r, axis) {
  if (axis === "classifier") return r.classifier;
  if (axis === "rating") return r.rating;
  if (!r.scores) return null;
  return axis === "overall" || axis === "american" ? r.scores[axis] : r.scores.parts[axis];
}

function benchAxisName(axis) {
  if (axis === "classifier") return "the classifier (% American, native voice = 100)";
  if (axis === "rating") return "your ear";
  if (axis === "overall") return "Schwazzle score, overall";
  if (axis === "american") return "Schwazzle: % American (predicted)";
  return "Schwazzle score, " + (accent.parts.find((p) => p.id === axis)?.name || axis).toLowerCase();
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
  const opts = (pairs, cur) => pairs.map(([v, n]) => `<option value="${v}" ${v === cur ? "selected" : ""}>${esc(n)}</option>`).join("");
  const fitted = all.some((r) => r.scores?.american != null);
  const ys = [...(fitted ? [["american", "% American"]] : []), ["overall", "overall"], ...accent.parts.map((p) => [p.id, p.name])];
  if (!fitted && bench.y === "american") bench.y = "overall";
  body.innerHTML = `${benchHeadline(all)}<div class="bench-controls">
      <label>Recording <select id="bench-condition">${opts([["clean", "as recorded"], ["phone", "through a phone"]], bench.condition)}</select></label>
      <label>Across <select id="bench-x">${opts([["classifier", "the classifier"], ["rating", "your ear"]], bench.x)}</select></label>
      <label>Up <select id="bench-y">${opts(ys.map(([v, n]) => [v, "Schwazzle: " + n]), bench.y)}</select></label>
    </div><div id="bench-scatter"></div><div id="bench-stats"></div><h3>Speakers</h3>
    <p class="small muted">Lowest on the classifier first. Rate how American each one sounds to you; your ratings become an axis.</p>
    <div id="bench-list"></div>`;
  for (const [id, key] of [["bench-condition", "condition"], ["bench-x", "x"], ["bench-y", "y"]]) {
    $(id).addEventListener("change", () => { bench[key] = $(id).value; drawBench(); });
  }
  const rows = all.filter((r) => r.condition === bench.condition);
  benchScatter($("bench-scatter"), rows);
  benchStats($("bench-stats"), rows);
  benchList($("bench-list"), rows);
}

function benchScatter(box, rows) {
  const W = Math.min(width(box), 560), H = W, pad = 44, X = (v) => pad + v / 100 * (W - pad - 10), Y = (v) => H - pad - v / 100 * (H - pad - 10);
  const col = { native: C.ref, learner: C.you, synthetic: C.muted };
  let s = "";
  for (const v of [0, 25, 50, 75, 100]) {
    s += `<line x1="${X(v)}" x2="${X(v)}" y1="${Y(0)}" y2="${Y(100)}" stroke="${C.grid}"/><line x1="${X(0)}" x2="${X(100)}" y1="${Y(v)}" y2="${Y(v)}" stroke="${C.grid}"/>`;
    s += `<text x="${X(v)}" y="${Y(0) + 14}" text-anchor="middle" class="muted-t" style="font-size:10px">${v}</text><text x="${X(0) - 6}" y="${Y(v) + 4}" text-anchor="end" class="muted-t" style="font-size:10px">${v}</text>`;
  }
  s += `<line x1="${X(0)}" y1="${Y(0)}" x2="${X(100)}" y2="${Y(100)}" stroke="${C.axis}" stroke-dasharray="4 4"/>`;
  s += `<text x="${(X(0) + X(100)) / 2}" y="${H - 6}" text-anchor="middle" style="font-size:12px;fill:${C.fg}">${esc(benchAxisName(bench.x))}</text>`;
  s += `<text transform="translate(14 ${(Y(0) + Y(100)) / 2}) rotate(-90)" text-anchor="middle" style="font-size:12px;fill:${C.fg}">${esc(benchAxisName(bench.y))}</text>`;
  for (const r of rows) {
    const x = benchValue(r, bench.x), y = benchValue(r, bench.y);
    if (x == null || y == null) continue;
    const on = bench.focus === r.speaker;
    s += `<circle class="hit" data-speaker="${esc(r.speaker)}" cx="${X(x).toFixed(1)}" cy="${Y(y).toFixed(1)}" r="${on ? 7 : 4.5}" fill="${col[r.group] || C.fg}" fill-opacity=".75" stroke="${on ? C.fg : C.bg}" stroke-width="${on ? 2 : 1}"><title>${esc(r.speaker)} (${esc(r.language || "")}): ${Math.round(x)}, ${Math.round(y)}</title></circle>`;
  }
  box.innerHTML = `<div class="legend small">${Object.entries(BENCH_GROUP).map(([g, n]) => `<span><i style="background:${col[g]}"></i>${n}</span>`).join("")}<span>dashed: perfect agreement</span><span>tap a point for its speaker</span></div>
    <svg viewBox="0 0 ${W} ${H}" style="max-width:${W}px">${s}</svg>`;
  for (const c of box.querySelectorAll("[data-speaker]")) {
    c.addEventListener("click", () => {
      bench.focus = c.dataset.speaker;
      drawBench();
      document.querySelector(`[data-row="${CSS.escape(bench.focus)}"]`)?.scrollIntoView({ behavior: "smooth", block: "center" });
    });
  }
}

// How well the two axes agree, over the speakers that have both: Pearson's r (and r², the
// share of one's spread the other's line explains) and Spearman's rank correlation (do they put
// the speakers in the same order); and how well the score up tells natives from learners (AUC).
function benchStats(box, rows) {
  const pts = rows.map((r) => [benchValue(r, bench.x), benchValue(r, bench.y), r.group]).filter(([x, y]) => x != null && y != null);
  if (pts.length < 3) return (box.innerHTML = `<p class="small muted">Too few speakers with both values (${pts.length}).</p>`);
  const r = pearson(pts.map((p) => p[0]), pts.map((p) => p[1])), rho = pearson(ranks(pts.map((p) => p[0])), ranks(pts.map((p) => p[1])));
  const nat = rows.filter((x) => x.group === "native").map((x) => benchValue(x, bench.y)).filter((v) => v != null);
  const lea = rows.filter((x) => x.group === "learner").map((x) => benchValue(x, bench.y)).filter((v) => v != null);
  let wins = 0;
  for (const a of nat) for (const b of lea) wins += a > b ? 1 : a === b ? 0.5 : 0;
  const auc = nat.length && lea.length ? wins / (nat.length * lea.length) : null;
  const f = (v) => (v == null || Number.isNaN(v) ? "–" : v.toFixed(2));
  box.innerHTML = `<table class="bench-stats"><tr><th>speakers</th><td>${pts.length}</td><td class="muted small">with both values</td></tr>
    <tr><th>Pearson r</th><td>${f(r)}</td><td class="muted small">1: the points lie on one rising line</td></tr>
    <tr><th>r²</th><td>${f(r * r)}</td><td class="muted small">share of the spread up that the line explains</td></tr>
    <tr><th>Spearman ρ</th><td>${f(rho)}</td><td class="muted small">1: both put the speakers in the same order</td></tr>
    ${bench.y === "american" && accent.american ? `<tr><th>left out</th><td>${f(accent.american.left_out_r)}</td><td class="muted small">Pearson r when each speaker is predicted by a line fitted without them (${accent.american.speakers} speakers): the honest figure, as the line was fitted on these speakers</td></tr>` : ""}
    <tr><th>AUC</th><td>${f(auc)}</td><td class="muted small">chance a native scores above a learner, up (0.5: a coin toss)</td></tr></table>`;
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
  const sorted = [...rows].sort((a, b) => (a.classifier ?? 999) - (b.classifier ?? 999));
  box.innerHTML = sorted.map((r) => {
    const sc = r.scores?.overall, bar = (v, col) => (v == null ? '<span class="muted small">–</span>' : `<span class="bench-bar"><i style="width:${v}%;background:${col}"></i></span><span class="small">${Math.round(v)}</span>`);
    const rate = RATING_STEPS.map(([v, n]) => `<button class="chip" data-rate="${v}" aria-pressed="${r.rating === v}">${n}</button>`).join("");
    return `<div class="bench-row ${bench.focus === r.speaker ? "focus" : ""}" data-row="${esc(r.speaker)}">
      <div><b>${esc(r.speaker)}</b> <span class="muted small">${esc(BENCH_GROUP[r.group] || r.group)}${r.language && r.language !== "english" ? ", " + esc(r.language) : ""}${r.detail ? ", " + esc(r.detail) : ""}</span></div>
      <div class="bench-bars"><span class="small muted">classifier</span>${bar(r.classifier, C.muted)}<span class="small muted">Schwazzle</span>${bar(sc, C.you)}</div>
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
        if (bench.x === "rating") { benchScatter($("bench-scatter"), bench.rows.filter((r) => r.condition === bench.condition)); benchStats($("bench-stats"), bench.rows.filter((r) => r.condition === bench.condition)); }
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

// The headline: how well Schwazzle tracks the classifier (and the owner's ear), as recorded.
// With the % American fitted, the left-out correlation (each speaker predicted by a line
// fitted without them); before, the overall score's.
function benchHeadline(all) {
  const rows = all.filter((r) => r.condition === "clean");
  const pair = (fx, fy) => {
    const p = rows.map((r) => [fx(r), fy(r)]).filter(([x, y]) => x != null && y != null);
    return p.length >= 3 ? { r: pearson(p.map((q) => q[0]), p.map((q) => q[1])), n: p.length } : null;
  };
  const fit = accent.american, ours = (r) => r.scores?.american ?? r.scores?.overall;
  const vsClassifier = fit ? { r: fit.left_out_r, n: fit.speakers } : pair(ours, (r) => r.classifier);
  const vsEar = pair(ours, (r) => r.rating), earVsClassifier = pair((r) => r.rating, (r) => r.classifier);
  const tile = (label, v, note) => `<div class="bench-tile"><div class="small muted">${label}</div>
    <div class="bench-big">${v ? v.r.toFixed(2) : "–"}</div><div class="small muted">${v ? `${note}, ${v.n} speakers` : "not enough speakers yet"}</div></div>`;
  return `<div class="card bench-head"><h3>How well Schwazzle tracks</h3>
    <p class="small muted">Correlation (Pearson r): 1 means the points lie on one rising line, 0 means no relation. ${fit ? "The classifier figure is honest: each speaker is predicted by a % American fitted without them." : "The % American isn't fitted yet: this is the overall score's."}</p>
    <div class="bench-tiles">${tile("Schwazzle vs the classifier", vsClassifier, fit ? "left out" : "overall score")}
    ${tile("Schwazzle vs your ear", vsEar, "your ratings")}
    ${tile("Your ear vs the classifier", earVsClassifier, "your ratings")}</div></div>`;
}
