// The Lab: one take of a word or a phrase, and every part of the accent (anatomy.yaml).
// On top, each speaker's timeline, one second as wide for both: the waveform shaded where the
// voice buzzes, the spectrogram with the formants measured, the low harmonics with the pitch
// measured (it must lie on the lowest), the words and their sounds. Under it, one tab per part
// of the accent, each with the views that measure it, drawn by the same code as the full
// check, and the American habits of that part.
// Shares the page's globals (index.html, live.js): result, accent, buffers, peaks, C, ...

const lab = { part: "segments", native: null, nativeKey: "" };

const TL = { pad: 0.12, axis: 96, name: 18, wave: 48, spec: 180, harm: 150, row: 20, gap: 5, minPxs: 200 };

// Seconds of a speaker's recording from its first word to its last.
function spokenSpan(analysis) {
  const ph = analysis.phones.filter((p) => p.word_index >= 0);
  return ph.length ? [ph[0].start, ph.at(-1).end] : [0, 1];
}

function wordsOfAnalysis(analysis) {
  const ws = [];
  for (const p of analysis.phones) {
    if (p.word_index < 0) continue;
    const w = ws.find((x) => x.index === p.word_index);
    if (w) w.end = p.end;
    else ws.push({ index: p.word_index, word: p.word, start: p.start, end: p.end });
  }
  return ws;
}

function timeline(panel) {
  header(panel, "Timeline");
  panel.insertAdjacentHTML("beforeend", `<div class="legend small">
    <span><i style="background:${TL_VOICED}"></i>voiced: the vocal folds buzz</span>
    <span><i style="background:${TL_VOICELESS}"></i>voiceless</span>
    <span><i style="background:${TL_PITCH}"></i>pitch measured (F0)</span>
    <span><i style="background:${TL_FORMANT}"></i>formants measured (F1, F2)</span>
    <span>lines: where words start and end; ticks at the foot: between syllables</span>
    <span>tap a word to hear it</span></div>
    <div class="tl"></div>`);
  const box = panel.querySelector(".tl"), W = width(panel);
  const who = [["ref", result.reference, "native speaker"], ["you", result.you, "you"]];
  const spans = who.map(([, rec]) => spokenSpan(rec.analysis));
  const longest = Math.max(...spans.map(([a, b]) => b - a)) + 2 * TL.pad;
  // side by side on a wide screen; a take too long to read at that width (a paragraph)
  // gets one row per speaker, both in one box scrolled sideways, at the slowest scale words
  // can be read at
  let side = W >= 900, w = side ? Math.floor((W - 16) / 2) : W;
  let pxs = (w - TL.axis - 4) / longest;
  if (pxs < TL.minPxs) {
    side = false;
    pxs = Math.max(TL.minPxs, (W - TL.axis - 4) / longest);
    w = Math.ceil(TL.axis + 4 + longest * pxs);
  }
  box.className = "tl" + (side ? " side" : "") + (w > W ? " scroll" : "");
  who.forEach(([k, rec, name], i) => {
    const div = document.createElement("div");
    box.append(div);
    const t0 = spans[i][0] - TL.pad;
    div.innerHTML = speakerTimeline(k, rec, name, w, t0, pxs);
    for (const g of div.querySelectorAll("[data-tl]")) {
      g.addEventListener("click", () => playSpan(rec.audio_url, Number(g.dataset.t0) - 0.05, Number(g.dataset.t1) + 0.05, g, k));
    }
    addSpectrograms(div, k, t0, pxs, rec);
  });
}

const TL_VOICED = "rgba(61,139,253,.28)", TL_VOICELESS = "rgba(255,140,82,.28)";
const TL_PITCH = "#1f5fd6", TL_FORMANT = "#d62828";

// Pitch frames in runs of voice: frames under 30 ms apart.
function voicedRuns(pitch) {
  const runs = [];
  for (const [t, f] of pitch) {
    const last = runs.at(-1);
    if (last && t - last.at(-1)[0] <= 0.03) last.push([t, f]);
    else runs.push([[t, f]]);
  }
  return runs;
}

// One speaker: a label column (kept in view when the timeline scrolls sideways) and the
// graphs, one under the other on the same time scale: the waveform, the formants (wideband
// spectrogram: the formants as dark bands, the measured ones as dots), the harmonics
// (narrowband spectrogram: the harmonics as lines, the measured pitch on the lowest), the words.
function speakerTimeline(who, rec, name, w, t0, pxs) {
  const a = rec.analysis, X = (t) => TL.axis + (t - t0) * pxs, right = w - 4;
  const inner = right - TL.axis;
  let y = 0, s = "", ax = "";
  ax += `<text x="2" y="13" style="font-weight:700;fill:${C[who]}">${name}</text>`;
  y += TL.name;
  const words = wordsOfAnalysis(a), runs = voicedRuns(a.pitch);
  const step = a.pitch.length > 1 ? a.pitch[1][0] - a.pitch[0][0] : 0.01;
  const top0 = y;
  const title = (y0, h, text) => { ax += `<text x="4" y="${y0 + h / 2 + 4}" class="muted-t" style="font-size:11px">${text}</text>`; };
  // the waveform, shaded: voiceless where a word is said without pitch, voiced where the
  // pitch was measured, nothing in silence
  let g = `<svg x="${TL.axis}" y="${y}" width="${inner}" height="${TL.wave}" overflow="hidden">`;
  for (const wd of words) g += `<rect x="${X(wd.start) - TL.axis}" y="0" width="${(wd.end - wd.start) * pxs}" height="${TL.wave}" fill="${TL_VOICELESS}"/>`;
  for (const r of runs) {
    const x0 = X(r[0][0] - step / 2) - TL.axis, x1 = X(r.at(-1)[0] + step / 2) - TL.axis;
    g += `<rect x="${x0}" y="0" width="${x1 - x0}" height="${TL.wave}" fill="${C.bg}"/><rect x="${x0}" y="0" width="${x1 - x0}" height="${TL.wave}" fill="${TL_VOICED}"/>`;
  }
  const buf = buffers[rec.audio_url], h = TL.wave;
  if (buf) {
    const d = buf.getChannelData(0), sr = buf.sampleRate, peak = peaks[rec.audio_url] || 1;
    let top = "", bottom = "";
    for (let x = 0; x < inner; x++) {
      const i0 = Math.max(0, Math.floor((t0 + x / pxs) * sr)), i1 = Math.min(d.length, Math.floor((t0 + (x + 1) / pxs) * sr));
      let lo = 0, hi = 0;
      for (let i = i0; i < i1; i++) { if (d[i] < lo) lo = d[i]; if (d[i] > hi) hi = d[i]; }
      top += `${x ? "L" : "M"}${x},${(h / 2 - hi / peak * h / 2).toFixed(1)}`;
      bottom = `L${x},${(h / 2 - lo / peak * h / 2).toFixed(1)}` + bottom;
    }
    g += `<path d="${top}${bottom}Z" fill="${C.fg}" opacity=".75"/>`;
  }
  s += g + "</svg>";
  title(y, TL.wave, "wave");
  y += TL.wave + TL.gap;
  // the two spectrograms, both on a log frequency scale (images later: addSpectrograms)
  const lo = SPEC_BOTTOM, hi = a.settings.formant_ceiling;
  const panel = (cls, H, label, marks) => {
    const y0 = y, FY = (hz) => H - Math.log(hz / lo) / Math.log(hi / lo) * H;
    s += `<svg class="${cls}" x="${TL.axis}" y="${y0}" width="${inner}" height="${H}" overflow="hidden"><rect width="100%" height="100%" fill="#fff"/><g class="img"></g>${marks(FY)}</svg>`;
    s += `<rect x="${TL.axis}" y="${y0}" width="${inner}" height="${H}" fill="none" stroke="${C.axis}"/>`;
    ax += `<text x="4" y="${y0 + 12}" class="muted-t" style="font-size:11px">${label}</text><text x="4" y="${y0 + 25}" class="muted-t" style="font-size:9px">Hz</text>`;
    for (const hz of [100, 200, 500, 1000, 2000, 5000]) {
      if (hz >= hi) continue;
      const ty = y0 + FY(hz);
      ax += `<line x1="${TL.axis - 3}" x2="${TL.axis}" y1="${ty}" y2="${ty}" stroke="${C.axis}"/><text x="${TL.axis - 5}" y="${ty + 4}" text-anchor="end" class="muted-t" style="font-size:10px">${hz >= 1000 ? hz / 1000 + "k" : hz}</text>`;
    }
    y += H + TL.gap;
    return y0;
  };
  // the formants where they mean something: in the vowels, the first two (what tells vowels apart)
  const vowels = a.phones.filter((p) => p.word_index >= 0 && phoneInfo(p.phone)?.vowel);
  panel("spec-wide", TL.spec, "formants", (FY) => {
    let f = "";
    a.pitch.forEach(([t], i) => {
      const v = a.vowel?.[i];
      if (!v || !vowels.some((p) => t >= p.start && t <= p.end)) return;
      for (const hz of v.slice(0, 2)) if (hz && hz > lo && hz < hi) f += `<circle cx="${(X(t) - TL.axis).toFixed(1)}" cy="${FY(hz).toFixed(1)}" r="1.8" fill="${TL_FORMANT}"/>`;
    });
    return f;
  });
  const harmY = panel("spec-narrow", TL.harm, "harmonics", (FY) => {
    const d = runs.map((r) => "M" + r.map(([t, hz]) => `${(X(t) - TL.axis).toFixed(1)},${FY(Math.max(lo, hz)).toFixed(1)}`).join("L")).join("");
    return `<path d="${d}" fill="none" stroke="${TL_PITCH}" stroke-width="2" stroke-linejoin="round"/>`;
  });
  // the words, each tappable to hear it
  for (const wd of words) {
    const x0 = X(wd.start), x1 = X(wd.end);
    s += `<g class="hit" data-tl="1" data-t0="${wd.start}" data-t1="${wd.end}"><rect x="${x0 + 1}" y="${y}" width="${Math.max(1, x1 - x0 - 2)}" height="${TL.row - 3}" rx="4" fill="${C.chip}"/>${label(x0, x1, y + 13, wd.word, "", 12)}</g>`;
  }
  ax += `<text x="4" y="${y + 13}" class="muted-t" style="font-size:11px">words</text>`;
  // a thin line through every graph where each word starts and ends; short ticks at the foot
  // of the harmonics between syllables
  const edges = new Set();
  for (const wd of words) { edges.add(wd.start.toFixed(3)); edges.add(wd.end.toFixed(3)); }
  for (const t of edges) s += `<line x1="${X(+t)}" x2="${X(+t)}" y1="${top0}" y2="${y + TL.row - 3}" stroke="#7a7a7a" stroke-width="1" opacity=".55" pointer-events="none"/>`;
  const sylls = result.comparison.prosody?.[who === "ref" ? "reference" : "you"]?.syllables || [];
  sylls.forEach((sy, i) => {
    const prev = sylls[i - 1];
    if (!prev || prev.word_index !== sy.word_index) return;
    const t = (prev.end + sy.start) / 2;
    s += `<line x1="${X(t)}" x2="${X(t)}" y1="${harmY + TL.harm - 10}" y2="${harmY + TL.harm}" stroke="#333" stroke-width="1.5" pointer-events="none"/>`;
  });
  y += TL.row + 4;
  const fixed = (px) => `width:${px}px;min-width:${px}px;max-width:none;height:${y}px;display:block;flex:none`;
  return `<div class="tlrow"><svg class="tlaxis" viewBox="0 0 ${TL.axis} ${y}" style="${fixed(TL.axis)}">${ax}</svg>`
    + `<svg viewBox="${TL.axis} 0 ${w - TL.axis} ${y}" style="${fixed(w - TL.axis)}">${s}</svg></div>`;
}

const SPEC_BOTTOM = 60;  // Hz, the spectrograms' lowest row (spectrum.LOG_BOTTOM)
const spectrogramCache = new Map();  // "attempt/who" -> Promise of {wide, narrow}

function addSpectrograms(div, who, t0, pxs, rec) {
  const key = `${result.id}/${who}`;
  const url = `${result.spectrograms_url || `/api/attempts/${result.id}/spectrograms`}/${who}`;
  if (!spectrogramCache.has(key)) spectrogramCache.set(key, api(url).catch((e) => { spectrogramCache.delete(key); throw e; }));
  spectrogramCache.get(key).then((s) => {
    for (const [cls, sp] of [["spec-wide", s.wide], ["spec-narrow", s.narrow]]) {
      const svg = div.querySelector("." + cls);
      if (!svg || !sp) continue;
      const h = Number(svg.getAttribute("height"));
      const x = (sp.start - sp.step / 2 - t0) * pxs;
      svg.querySelector(".img").innerHTML = `<image href="${spectrogramImage(sp)}" x="${x.toFixed(1)}" y="0" width="${(sp.columns * sp.step * pxs).toFixed(1)}" height="${h}" preserveAspectRatio="none"/>`;
    }
  }).catch((e) => problem($("drill-status"), "SPECTROGRAM", "The spectrograms couldn't be made: " + e.message));
}

// A spectrogram as an image: darker where louder (as in Praat), the lowest frequency at the bottom.
function spectrogramImage(sp) {
  const bytes = Uint8Array.from(atob(sp.levels), (c) => c.charCodeAt(0));
  const cv = document.createElement("canvas");
  cv.width = sp.columns;
  cv.height = sp.rows;
  const ctx = cv.getContext("2d"), img = ctx.createImageData(sp.columns, sp.rows);
  for (let r = 0; r < sp.rows; r++) {
    for (let c = 0; c < sp.columns; c++) {
      const v = 255 - bytes[r * sp.columns + c], k = ((sp.rows - 1 - r) * sp.columns + c) * 4;
      img.data[k] = img.data[k + 1] = img.data[k + 2] = v;
      img.data[k + 3] = 255;
    }
  }
  ctx.putImageData(img, 0, 0);
  return cv.toDataURL();
}

// ---------- the tabs: one per row of the score (segments, vowels, ... each dimension) ----------

// What each tab shows besides its numbers: the views that show what was measured, and the
// American habits of the parts of the accent (anatomy.yaml) it covers.
const TREE_VIEWS = {
  segments: { views: [connectedSpeech], parts: ["connected-speech"] },
  vowels: { views: [(p) => vowelChart(p, "Vowel chart", (x) => x.vowel && !x.diphthong), (p) => vowelChart(p, "Vowel chart: where each glide starts and ends", (x) => x.diphthong)] },
  vowel_substitutions: { views: [(p) => partNotes(p, "vowels", "Vowels that differ"), (p) => partNotes(p, "diphthongs", "Glides that differ")], parts: ["vowels", "diphthongs"] },
  weak_vowels: { views: [duration] },
  consonants: { views: [(p) => { if (result.comparison.pairs.some((x) => x.heard !== null)) phones(p); }] },
  consonant_substitutions: { views: [(p) => partNotes(p, "consonants", "Consonants that differ"), voicing], parts: ["consonants", "voicing"] },
  prosody: { views: [beats], parts: ["rhythm"] },
  word_stress: { views: [(p) => (result.comparison.stress?.length ? stress(p) : notYet(p, "Word stress", "No word of two syllables or more here."))], parts: ["word-stress"] },
  intonation: { views: [tune, sentenceStress, intonation], parts: ["intonation"] },
};

function notYet(panel, title, why) {
  header(panel, title);
  panel.insertAdjacentHTML("beforeend", `<p class="small muted">${esc(why)}</p>`);
}

// The score's rows in order: each group, then its subgroups and its dimensions.
function scoreRows(tree) {
  const out = [];
  const walk = (id, depth) => {
    out.push({ id, depth, group: tree.groups.find((x) => x.id === id) });
    for (const x of tree.groups.filter((x) => x.parent === id)) walk(x.id, depth + 1);
    for (const d of tree.dimensions.filter((d) => d.group === id)) out.push({ id: d.id, depth: depth + 1, dim: d });
  };
  for (const x of tree.groups.filter((x) => !x.parent)) walk(x.id, 0);
  return out;
}

// The tabs and the chosen one. Redraws only these two (never the timeline and the score
// above), keeping their height until the new tab is in, so the page doesn't jump.
function drawParts() {
  const nav = $("lab-nav"), main = $("lab-main");
  if (!nav || !main || !result) return;
  const g = result.grade, tree = result.dimensions;
  if (!g || !tree) { nav.innerHTML = ""; main.innerHTML = `<p class="small muted">Record this take again to see its parts.</p>`; return; }
  const rows = scoreRows(tree);
  if (!rows.some((r) => r.id === lab.part)) lab.part = rows[0].id;
  const tab = (r) => {
    const v = r.dim ? g.dimensions[r.id] : g.parts[r.id], name = r.dim ? r.dim.name : r.group.name;
    return `<button class="tab depth${r.depth}" data-part="${r.id}" aria-selected="${lab.part === r.id}">${esc(name)}<span class="n ${v.score >= 80 ? "zero" : ""}">${num(v.score, 0)}</span></button>`;
  };
  // one line per top group (segments, prosody, fluency), its parts after it
  const lines = [];
  for (const r of rows) (r.depth === 0 ? lines[lines.length] = [r] : lines.at(-1).push(r));
  nav.innerHTML = `<nav class="lab-nav tree-nav">${lines.map((l) => `<div class="tline">${l.map(tab).join("")}</div>`).join("")}</nav>`;
  for (const b of nav.querySelectorAll("[data-part]")) b.addEventListener("click", () => openPart(b.dataset.part));
  const keep = main.offsetHeight;
  main.style.minHeight = keep + "px";
  main.innerHTML = "";
  partView(main, rows.find((r) => r.id === lab.part));
  bindPlays(main);
  requestAnimationFrame(() => { main.style.minHeight = ""; });
}

function openPart(id, scroll = false) {
  lab.part = id;
  const y = window.scrollY;
  drawParts();
  if (scroll) $("lab-nav").scrollIntoView({ behavior: "smooth", block: "start" });
  else window.scrollTo(0, y);
}

// One row of the score: its numbers, what was measured (a dimension) or what it adds up (a
// group), its views, its habits.
function partView(panel, row) {
  const g = result.grade, n = lab.native?.grade;
  const v = row.dim ? g.dimensions[row.id] : g.parts[row.id], m = row.dim ? n?.dimensions[row.id] : n?.parts[row.id];
  const name = row.dim ? row.dim.name : row.group.name;
  const native = m ? `; ${esc(lab.native.voice)}, another native voice: <b class="ref-t">${num(m.score, 0)}%</b>` : "";
  let h = `<h2 style="margin-top:4px">${esc(name)}: <span class="you-t">${num(v.score, 0)}%</span></h2>
    <p class="small">This part alone, the rest as a typical native's${native}. Cost ${num(v.cost)} (a typical native: ${num(v.typical)}).</p>`;
  if (row.group) {
    const kids = scoreRows(result.dimensions).filter((r) => (r.dim ? r.dim.group : r.group.parent) === row.id);
    if (row.group.about) h += `<p class="explain">${esc(row.group.about)}</p>`;
    h += `<div class="chips">${kids.map((k) => `<button class="chip" data-kid="${k.id}">${esc(k.dim ? k.dim.name : k.group.name)} ${num((k.dim ? g.dimensions : g.parts)[k.id].score, 0)}% →</button>`).join("")}</div>`;
  }
  panel.insertAdjacentHTML("beforeend", h);
  for (const b of panel.querySelectorAll("[data-kid]")) b.addEventListener("click", () => openPart(b.dataset.kid));
  if (row.dim) {
    const sec = document.createElement("div");
    sec.className = "drill-part";
    panel.append(sec);
    sec.innerHTML = evidence(row.dim, result.evidence?.[row.id], v);
    for (const b of sec.querySelectorAll("[data-ev]")) {
      b.addEventListener("click", () => {
        const span = JSON.parse(b.dataset.ev), rec = b.dataset.who === "ref" ? result.reference : result.you;
        playSpan(rec.audio_url, span[0] - 0.15, span[1] + 0.15, b, b.dataset.who);
      });
    }
  }
  const more = TREE_VIEWS[row.id] || {};
  for (const draw of more.views || []) {
    const sec = document.createElement("div");
    sec.className = "drill-part";
    panel.append(sec);
    draw(sec);
  }
  for (const part of more.parts || []) {
    const sec = document.createElement("div");
    sec.className = "drill-part";
    panel.append(sec);
    accentHabits(sec, part);
  }
}

// The notes on this part's sounds, word by word, with both recordings of each.
function partNotes(panel, part, title = "") {
  if (title) header(panel, title);
  const rows = pairsInView().filter(([p]) => p.parts.includes(part));
  if (!rows.length) return panel.insertAdjacentHTML("beforeend", `<p class="small ontarget">✓ No clear difference from the native speaker here.</p>`);
  panel.insertAdjacentHTML("beforeend", '<ul class="notes">' + rows.map(([p, i]) =>
    `<li><b>${esc(p.word)}</b> <span class="ipa">/${esc(p.ipa)}/</span>: ${esc(p.notes.filter((_, k) => p.parts[k] === part).join("; "))}<br>${playButtons(i)}</li>`
  ).join("") + "</ul>");
}

// The vowel chart of the take's vowels that `keep` keeps: yours and the native speaker's.
function vowelChart(panel, title, keep) {
  header(panel, title);
  const vs = pairsInView().filter(([p]) => keep(p) && (p.ref_time || p.you_time));
  if (!vs.length) return panel.insertAdjacentHTML("beforeend", `<p class="small muted">None here.</p>`);
  vowelMeans(panel, vs, vs.some(([p]) => p.diphthong));
}

const mean = (xs) => xs.reduce((a, b) => a + b, 0) / xs.length;
const sd = (xs) => (xs.length > 1 ? Math.sqrt(xs.reduce((a, x) => a + (x - mean(xs)) ** 2, 0) / (xs.length - 1)) : 0);

// Each vowel once per speaker: a dot where it sits on average over the take, and an ellipse
// one standard deviation wide each way (how much its tokens spread); a line from the native
// speaker's to yours. A glide: an arrow from where it starts on average to where it ends.
// Formants in each speaker's own spreads (z), so different voices compare.
function vowelMeans(panel, vs, glides) {
  panel.insertAdjacentHTML("beforeend", `<div class="legend"><span><i style="background:var(--ref)"></i>native speaker</span>
    <span><i style="background:var(--you)"></i>you</span><span>${glides ? "arrow: from where the glide starts to where it ends, on average" : "dot: the vowel's average; ellipse: 1 standard deviation of its tokens"}</span><span>tap a dot to hear it</span></div>`);
  const W = Math.min(width(panel), 620), H = Math.round(W * 0.75), padL = 46, padB = 40, padT = 14, padR = 14, L = 2.5;
  const kx = (W - padL - padR) / (2 * L), ky = (H - padT - padB) / (2 * L);
  const c = (z) => Math.max(-L, Math.min(L, z));
  const X = (z) => padL + (L - c(z)) * kx, Y = (z) => padT + (c(z) + L) * ky;
  const marker = (id, col) => `<marker id="${id}" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="${col}"/></marker>`;
  let s = `<defs>${marker("m-ref", C.ref)}${marker("m-you", C.you)}</defs><rect x="${padL}" y="${padT}" width="${W - padL - padR}" height="${H - padT - padB}" fill="${C.bg}" stroke="${C.line}"/>`;
  for (let z = -2; z <= 2; z++) {
    s += `<line x1="${X(z)}" x2="${X(z)}" y1="${padT}" y2="${H - padB}" stroke="${C.grid}"/><text x="${X(z)}" y="${H - padB + 14}" text-anchor="middle" class="muted-t">${z}</text>
      <line x1="${padL}" x2="${W - padR}" y1="${Y(z)}" y2="${Y(z)}" stroke="${C.grid}"/><text x="${padL - 6}" y="${Y(z) + 4}" text-anchor="end" class="muted-t">${z}</text>`;
  }
  s += `<text x="${(padL + W - padR) / 2}" y="${H - 6}" text-anchor="middle" class="muted-t">F2 (standard deviations): front to the left</text>
    <text x="12" y="${(padT + H - padB) / 2}" text-anchor="middle" class="muted-t" transform="rotate(-90 12 ${(padT + H - padB) / 2})">F1 (standard deviations): open downward</text>`;
  // per vowel and speaker: its points (the middle; a glide's start and end)
  const by = new Map();
  for (const [p, i] of vs) {
    const v = by.get(p.ipa) || { ipa: p.ipa, ref: [], you: [], refEnd: [], youEnd: [], first: i };
    for (const who of ["ref", "you"]) {
      const tr = p[who + "_track_z"], mid = p[who + "_z"];
      if (glides && tr?.length > 1) { v[who].push(tr[0]); v[who + "End"].push(tr.at(-1)); }
      else if (mid) v[who].push(mid);
    }
    by.set(p.ipa, v);
  }
  const at = (pts) => [mean(pts.map((z) => z[0])), mean(pts.map((z) => z[1]))];
  for (const v of by.values()) {
    let g = "";
    const m = {};
    for (const who of ["ref", "you"]) {
      if (!v[who].length) continue;
      g += `<g class="hit" data-pair="${v.first}" data-who="${who}"><title>/${esc(v.ipa)}/, ${who === "ref" ? "native" : "you"}: ${v[who].length} times; tap to hear one</title>`;
      const col = who === "ref" ? C.ref : C.you, [f1, f2] = (m[who] = at(v[who]));
      const r2 = sd(v[who].map((z) => z[1])) * kx, r1 = sd(v[who].map((z) => z[0])) * ky;
      if (r1 || r2) g += `<ellipse cx="${X(f2)}" cy="${Y(f1)}" rx="${Math.max(2, r2)}" ry="${Math.max(2, r1)}" fill="${col}" fill-opacity=".12" stroke="${col}" stroke-opacity=".6"/>`;
      if (v[who + "End"].length) {
        const [e1, e2] = at(v[who + "End"]);
        g += `<line x1="${X(f2)}" y1="${Y(f1)}" x2="${X(e2)}" y2="${Y(e1)}" stroke="${col}" stroke-width="3" marker-end="url(#m-${who})"/>`;
      }
      g += `<circle cx="${X(f2)}" cy="${Y(f1)}" r="6" fill="${col}"/></g>`;
    }
    if (m.ref && m.you && !glides) g += `<line x1="${X(m.ref[1])}" y1="${Y(m.ref[0])}" x2="${X(m.you[1])}" y2="${Y(m.you[0])}" stroke="${C.axis}" stroke-dasharray="3 3"/>`;
    for (const who of ["ref", "you"]) {
      if (!m[who]) continue;
      g += `<text x="${X(m[who][1]) + (who === "ref" ? 8 : -8)}" y="${Y(m[who][0]) - 7}" text-anchor="${who === "ref" ? "start" : "end"}" class="ipa-t" style="font-size:16px;font-weight:600;fill:${who === "ref" ? C.ref : C.you}">${esc(v.ipa)}</text>`;
    }
    s += g;
  }
  // and each vowel to hear, one recording per button
  const list = [...by.values()].map((v) => `<div class="vrow"><span class="ipa">/${esc(v.ipa)}/</span> ${playButtons(v.first)}</div>`).join("");
  panel.insertAdjacentHTML("beforeend", `<svg viewBox="0 0 ${W} ${H}" height="${H}" style="max-width:${W}px">${s}</svg><div class="vlist">${list}</div>`);
}

// ---------- the score, end to end ----------

// The accent score with every step that makes it (distance.py, scoring.py), for this take and
// for another native voice saying the same text (api native_check), judged the same way:
// each dimension's measurement, its distance in native spreads, its weight and cost; the
// costs added up along segments (vowels, consonants), prosody and fluency; the total into
// the score's formula. Tap a dimension for what was measured, with both recordings.
function scoreboard(panel) {
  panel.id = "lab-scores";
  const key = `${result.text}\n${result.voice}`;
  if (lab.nativeKey !== key) {
    lab.nativeKey = key;
    lab.native = null;
    api("/api/native", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ text: result.text, voice: result.voice, mergers: mergersSetting() }) })
      .then((n) => { if (lab.nativeKey === key) { lab.native = n; drawScoreboard(); } })
      .catch((e) => { if (lab.nativeKey === key) { lab.native = { error: e.message }; drawScoreboard(); } });
  }
  drawScoreboard();
}

const num = (x, d = 2) => (x == null ? "–" : Number(x).toFixed(d));

function drawScoreboard() {
  const panel = $("lab-scores");
  if (!panel || !result) return;
  const g = result.grade, tree = result.dimensions;
  if (!g || !tree) {
    panel.innerHTML = `<h3>Accent score</h3><p class="small muted">Not scored: ${!tree ? "record this take again" : "the score isn't fitted for this accent yet (bench/fit.py)"}.</p>`;
    return;
  }
  const n = lab.native?.grade, who = lab.native?.voice ? esc(lab.native.voice) : "another native voice";
  const status = !lab.native ? '<span class="muted spin small">measuring a native voice…</span>' : lab.native.error ? `<span class="bad-t small">${esc(lab.native.error)}</span>` : "";
  const rows = scoreRows(tree), f = g.fitted || {};
  const color = (id) => SB_COLORS[rootOf(tree, id)] || C.axis;
  // D as one bar: each measure's cost a block, in its group's color
  const W = 640, scale = Math.max(1.3, g.total, g.typical_total) * 1.05, X = (v) => 4 + v / scale * (W - 8);
  let bar = "", x = 0;
  for (const r of rows.filter((r) => r.dim)) {
    const c = g.dimensions[r.id].cost;
    if (c <= 0) continue;
    bar += `<rect data-dim="${r.id}" x="${X(x)}" y="16" width="${Math.max(1, X(x + c) - X(x) - 1)}" height="22" fill="${color(r.id)}" style="cursor:pointer"><title>${esc(r.dim.name)}: cost ${num(c)}</title></rect>`;
    x += c;
  }
  const mark = (v, text, y, col) => `<line x1="${X(v)}" x2="${X(v)}" y1="10" y2="44" stroke="${col}" stroke-width="2"/><text x="${X(v)}" y="${y}" text-anchor="middle" class="small" style="fill:${col}">${text}</text>`;
  bar += mark(g.typical_total, `typical native ${num(g.typical_total)}`, 58, C.ref) + mark(1, "D = 1: 50%", 8, C.axis);
  const legend = tree.groups.filter((x) => !x.parent).map((x) => `<span><i style="background:${color(x.id)}"></i>${esc(x.name)}</span>`).join("");
  const rowHtml = rows.map((r) => {
    const y = r.dim ? g.dimensions[r.id] : g.parts[r.id], m = r.dim ? n?.dimensions[r.id] : n?.parts[r.id];
    const cells = r.dim
      ? `<td title="${esc(r.dim.unit)}">${y.raw == null ? '<span class="muted">not measured</span>' : num(y.raw)}</td><td>÷ ${num(y.spread, 3)} = ${num(y.distance)}</td><td>× ${num(y.weight)}</td>`
      : `<td colspan="3" class="small muted">its parts added up</td>`;
    return `<tr class="${r.dim ? "gdim" : "ggroup"}" data-dim="${r.id}" style="--depth:${r.depth}"><td class="gname"><i class="dot" style="background:${color(r.id)}"></i>${esc(r.dim ? r.dim.name : r.group.name)}</td>${cells}
      <td class="gcost">= ${num(y.cost)}</td><td>${num(y.typical)}</td><td class="gscore you-t">${num(y.score, 0)}%</td><td class="gscore ref-t">${m ? num(m.score, 0) + "%" : ""}</td></tr>`;
  }).join("");
  panel.innerHTML = `<h3>Accent score: <span class="you-t">${num(g.score, 0)}%</span> native ${n ? `<span class="small">(${who}, a native voice judged the same way: <span class="ref-t">${num(n.score, 0)}%</span>)</span>` : status}</h3>
    <p class="small muted" style="margin-top:-6px">As American listeners would rate it: fitted to 1,143 listeners' ratings of learners of 95 languages; on learners it never saw, it agrees with them at r = ${num(f.learners_left_out_r)}.</p>
    <h4 style="margin:12px 0 2px">1. Your total distance <i>D</i> = ${num(g.total)}, made of these parts</h4>
    <div class="legend small">${legend}<span>tap a part to open it</span></div>
    <svg class="dbar" viewBox="0 0 ${W} 62" style="max-width:${W}px;width:100%">${bar}</svg>
    <h4 style="margin:12px 0 2px">2. Into the score</h4>
    <div class="gformula"><div><b>Score</b> = 100 ÷ (1 + <i>D</i><sup><i>k</i></sup>) = 100 ÷ (1 + ${num(g.total)}<sup>${num(g.slope)}</sup>) = <b class="you-t">${num(g.score, 1)}%</b>. <span class="muted small"><i>D</i> = 0: 100%; <i>D</i> = 1: 50%; <i>k</i> = ${num(g.slope)}: how fast it falls.</span></div></div>
    <h4 style="margin:12px 0 2px">3. Each part's cost</h4>
    <p class="small muted" style="margin:0 0 6px">Measured (0: exactly like the model voice) ÷ how much American natives differ on it (σ) = how far you are, in natives' spreads; × how much listeners care about it (weight) = its cost. <b>Alone</b>: your score if only that part were yours and the rest a typical native's. Tap a part to open it.</p>
    <div class="gtable"><table class="grade">
      <thead><tr><th>part</th><th>measured</th><th>÷ σ = distance</th><th>× weight</th><th>= cost</th><th>typical native</th><th class="you-t">alone</th><th class="ref-t">${n ? "native voice" : ""}</th></tr></thead>
      <tbody>${rowHtml}</tbody>
      <tfoot><tr class="ggroup"><td class="gname">Total <i>D</i></td><td colspan="3"></td><td class="gcost">= ${num(g.total)}</td><td>${num(g.typical_total)}</td><td class="gscore you-t">${num(g.score, 0)}%</td><td class="gscore ref-t">${n ? num(n.score, 0) + "%" : ""}</td></tr></tfoot>
    </table></div>
    <p class="small muted">σ: the bench's ${f.natives ?? "?"} American natives. Weights and <i>k</i>: fitted to how native-like American listeners rated ${f.speakers ?? "?"} speakers (Wieling et al. 2014). Learners, each predicted by a fit that never saw them: r = ${num(f.learners_left_out_r)}; never saw their language family: r = ${num(f.families_learners_left_out_r)}.</p>`;
  for (const el of panel.querySelectorAll("[data-dim]")) el.addEventListener("click", () => openPart(el.dataset.dim, true));
}

const SB_COLORS = { segments: "#4e79a7", prosody: "#b07aa1", fluency: "#59a14f" };
const parentOf = (tree, id) => tree.groups.find((x) => x.id === id)?.parent ?? tree.dimensions.find((d) => d.id === id)?.group ?? null;
function rootOf(tree, id) { let r = id; while (parentOf(tree, r)) r = parentOf(tree, r); return r; }

// What one dimension measured in this take: its unit and formula, the calculation with this
// take's numbers, and the sounds, words or pauses counted (red: against you), each to hear.
function evidence(d, e, y) {
  if (!e) return "";
  const plays = (r) => `<span class="plays">${r.ref ? `<button class="r" data-who="ref" data-ev="${esc(JSON.stringify(r.ref))}">▶ model</button>` : ""}${r.you ? `<button class="y" data-who="you" data-ev="${esc(JSON.stringify(r.you))}">▶ you</button>` : ""}</span>`;
  const table = e.rows.length ? `<table class="gevtable"><thead><tr>${e.columns.map((c) => `<th>${esc(c)}</th>`).join("")}<th></th></tr></thead><tbody>${
    e.rows.map((r) => `<tr class="${r.hit ? "bad-t" : ""}">${r.cells.map((c) => `<td>${esc(c)}</td>`).join("")}<td>${plays(r)}</td></tr>`).join("")}</tbody></table>` : "";
  return `<div class="small"><b>Measured:</b> ${esc(d.unit)}.<br><b>Formula:</b> ${esc(d.formula)}.</div>
    <ol class="gsteps">${e.steps.map((s) => `<li>${esc(s)}</li>`).join("")}${y.raw != null ? `<li>Distance: ${num(y.raw)} ÷ σ ${num(y.spread, 3)} = ${num(y.distance)}; cost: ${num(y.distance)} × w ${num(y.weight)} = ${num(y.cost)}</li>` : `<li>Not measured: counted as a typical native's cost, ${num(y.typical)}</li>`}</ol>${table}`;
}

// Connected speech, found from the recordings: every sound the native speaker said otherwise
// than the dictionary (a phrase links, drops, weakens and taps sounds), and what you said
// there: the same change, or the dictionary's sound.
function connectedSpeech(panel) {
  header(panel, "Where the native changed a sound");
  const os = (result.habits || []).filter((o) => o.kind === "connected");
  if (!os.length) {
    const ran = result.comparison.pairs.some((p) => p.heard !== null);
    return panel.insertAdjacentHTML("beforeend", `<p class="small muted">${ran ? "The native speaker said every sound here as the dictionary has it." : "Needs the phone recognizer, which isn't running."}</p>`);
  }
  panel.insertAdjacentHTML("beforeend", `<ul class="notes">${os.map((o, k) => `<li class="${o.hit ? "" : "ontarget-li"}"><b>${esc(o.item)}</b>: ${esc(o.detail)} ${o.hit ? '<span class="bad-t">you said it as the dictionary has it</span>' : '<span class="ontarget">✓ like the native</span>'}
    <br><span class="plays"><button class="r" data-cs="${k}" data-who="ref">▶ native</button><button class="y" data-cs="${k}" data-who="you">▶ you</button></span></li>`).join("")}</ul>`);
  for (const b of panel.querySelectorAll("[data-cs]")) {
    b.addEventListener("click", () => {
      const o = os[Number(b.dataset.cs)], ref = b.dataset.who === "ref", rec = ref ? result.reference : result.you, span = ref ? o.ref_time : o.you_time;
      if (span) playSpan(rec.audio_url, span[0] - 0.25, span[1] + 0.25, b, b.dataset.who);
    });
  }
}
