// The Lab: one take of a word or a phrase, and every part of the accent (anatomy.yaml).
// On top, each speaker's timeline, one second as wide for both: the waveform shaded where the
// voice buzzes, the spectrogram with the formants measured, the low harmonics with the pitch
// measured (it must lie on the lowest), the words and their sounds. Under it, one tab per part
// of the accent, each with the views that measure it, drawn by the same code as the full
// check, and the American habits of that part.
// Shares the page's globals (index.html, live.js): result, accent, buffers, peaks, C, ...

const lab = { part: "segments", native: null, nativeKey: "", focus: null, spec: "wide" };

const TL = { pad: 0.12, axis: 40, name: 18, wave: 48, spec: 210, row: 20, ticks: 12, gap: 5, minPxs: 200 };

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
    <span>ticks: long at words, short at syllables</span>
    <span>tap a word or a sound to hear it</span></div>
    <div class="chips" role="group" aria-label="Spectrogram"><span class="muted small">Spectrogram:</span>
      <button class="chip" data-spec="wide" aria-pressed="${lab.spec === "wide"}">Formants: dots on the dark bands</button>
      <button class="chip" data-spec="narrow" aria-pressed="${lab.spec === "narrow"}">Harmonics: pitch on the lowest line</button></div>
    <div class="tl"></div>`);
  for (const b of panel.querySelectorAll("[data-spec]")) {
    b.addEventListener("click", () => {
      lab.spec = b.dataset.spec;
      for (const o of panel.querySelectorAll("[data-spec]")) o.setAttribute("aria-pressed", o === b);
      for (const f of spectrogramFills) f();
    });
  }
  spectrogramFills = [];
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

const measureCtx = document.createElement("canvas").getContext("2d");
function textWidth(text, px, serif = false) {
  measureCtx.font = `${px}px ${serif ? "'Charis SIL', 'Doulos SIL', serif" : getComputedStyle(document.body).fontFamily}`;
  return measureCtx.measureText(text).width;
}

// Labels for spans of time (words, sounds), each tappable to hear it: inside its span where it
// fits; otherwise on a row below, as near as it can, with a slanted line up to its span.
function spanLabels(items, y, px, cls, serif, box) {
  const right = [-Infinity, -Infinity, -Infinity, -Infinity, -Infinity];
  let s = "", rows = 1;
  for (const it of items) {
    const w = textWidth(it.text, px, serif) + 6, mid = (it.x0 + it.x1) / 2, inside = w <= it.x1 - it.x0;
    let g = `<g class="hit" data-tl="1" data-t0="${it.t0}" data-t1="${it.t1}">`;
    g += box ? `<rect x="${it.x0 + 1}" y="${y + 1}" width="${Math.max(1, it.x1 - it.x0 - 2)}" height="${TL.row - 3}" rx="4" fill="${C.chip}"/>`
      : `<rect x="${it.x0}" y="${y}" width="${Math.max(1, it.x1 - it.x0)}" height="${TL.row}" fill="transparent"/><line x1="${it.x0}" x2="${it.x0}" y1="${y}" y2="${y + TL.row - 4}" stroke="${C.axis}"/>`;
    if (inside) {
      g += `<text x="${mid}" y="${y + TL.row - 6}" text-anchor="middle" class="${cls}" style="font-size:${px}px" pointer-events="none">${esc(it.text)}</text>`;
    } else {
      let r = 1, x = 0;
      for (; r < right.length; r++) {
        x = Math.max(mid - w / 2, right[r] + 2);
        if (x - (mid - w / 2) < 24 || r === right.length - 1) break;
      }
      right[r] = x + w;
      rows = Math.max(rows, r + 1);
      const cx = x + w / 2, ty = y + r * TL.row;
      g += `<line x1="${mid}" y1="${y + TL.row - 3}" x2="${cx}" y2="${ty + 4}" stroke="${C.axis}" stroke-width="1"/>
        <text x="${cx}" y="${ty + TL.row - 6}" text-anchor="middle" class="${cls}" style="font-size:${px}px">${esc(it.text)}</text>`;
    }
    s += g + "</g>";
  }
  return { svg: s, height: rows * TL.row };
}

function speakerTimeline(who, rec, name, w, t0, pxs) {
  const a = rec.analysis, X = (t) => TL.axis + (t - t0) * pxs, right = w - 4;
  const inner = right - TL.axis;
  let y = 0, s = "";
  s += `<text x="0" y="13" style="font-weight:700;fill:${C[who]}">${name}</text>`;
  y += TL.name;
  const words = wordsOfAnalysis(a), runs = voicedRuns(a.pitch);
  const step = a.pitch.length > 1 ? a.pitch[1][0] - a.pitch[0][0] : 0.01;
  const top0 = y;
  // the waveform, shaded: voiceless where a word is said without pitch, voiced where the
  // pitch was measured, nothing in silence
  const wave = (y0, h) => {
    let g = `<svg x="${TL.axis}" y="${y0}" width="${inner}" height="${h}" overflow="hidden">`;
    for (const wd of words) g += `<rect x="${X(wd.start) - TL.axis}" y="0" width="${(wd.end - wd.start) * pxs}" height="${h}" fill="${TL_VOICELESS}"/>`;
    for (const r of runs) {
      const x0 = X(r[0][0] - step / 2) - TL.axis, x1 = X(r.at(-1)[0] + step / 2) - TL.axis;
      g += `<rect x="${x0}" y="0" width="${x1 - x0}" height="${h}" fill="${C.bg}"/><rect x="${x0}" y="0" width="${x1 - x0}" height="${h}" fill="${TL_VOICED}"/>`;
    }
    const buf = buffers[rec.audio_url];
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
    return g + "</svg>";
  };
  s += `<text x="${TL.axis - 4}" y="${y + TL.wave / 2 + 4}" text-anchor="end" class="muted-t" style="font-size:10px">wave</text>`;
  s += wave(y, TL.wave);
  y += TL.wave + TL.gap;
  // one spectrogram on a log frequency scale (image later: addSpectrograms): the harmonics,
  // with the pitch measured on the lowest, and the formants measured among them
  const lo = SPEC_BOTTOM, hi = a.settings.formant_ceiling, H = TL.spec, specY = y;
  const FY = (hz) => H - Math.log(hz / lo) / Math.log(hi / lo) * H;
  let f = "";
  a.pitch.forEach(([t], i) => {
    const v = a.vowel?.[i];
    if (!v) return;
    for (const hz of v) if (hz && hz > lo && hz < hi) f += `<circle cx="${(X(t) - TL.axis).toFixed(1)}" cy="${FY(hz).toFixed(1)}" r="1.6" fill="${TL_FORMANT}"/>`;
  });
  const pitchPath = runs.map((r) => "M" + r.map(([t, hz]) => `${(X(t) - TL.axis).toFixed(1)},${FY(Math.max(lo, hz)).toFixed(1)}`).join("L")).join("");
  s += `<svg class="spec" x="${TL.axis}" y="${specY}" width="${inner}" height="${H}" overflow="hidden"><rect width="100%" height="100%" fill="#fff"/><g class="img"></g>
    <path d="${pitchPath}" fill="none" stroke="${TL_PITCH}" stroke-width="2" stroke-linejoin="round"/>${f}</svg>`;
  s += `<rect x="${TL.axis}" y="${specY}" width="${inner}" height="${H}" fill="none" stroke="${C.axis}"/>`;
  for (const hz of [100, 200, 500, 1000, 2000, 5000]) {
    if (hz >= hi) continue;
    const ty = specY + FY(hz);
    s += `<line x1="${TL.axis - 3}" x2="${TL.axis}" y1="${ty}" y2="${ty}" stroke="${C.axis}"/><text x="${TL.axis - 5}" y="${ty + 4}" text-anchor="end" class="muted-t" style="font-size:10px">${hz >= 1000 ? hz / 1000 + "k" : hz}</text>`;
  }
  s += `<text x="2" y="${specY + H + 2}" class="muted-t" style="font-size:9px">Hz</text>`;
  y += H + TL.gap;
  // words, then their sounds
  const ws = spanLabels(words.map((wd) => ({ x0: X(wd.start), x1: X(wd.end), t0: wd.start, t1: wd.end, text: wd.word })), y, 12, "", false, true);
  s += ws.svg;
  y += ws.height;
  const ps = a.phones.filter((p) => p.word_index >= 0).map((p) => ({ x0: X(p.start), x1: X(p.end), t0: p.start, t1: p.end, text: phoneInfo(p.phone)?.ipa || p.phone }));
  const pl = spanLabels(ps, y, 13, "ipa", true, false);
  s += pl.svg;
  y += pl.height + 2;
  // the time axis: long ticks where words start and end, short ones between syllables
  s += `<line x1="${TL.axis}" x2="${right}" y1="${y}" y2="${y}" stroke="${C.axis}"/>`;
  const major = new Set();
  for (const wd of words) { major.add(wd.start.toFixed(3)); major.add(wd.end.toFixed(3)); }
  for (const t of major) {
    s += `<line x1="${X(+t)}" x2="${X(+t)}" y1="${y}" y2="${y + 9}" stroke="${C.fg}"/>`;
    s += `<line x1="${X(+t)}" x2="${X(+t)}" y1="${top0}" y2="${specY + H}" stroke="${C.fg}" stroke-width="1" opacity=".12" pointer-events="none"/>`;
  }
  const sylls = result.comparison.prosody?.[who === "ref" ? "reference" : "you"]?.syllables || [];
  sylls.forEach((sy, i) => {
    const prev = sylls[i - 1];
    if (!prev || prev.word_index !== sy.word_index) return;
    const t = (prev.end + sy.start) / 2;
    s += `<line x1="${X(t)}" x2="${X(t)}" y1="${y}" y2="${y + 5}" stroke="${C.axis}"/>`;
  });
  y += TL.ticks;
  return `<svg viewBox="0 0 ${w} ${y}" width="100%" style="max-width:${w}px;min-width:${w}px;display:block">${s}</svg>`;
}

const SPEC_BOTTOM = 60;  // Hz, the spectrogram's lowest row (spectrum.LOG_BOTTOM)
const spectrogramCache = new Map();  // "attempt/who" -> Promise of {wide, narrow}
let spectrogramFills = [];  // redraw each speaker's image (the switch: formants or harmonics)

function addSpectrograms(div, who, t0, pxs, rec) {
  const key = `${result.id}/${who}`;
  const url = `${result.spectrograms_url || `/api/attempts/${result.id}/spectrograms`}/${who}`;
  if (!spectrogramCache.has(key)) spectrogramCache.set(key, api(url).catch((e) => { spectrogramCache.delete(key); throw e; }));
  const fill = () => spectrogramCache.get(key).then((s) => {
    const svg = div.querySelector(".spec"), sp = s[lab.spec];
    if (!svg || !sp) return;
    const h = Number(svg.getAttribute("height"));
    const x = (sp.start - sp.step / 2 - t0) * pxs;
    svg.querySelector(".img").innerHTML = `<image href="${spectrogramImage(sp)}" x="${x.toFixed(1)}" y="0" width="${(sp.columns * sp.step * pxs).toFixed(1)}" height="${h}" preserveAspectRatio="none"/>`;
  }).catch((e) => problem($("drill-status"), "SPECTROGRAM", "The spectrogram couldn't be made: " + e.message));
  spectrogramFills.push(fill);
  fill();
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
  const maxCost = Math.max(1, ...Object.values(g.dimensions).map((d) => d.cost), ...(n ? Object.values(n.dimensions).map((d) => d.cost) : []));
  const bar = (v, typical) => `<span class="gbar"><i style="width:${Math.min(100, v / maxCost * 100)}%"></i>${typical != null ? `<b style="left:${Math.min(100, typical / maxCost * 100)}%" title="typical native"></b>` : ""}</span>`;
  const rows = scoreRows(tree).map((r) => {
    const y = r.dim ? g.dimensions[r.id] : g.parts[r.id], m = r.dim ? n?.dimensions[r.id] : n?.parts[r.id];
    const cells = r.dim
      ? `<td>${y.raw == null ? '<span class="muted">not measured</span>' : num(y.raw)}</td><td>${num(y.spread, 3)}</td><td>${num(y.distance)}</td><td>${num(y.weight)}</td>`
      : `<td colspan="4" class="small muted">Σ cost of its parts</td>`;
    return `<tr class="${r.dim ? "gdim" : "ggroup"}" data-dim="${r.id}" style="--depth:${r.depth}"><td class="gname">${esc(r.dim ? r.dim.name : r.group.name)} →</td>${cells}
      <td class="gcost">${num(y.cost)} ${bar(y.cost, y.typical)}</td><td>${num(y.typical)}</td><td class="gscore you-t">${num(y.score, 0)}</td><td class="gscore ref-t">${m ? num(m.score, 0) : ""}</td></tr>`;
  }).join("");
  const f = g.fitted || {};
  panel.innerHTML = `<h3>Accent score: <span class="you-t">${num(g.score, 0)}%</span> native ${n ? `<span class="small">(${who}, a native voice judged the same way: <span class="ref-t">${num(n.score, 0)}%</span>)</span>` : status}</h3>
    <p class="small muted" style="margin-top:-6px">As American listeners would rate it: fitted to 1,143 listeners' ratings of learners of 95 languages; on learners it never saw it agrees with them at r = ${num(f.learners_left_out_r)}.</p>
    <h4 style="margin:10px 0 4px">What makes up your accent</h4>
    <div class="sunburst-wrap">${sunburst(g, tree)}</div>
    <details class="gcalc"><summary>How the score is calculated</summary>
    <div class="gformula">
      <div><b>Score</b> = 100 ÷ (1 + <i>D</i><sup><i>k</i></sup>) = 100 ÷ (1 + ${num(g.total)}<sup>${num(g.slope)}</sup>) = <b class="you-t">${num(g.score, 1)}%</b></div>
      <div><i>D</i> = Σ cost = ${num(g.total)} (a typical native: ${num(g.typical_total)}). <i>D</i> = 0: 100%; <i>D</i> = 1: 50%. <i>k</i> = ${num(g.slope)}: how steeply the score falls as <i>D</i> grows.</div>
      <div><b>Cost</b> of a part = <i>w</i> × <i>d</i>; <i>d</i> = measured ÷ <i>σ</i>: how far you are from the model voice, in natives' spreads (<i>σ</i>: how much the bench's American natives differ on it). 0: a perfect match.</div>
      <div><b>Score alone</b> of a part = the same formula with only that part yours and the rest a typical native's.</div>
      <div class="small muted"><i>σ</i>: the bench's ${f.natives ?? "?"} American natives. <i>w</i>, <i>k</i>: fitted to how native-like American listeners rated ${f.speakers ?? "?"} speakers (Wieling et al. 2014). Learners, each predicted by a fit that never saw them: r = ${num(f.learners_left_out_r)}; never saw their language family: r = ${num(f.families_learners_left_out_r)}.</div>
    </div>
    <div class="gtable"><table class="grade">
      <thead><tr><th>part</th><th>measured</th><th>÷ <i>σ</i></th><th>= <i>d</i></th><th>× <i>w</i></th><th>= cost <span class="legend-dot"></span></th><th>typical native</th><th class="you-t">score alone</th><th class="ref-t">${n ? "native" : ""}</th></tr></thead>
      <tbody>${rows}</tbody>
      <tfoot><tr class="ggroup"><td class="gname">Total <i>D</i></td><td colspan="4"></td><td class="gcost">${num(g.total)}</td><td>${num(g.typical_total)}</td><td class="gscore you-t">${num(g.score, 0)}</td><td class="gscore ref-t">${n ? num(n.score, 0) : ""}</td></tr></tfoot>
    </table></div></details>`;
  if (lab.calcOpen) panel.querySelector("details").open = true;
  panel.querySelector("details").addEventListener("toggle", (e) => { lab.calcOpen = e.target.open; });
  for (const tr of panel.querySelectorAll("[data-dim]")) tr.addEventListener("click", () => openPart(tr.dataset.dim, true));
  for (const el of panel.querySelectorAll("[data-node]")) {
    el.addEventListener("click", () => {
      const id = el.dataset.node;
      if (id === "@up") lab.focus = parentOf(tree, lab.focus);
      else if (kidsOf(tree, id).length) lab.focus = id;
      drawScoreboard();
      if (id !== "@up") openPart(id, !kidsOf(tree, id).length);
    });
  }
}

// ---------- the makeup of the accent: a sunburst of the costs ----------

const SB_COLORS = { segments: "#4e79a7", prosody: "#b07aa1", fluency: "#59a14f" };
const kidsOf = (tree, id) => (id == null ? tree.groups.filter((x) => !x.parent).map((x) => x.id)
  : [...tree.groups.filter((x) => x.parent === id).map((x) => x.id), ...tree.dimensions.filter((d) => d.group === id).map((d) => d.id)]);
const parentOf = (tree, id) => tree.groups.find((x) => x.id === id)?.parent ?? tree.dimensions.find((d) => d.id === id)?.group ?? null;
const nameOf = (tree, id) => (tree.groups.find((x) => x.id === id) || tree.dimensions.find((d) => d.id === id)).name;
function rootOf(tree, id) { let r = id; while (parentOf(tree, r)) r = parentOf(tree, r); return r; }

// Each part's share of your total cost (D): the inner ring the parts of what's in focus, the
// outer one their parts. Tap a part to open it (and its tab); tap the middle to go back out.
function sunburst(g, tree) {
  const focus = lab.focus, R = 132, r0 = 50, r1 = 92, S = 2 * R + 8, c = S / 2;
  const cost = (id) => Math.max(0, (g.parts[id] ?? g.dimensions[id]).cost);
  const score = (id) => (g.parts[id] ?? g.dimensions[id]).score;
  const pt = (a, r) => `${(c + r * Math.sin(a)).toFixed(2)},${(c - r * Math.cos(a)).toFixed(2)}`;
  const arc = (a0, a1, ri, ro) => {
    if (a1 - a0 >= 2 * Math.PI - 1e-6) a1 = a0 + 2 * Math.PI - 1e-4;
    const big = a1 - a0 > Math.PI ? 1 : 0;
    return `M${pt(a0, ro)}A${ro},${ro} 0 ${big} 1 ${pt(a1, ro)}L${pt(a1, ri)}A${ri},${ri} 0 ${big} 0 ${pt(a0, ri)}Z`;
  };
  const shade = (id, k) => `color-mix(in srgb, ${SB_COLORS[rootOf(tree, id)] || C.axis} ${100 - k * 16}%, #fff)`;
  const ring = kidsOf(tree, focus), total = ring.reduce((a, id) => a + cost(id), 0);
  let s = "", a = 0, legend = "";
  ring.forEach((id, i) => {
    const share = total ? cost(id) / total : 1 / ring.length, a1 = a + share * 2 * Math.PI, col = shade(id, focus ? i : 0);
    s += `<path data-node="${id}" d="${arc(a, a1, r0, r1)}" fill="${col}"><title>${esc(nameOf(tree, id))}: ${Math.round(share * 100)}% of your accent, ${num(score(id), 0)}% alone</title></path>`;
    const kids = kidsOf(tree, id), kt = kids.reduce((x, k) => x + cost(k), 0);
    let b = a;
    kids.forEach((k, j) => {
      const b1 = b + (kt ? cost(k) / kt : 1 / kids.length) * (a1 - a);
      s += `<path data-node="${k}" d="${arc(b, b1, r1 + 2, R)}" fill="${shade(k, j + 1)}"><title>${esc(nameOf(tree, k))}: ${num(score(k), 0)}% alone</title></path>`;
      b = b1;
    });
    legend += `<li data-node="${id}"><i style="background:${col}"></i><span>${esc(nameOf(tree, id))}</span><b>${Math.round(share * 100)}%</b><span class="muted small">${num(score(id), 0)}% alone</span></li>`;
    a = a1;
  });
  const center = focus
    ? `<g data-node="@up" style="cursor:pointer"><circle cx="${c}" cy="${c}" r="${r0 - 3}" fill="${C.chip}"/><text x="${c}" y="${c - 4}" text-anchor="middle" style="font-weight:700">${esc(nameOf(tree, focus))}</text><text x="${c}" y="${c + 14}" text-anchor="middle" class="muted-t small">↑ back</text></g>`
    : `<text x="${c}" y="${c + 2}" text-anchor="middle" style="font-size:24px;font-weight:700;fill:${C.you}">${num(g.score, 0)}%</text><text x="${c}" y="${c + 20}" text-anchor="middle" class="muted-t" style="font-size:11px">native</text>`;
  return `<svg class="sunburst" viewBox="0 0 ${S} ${S}" width="${S}" height="${S}">${s}${center}</svg>
    <div><p class="small muted" style="margin:0 0 6px">${focus ? `Inside ${esc(nameOf(tree, focus))}` : "Your accent"}: each part's share of what keeps you from sounding native. Tap one to open it.</p><ul class="makeup">${legend}</ul></div>`;
}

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
