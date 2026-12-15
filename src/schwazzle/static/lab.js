// The Lab: one take of a word or a phrase, and every part of the accent (anatomy.yaml).
// On top, each speaker's timeline, one second as wide for both: the waveform shaded where the
// voice buzzes, the spectrogram with the formants measured, the low harmonics with the pitch
// measured (it must lie on the lowest), the words and their sounds. Under it, one tab per part
// of the accent, each with the views that measure it, drawn by the same code as the full
// check, and the American habits of that part.
// Shares the page's globals (index.html, live.js): result, accent, buffers, peaks, C, ...

const lab = { part: "intonation", native: null, nativeKey: "", openDim: null };

const TL = { pad: 0.12, axis: 36, name: 18, wave: 48, wide: 130, narrow: 80, words: 22, sounds: 20, ticks: 16, gap: 5, minPxs: 110 };

// Seconds of a speaker's recording from its first word to its last.
function wordSpan(analysis) {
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
    <span>tap a word to hear it</span></div><div class="tl"></div>`);
  const box = panel.querySelector(".tl"), W = width(panel);
  const who = [["ref", result.reference, "native speaker"], ["you", result.you, "you"]];
  const spans = who.map(([, rec]) => wordSpan(rec.analysis));
  const longest = Math.max(...spans.map(([a, b]) => b - a)) + 2 * TL.pad;
  // side by side on a wide screen; a take too long to read at that width (a paragraph)
  // gets its own row, scrolled sideways, at the slowest scale words can be read at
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
  // scrolled sideways: both speakers move together, as they share one time scale
  const rows = [...box.children];
  for (const r of rows) {
    r.addEventListener("scroll", () => { for (const o of rows) if (o !== r && o.scrollLeft !== r.scrollLeft) o.scrollLeft = r.scrollLeft; });
  }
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

function speakerTimeline(who, rec, name, w, t0, pxs) {
  const a = rec.analysis, X = (t) => TL.axis + (t - t0) * pxs, right = w - 4;
  const inner = right - TL.axis;
  let y = 0, s = "";
  s += `<text x="0" y="13" style="font-weight:700;fill:${C[who]}">${name}</text>`;
  y += TL.name;
  const words = wordsOfAnalysis(a), runs = voicedRuns(a.pitch);
  const step = a.pitch.length > 1 ? a.pitch[1][0] - a.pitch[0][0] : 0.01;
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
  // the spectrograms: images come later (addSpectrograms); the measurements on them now
  const top = a.settings.formant_ceiling, wideY = y;
  let f = "";
  a.pitch.forEach(([t], i) => {
    const v = a.vowel?.[i];
    if (!v) return;
    for (const hz of v) if (hz && hz < top) f += `<circle cx="${(X(t) - TL.axis).toFixed(1)}" cy="${(TL.wide - hz / top * TL.wide).toFixed(1)}" r="1.6" fill="${TL_FORMANT}"/>`;
  });
  s += `<svg class="spec-wide" x="${TL.axis}" y="${wideY}" width="${inner}" height="${TL.wide}" overflow="hidden"><rect width="100%" height="100%" fill="#fff"/><g class="img"></g>${f}</svg>`;
  s += `<rect x="${TL.axis}" y="${wideY}" width="${inner}" height="${TL.wide}" fill="none" stroke="${C.axis}"/>`;
  for (let hz = 1000; hz <= top; hz += 1000) s += `<text x="${TL.axis - 4}" y="${wideY + TL.wide - hz / top * TL.wide + 4}" text-anchor="end" class="muted-t" style="font-size:10px">${hz / 1000}k</text>`;
  y += TL.wide + TL.gap;
  const nTop = 1000, narrowY = y;
  const pitchPath = runs.map((r) => "M" + r.map(([t, hz]) => `${(X(t) - TL.axis).toFixed(1)},${(TL.narrow - hz / nTop * TL.narrow).toFixed(1)}`).join("L")).join("");
  s += `<svg class="spec-narrow" x="${TL.axis}" y="${narrowY}" width="${inner}" height="${TL.narrow}" overflow="hidden"><rect width="100%" height="100%" fill="#fff"/><g class="img"></g>
    <path d="${pitchPath}" fill="none" stroke="${TL_PITCH}" stroke-width="2" stroke-linejoin="round"/></svg>`;
  s += `<rect x="${TL.axis}" y="${narrowY}" width="${inner}" height="${TL.narrow}" fill="none" stroke="${C.axis}"/>`;
  for (const hz of [0, 250, 500, 750, 1000]) s += `<text x="${TL.axis - 4}" y="${narrowY + TL.narrow - hz / nTop * TL.narrow + 4}" text-anchor="end" class="muted-t" style="font-size:10px">${hz === 1000 ? "1k" : hz}</text>`;
  s += `<text x="2" y="${narrowY - 1}" class="muted-t" style="font-size:9px">Hz</text>`;
  y += TL.narrow + TL.gap;
  // words, then their sounds
  for (const wd of words) {
    const x0 = X(wd.start), x1 = X(wd.end);
    s += `<g class="hit" data-tl="1" data-t0="${wd.start}" data-t1="${wd.end}"><rect x="${x0 + 1}" y="${y}" width="${Math.max(1, x1 - x0 - 2)}" height="${TL.words - 3}" rx="4" fill="${C.chip}"/>${label(x0, x1, y + 14, wd.word, "", 12)}</g>`;
  }
  y += TL.words;
  for (const p of a.phones) {
    if (p.word_index < 0) continue;
    const x0 = X(p.start), x1 = X(p.end), info = phoneInfo(p.phone);
    s += `<g class="hit" data-tl="1" data-t0="${p.start}" data-t1="${p.end}"><line x1="${x0}" x2="${x0}" y1="${y}" y2="${y + TL.sounds - 4}" stroke="${C.axis}"/>${label(x0, x1, y + 12, info?.ipa || p.phone, "ipa", 12)}</g>`;
  }
  y += TL.sounds;
  // seconds of this recording
  const every = [0.5, 1, 2, 5, 10].find((d) => d * pxs >= 48) || 10;
  for (let t = Math.ceil(t0 / every) * every; X(t) <= right; t += every) {
    s += `<line x1="${X(t)}" x2="${X(t)}" y1="${y}" y2="${y + 4}" stroke="${C.axis}"/><text x="${X(t)}" y="${y + 14}" text-anchor="middle" class="muted-t" style="font-size:10px">${t.toFixed(every < 1 ? 1 : 0)} s</text>`;
  }
  y += TL.ticks;
  return `<svg viewBox="0 0 ${w} ${y}" width="100%" style="max-width:${w}px;min-width:${w}px;display:block">${s}</svg>`;
}

const spectrogramCache = new Map();  // "attempt/who" -> Promise of {wide, narrow}

function addSpectrograms(div, who, t0, pxs, rec) {
  const key = `${result.id}/${who}`;
  const url = `${result.spectrograms_url || `/api/attempts/${result.id}/spectrograms`}/${who}`;
  if (!spectrogramCache.has(key)) spectrogramCache.set(key, api(url).catch((e) => { spectrogramCache.delete(key); throw e; }));
  spectrogramCache.get(key).then((s) => {
    for (const [cls, sp] of [["spec-wide", s.wide], ["spec-narrow", s.narrow]]) {
      const svg = div.querySelector("." + cls);
      if (!svg) continue;
      const h = Number(svg.getAttribute("height"));
      const x = (sp.start - sp.step / 2 - t0) * pxs;
      svg.querySelector(".img").innerHTML = `<image href="${spectrogramImage(sp)}" x="${x.toFixed(1)}" y="0" width="${(sp.columns * sp.step * pxs).toFixed(1)}" height="${h}" preserveAspectRatio="none"/>`;
    }
  }).catch((e) => problem($("drill-status"), "SPECTROGRAM", "The spectrogram couldn't be made: " + e.message));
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

// ---------- the parts of the accent ----------

// What each part shows: the views that measure it (functions of a panel). The habits of the
// part come after them.
const PART_VIEWS = {
  vowels: [(panel) => vowelChart(panel, "Vowel chart", (p) => p.vowel && !p.diphthong), (panel) => partNotes(panel, "vowels")],
  diphthongs: [(panel) => vowelChart(panel, "Vowel chart: where each glide starts and ends", (p) => p.diphthong), (panel) => partNotes(panel, "diphthongs")],
  consonants: [(panel) => partNotes(panel, "consonants", "Where yours differ"), (panel) => { if (result.comparison.pairs.some((p) => p.heard !== null)) phones(panel); }],
  voicing: [voicing],
  "word-stress": [(panel) => (result.comparison.stress?.length ? stress(panel) : notYet(panel, "Word stress", "No word of two syllables or more here."))],
  "connected-speech": [connectedSpeech],
  rhythm: [beats, duration],
  intonation: [tune, sentenceStress, intonation],
};

function notYet(panel, title, why) {
  header(panel, title);
  panel.insertAdjacentHTML("beforeend", `<p class="small muted">${esc(why)}</p>`);
}

const partOf = (id) => accent.parts.find((p) => p.id === id);

// How many differences a part has in this take: notes on its sounds, and habits that showed.
function partCount(id) {
  const notes = result.comparison.pairs.reduce((n, p) => n + p.parts.filter((x) => x === id).length, 0);
  const hits = new Set((result.habits || []).filter((o) => o.hit && o.part === id).map((o) => o.habit)).size;
  return notes + hits;
}

function partTabs(panel) {
  const groups = [["segmentals", "Segmentals", "single sounds"], ["prosody", "Prosody", "stress, rhythm, melody"]];
  panel.innerHTML = `<nav class="tabs lab-nav">${groups.map(([branch, name, sub]) => `<div class="tabgroup"><b>${name}<small>${sub}</small></b><div>${
    accent.parts.filter((p) => p.branch === branch).map((p) => {
      const n = partCount(p.id);
      return `<button class="tab" data-part="${p.id}" aria-selected="${lab.part === p.id}">${esc(p.name)}<span class="n ${n ? "" : "zero"}">${n}</span></button>`;
    }).join("")}</div></div>`).join("")}</nav>`;
  for (const b of panel.querySelectorAll("[data-part]")) b.addEventListener("click", () => { lab.part = b.dataset.part; renderDrill(); });
}

// The chosen part: what it is, its views, its habits.
function partView(panel) {
  const part = partOf(lab.part) || accent.parts[0];
  panel.insertAdjacentHTML("beforeend", `<h2 style="margin-top:4px">${esc(part.name)}</h2><p class="explain">${esc(part.about)}</p>`);
  const views = PART_VIEWS[part.id] || [];
  if (!views.length) panel.insertAdjacentHTML("beforeend", `<p class="small muted">Nothing measured here yet: see the plan in the README.</p>`);
  for (const draw of views) {
    const sec = document.createElement("div");
    sec.className = "drill-part";
    panel.append(sec);
    draw(sec);
  }
  const sec = document.createElement("div");
  sec.className = "drill-part";
  panel.append(sec);
  accentHabits(sec, part.id);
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
  vowelSpace(panel, vs);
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
  const g = result.grade, tree = result.dimensions, ev = result.evidence;
  if (!g || !tree) {
    panel.innerHTML = `<h3>Accent score</h3><p class="small muted">Not scored: ${!tree ? "record this take again" : "the score isn't fitted for this accent yet (bench/fit.py)"}.</p>`;
    return;
  }
  const n = lab.native?.grade, who = lab.native?.voice ? esc(lab.native.voice) : "another native voice";
  const status = !lab.native ? '<span class="muted spin">measuring the native voice…</span>' : lab.native.error ? `<span class="bad-t">${esc(lab.native.error)}</span>` : "";
  const maxCost = Math.max(1, ...Object.values(g.dimensions).map((d) => d.cost), ...(n ? Object.values(n.dimensions).map((d) => d.cost) : []));
  const bar = (v, typical) => `<span class="gbar"><i style="width:${Math.min(100, v / maxCost * 100)}%"></i>${typical != null ? `<b style="left:${Math.min(100, typical / maxCost * 100)}%" title="typical native"></b>` : ""}</span>`;
  const dimRow = (d, depth) => {
    const y = g.dimensions[d.id], m = n?.dimensions[d.id], open = lab.openDim === d.id;
    return `<tr class="gdim ${open ? "open" : ""}" data-dim="${d.id}" style="--depth:${depth}">
      <td class="gname">${open ? "▾" : "▸"} ${esc(d.name)}</td>
      <td>${y.raw == null ? '<span class="muted">not measured</span>' : num(y.raw)}</td><td>${num(y.spread, 3)}</td><td>${num(y.distance)}</td><td>${num(y.weight)}</td>
      <td class="gcost">${num(y.cost)} ${bar(y.cost, y.typical)}</td><td>${num(y.typical)}</td>
      <td class="gscore you-t">${num(y.score, 0)}</td><td class="gscore ref-t">${m ? num(m.score, 0) : ""}</td></tr>
      ${open ? `<tr class="gev"><td colspan="9">${evidence(d, ev[d.id], y)}</td></tr>` : ""}`;
  };
  const groupRow = (id, depth) => {
    const grp = tree.groups.find((x) => x.id === id), y = g.parts[id], m = n?.parts[id];
    return `<tr class="ggroup" style="--depth:${depth}"><td class="gname">${esc(grp.name)}${grp.about ? ` <span class="muted small">${esc(grp.about)}</span>` : ""}</td>
      <td colspan="4" class="small muted">Σ cost of its dimensions</td><td class="gcost">${num(y.cost)} ${bar(y.cost, y.typical)}</td><td>${num(y.typical)}</td>
      <td class="gscore you-t">${num(y.score, 0)}</td><td class="gscore ref-t">${m ? num(m.score, 0) : ""}</td></tr>`;
  };
  const walk = (id, depth) => groupRow(id, depth)
    + tree.groups.filter((x) => x.parent === id).map((x) => walk(x.id, depth + 1)).join("")
    + tree.dimensions.filter((d) => d.group === id).map((d) => dimRow(d, depth + 1)).join("");
  const rows = tree.groups.filter((x) => !x.parent).map((x) => walk(x.id, 0)).join("");
  const f = g.fitted || {};
  panel.innerHTML = `<h3>Accent score: <span class="you-t">${num(g.score, 0)}%</span> native${n ? ` <span class="small">(${who}: <span class="ref-t">${num(n.score, 0)}%</span>)</span>` : ""} ${status}</h3>
    <div class="gformula">
      <div><b>Score</b> = 100 ÷ (1 + <i>D</i><sup><i>k</i></sup>) = 100 ÷ (1 + ${num(g.total)}<sup>${num(g.slope)}</sup>) = <b class="you-t">${num(g.score, 1)}%</b></div>
      <div><i>D</i> = Σ cost = ${num(g.total)} (a typical native: ${num(g.typical_total)}). <i>D</i> = 0: 100%; <i>D</i> = 1: 50%. <i>k</i> = ${num(g.slope)}: how steeply the score falls as <i>D</i> grows (by its logarithm, as perception scales).</div>
      <div><b>Cost</b> of a dimension = <i>w</i> × <i>d</i>; <i>d</i> = measured ÷ <i>σ</i>, its distance from the model voice in native spreads (<i>σ</i>: how much the bench's natives differ on it). 0: a perfect match with the model. Not measured: a typical native's cost.</div>
      <div><b>Score alone</b> of a part = the same formula with only that part yours and the rest a typical native's: 100 ÷ (1 + (${num(g.typical_total)} − typical + yours)<sup>${num(g.slope)}</sup>).</div>
      <div class="small muted"><i>σ</i>: the bench's ${f.natives ?? "?"} American natives. <i>w</i>, <i>k</i>: fitted to how native-like American listeners rated ${f.speakers ?? "?"} speakers (Wieling et al. 2014: learners of many first languages, and the natives at what they gave American natives). Learners, each predicted by a fit that never saw them: r = ${num(f.learners_left_out_r)}; never saw their language family: r = ${num(f.families_learners_left_out_r)}.</div>
    </div>
    <div class="gtable"><table class="grade">
      <thead><tr><th>part</th><th>measured</th><th>÷ <i>σ</i></th><th>= <i>d</i></th><th>× <i>w</i></th><th>= cost <span class="legend-dot"></span></th><th>typical native</th><th class="you-t">score alone</th><th class="ref-t">${n ? "native" : ""}</th></tr></thead>
      <tbody>${rows}</tbody>
      <tfoot><tr class="ggroup"><td class="gname">Total <i>D</i></td><td colspan="4"></td><td class="gcost">${num(g.total)}</td><td>${num(g.typical_total)}</td><td class="gscore you-t">${num(g.score, 0)}</td><td class="gscore ref-t">${n ? num(n.score, 0) : ""}</td></tr></tfoot>
    </table></div>`;
  for (const tr of panel.querySelectorAll("[data-dim]")) tr.addEventListener("click", () => { lab.openDim = lab.openDim === tr.dataset.dim ? null : tr.dataset.dim; drawScoreboard(); });
  for (const b of panel.querySelectorAll("[data-ev]")) {
    b.addEventListener("click", (e) => {
      e.stopPropagation();
      const span = JSON.parse(b.dataset.ev), rec = b.dataset.who === "ref" ? result.reference : result.you;
      playSpan(rec.audio_url, span[0] - 0.15, span[1] + 0.15, b, b.dataset.who);
    });
  }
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
