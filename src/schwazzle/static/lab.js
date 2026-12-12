// The Lab: one take of a word or a phrase, and every part of the accent (anatomy.yaml).
// On top, each speaker's timeline, one second as wide for both: the waveform shaded where the
// voice buzzes, the spectrogram with the formants measured, the low harmonics with the pitch
// measured (it must lie on the lowest), the words and their sounds. Under it, one tab per part
// of the accent, each with the views that measure it, drawn by the same code as the full
// check, and the American habits of that part.
// Shares the page's globals (index.html, live.js): result, accent, buffers, peaks, C, ...

const lab = { part: "intonation", native: null, nativeKey: "" };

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

// ---------- scores: yours and another native voice's, judged the same way ----------

// The Schwazzle score of the take, overall and per part (habits.scores), for you and for
// another native voice saying the same text (api native_check): bars from 0 to 100, one row
// per part; a part with no counted habit that had a chance has no bar. Tap a row to open it.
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

function drawScoreboard() {
  const panel = $("lab-scores");
  if (!panel || !result?.scores) return;
  const you = result.scores, nat = lab.native?.scores;
  const rows = [["overall", "Overall", you.overall, nat?.overall], ...accent.parts.map((p) => [p.id, p.name, you.parts[p.id], nat?.parts[p.id]])];
  // the headline: % American, the classifier's verdict predicted from the parts (american.py)
  if (you.american != null) rows.unshift(["american", "% American", you.american, nat?.american]);
  const W = Math.min(width(panel), 620), L = 150, R = W - 34, rowH = 26, X = (v) => L + v / 100 * (R - L);
  let s = "";
  rows.forEach(([id, name, y, n], i) => {
    const y0 = i * rowH + 18, bold = id === "overall" || id === "american" ? "font-weight:700;" : "";
    s += `<g class="hit" data-score-part="${id}"><rect x="0" y="${y0 - 2}" width="${W}" height="${rowH}" fill="transparent"/>`;
    s += `<text x="0" y="${y0 + 13}" style="${bold}font-size:13px;fill:${C.fg}">${esc(name)}</text>`;
    if (y == null && n == null) s += `<text x="${L}" y="${y0 + 13}" class="muted-t" style="font-size:11px">no counted habit had a chance here</text>`;
    for (const [v, col, dy] of [[n, C.ref, 0], [y, C.you, 10]]) {
      if (v == null) continue;
      s += `<rect x="${L}" y="${y0 + dy}" width="${X(v) - L}" height="8" rx="2" fill="${col}"/><text x="${X(v) + 4}" y="${y0 + dy + 8}" style="font-size:10px;fill:${C.fg}">${Math.round(v)}</text>`;
    }
    s += "</g>";
  });
  for (const v of [0, 50, 100]) s += `<line x1="${X(v)}" x2="${X(v)}" y1="12" y2="${rows.length * rowH + 16}" stroke="${C.grid}"/><text x="${X(v)}" y="9" text-anchor="middle" class="muted-t" style="font-size:10px">${v}</text>`;
  const who = lab.native?.voice ? ` (${esc(lab.native.voice)})` : "";
  const status = !lab.native ? '<span class="muted spin">measuring the native voice…</span>' : lab.native.error ? `<span class="bad-t">${esc(lab.native.error)}</span>` : "";
  panel.innerHTML = `<h3>Schwazzle score</h3><div class="legend small"><span><i style="background:${C.ref}"></i>another native voice${who}</span><span><i style="background:${C.you}"></i>you</span>
    <span>100: no habit beyond what natives do. The native isn't 100 everywhere: voices differ, and so do measurements.</span>${you.american != null ? "<span>% American: the accent classifier's verdict, predicted from the parts (fitted on the bench).</span>" : ""}${status}</div>
    <svg viewBox="0 0 ${W} ${rows.length * rowH + 20}" style="max-width:${W}px">${s}</svg>`;
  for (const g of panel.querySelectorAll("[data-score-part]")) {
    if (g.dataset.scorePart === "overall" || g.dataset.scorePart === "american") continue;
    g.addEventListener("click", () => { lab.part = g.dataset.scorePart; renderDrill(); document.querySelector(".lab-body")?.scrollIntoView({ behavior: "smooth" }); });
  }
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
