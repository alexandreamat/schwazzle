// Your accent: read one paragraph, then see the score and what the accent is made of (a
// donut of the parts of the gap to the natives, a card per part), drilled down to a
// dimension and the places in the take behind it, each to hear. Any tree of parts works.
// Everything shown comes from the take's `makeup` (distance.py); shares the page's globals
// (index.html, live.js, lab.js): $, api, startLive, stopLive, decode, playSpan, SB_COLORS.

const ACC_EMOJI = {
  segmentals: "🔤", vowels: "👄", consonants: "👅", prosody: "🎶", fluency: "🌊", connected: "🔗",
  word_stress: "🔨", rhythm: "🥁", intonation: "🎵", pace: "⏱️", pauses: "⏸️",
};
const acc = { result: null, view: null, open: null, place: 0, info: null, wave: null };

function openAccent() {
  showScreen("accent");  // live.js
  const it = Object.values(items).find((x) => x.id === "passage-stella") || Object.values(items).at(-1);
  $("acc-text").textContent = it?.text || "";
  if (acc.result) drawAccent();
}

// While you read: the level as bars filling the line over about 30 s, and the time.
const WAVE_N = 46, WAVE_S = 30;
function waveStart() {
  palette();
  const w = { t0: performance.now(), bars: [] };
  acc.wave = w;
  $("acc-meter").hidden = false;
  const tick = () => {
    if (acc.wave !== w) return;
    const t = (performance.now() - w.t0) / 1000, slot = Math.floor(t / WAVE_S * WAVE_N);
    const db = live?.levels?.at(-1) ?? -100, floor = Number.isFinite(live?.floor) ? live.floor : -70;
    const h = Math.max(0.08, Math.min(1, (db - floor - 6) / 40));
    while (w.bars.length <= slot) w.bars.push(0.08);
    w.bars[slot] = Math.max(w.bars[slot] === 0.08 ? 0 : w.bars[slot], h);
    const shown = w.bars.slice(-WAVE_N), step = 268 / WAVE_N;
    let out = "";
    for (let i = 0; i < WAVE_N; i++) {
      const v = shown[i], x = 4 + i * step;
      out += v === undefined
        ? `<circle cx="${x + 1.75}" cy="25" r="1.8" fill="${C.you}"/>`
        : `<rect x="${x}" y="${25 - v * 20}" width="3.5" height="${Math.max(4, v * 40)}" rx="1.5" fill="${C.you}"/>`;
    }
    $("acc-wave").innerHTML = out;
    $("acc-clock").textContent = `${Math.floor(t / 60)}:${String(Math.floor(t % 60)).padStart(2, "0")}`;
    setTimeout(tick, 120);
  };
  tick();
}
function waveStop() { acc.wave = null; $("acc-meter").hidden = true; }

function recIdle(label) {
  const btn = $("acc-rec");
  btn.className = "grow rec";
  btn.textContent = label;
  $("acc-cancel").hidden = true;
  waveStop();
}

$("acc-rec").addEventListener("click", async () => {
  const btn = $("acc-rec");
  if (live) {
    recIdle("Record");
    busy(btn, true, "Listening to your take…");
    const take = await stopLive();
    if (take) await accentSubmit({ ...take, text: $("acc-text").textContent });
    busy(btn, false, "Record");
    return;
  }
  try {
    const onFrames = (fs, error, code) => {
      if (!fs) { recIdle("Record"); return showError($("acc-status"), error, code); }
      if (fs.some((f) => f.f0)) shown();  // the bars and the clock are the answer while you speak
    };
    await startLive({ record: true, onFrames, status: $("acc-status") });
    setStatus($("acc-status"), "");
    btn.className = "grow";
    btn.textContent = "■ Done";
    $("acc-cancel").hidden = false;
    waveStart();
    shown();
  } catch (e) { recIdle("Record"); showError($("acc-status"), e.message, e.code); }
});

$("acc-cancel").addEventListener("click", async () => {
  if (!live) return;
  recIdle("Record");
  setStatus($("acc-status"), "");
  shown();  // the answer: Record is back
  await stopLive();
});

async function accentSubmit(take, from = "") {
  const form = new FormData();
  form.append("audio", take.blob, take.name);
  form.append("text", take.text);
  form.append("voice", $("voice").value);
  form.append("mergers", mergersSetting().join(","));
  setStatus($("acc-status"), "");
  try {
    const r = await api("/api/attempt", { method: "POST", body: form });
    saveTake("accent", { blob: take.blob, name: take.name, text: take.text });  // only takes that worked
    await Promise.all([decode(r.reference.audio_url), decode(r.you.audio_url)]);
    acc.result = r;
    tdTestDone(r);  // today.js: kept, and the week's focus
    acc.view = null;
    acc.open = null;
    acc.info = null;
    drawAccent();
  } catch (e) {
    showError($("acc-status"), from + e.message, e.code);
  }
}

LAST.accent = async (take) => {
  if ($("accent").hidden) location.hash = "#/accent";
  waiting($("acc-status"), "Analyzing your last take here…");
  await accentSubmit(take, "Your last take here: ");
};

// ---------- the result: one screen at a time (the reveal, a dimension, Learn more) ----------

function accTree() {
  const r = acc.result, tree = r.dimensions, m = r.makeup;
  const tops = tree.groups.filter((x) => !x.parent);
  const kids = (id) => [
    ...tree.groups.filter((x) => x.parent === id).map((x) => x.id),
    ...tree.dimensions.filter((d) => d.group === id).map((d) => d.id),
  ];
  const name = (k) => tree.groups.find((x) => x.id === k)?.name || tree.dimensions.find((d) => d.id === k)?.name || k;
  const share = (k) => (m.groups[k] || m.dimensions[k])?.share || 0;
  const top = (k) => { let g = tree.dimensions.find((d) => d.id === k)?.group || k; for (;;) { const p = tree.groups.find((x) => x.id === g)?.parent; if (!p) return g; g = p; } };
  return { tree, m, tops, kids, name, share, top };
}

function drawAccent() {
  const r = acc.result, box = $("acc-result");
  palette();
  result = r;  // playSpan and the Lab's helpers read the page's current result
  $("acc-read").hidden = true;
  $("acc-last").hidden = true;
  box.hidden = false;
  const g = r.grade, m = r.makeup;
  if (!g || !m) {
    box.innerHTML = `<div class="card"><h3>Not scored</h3><p class="small muted">The score isn't fitted for this accent yet.</p></div>${againLink()}`;
    bindAgain(box);
    return shown();
  }
  if (acc.view?.dim) drawDimension(acc.view.dim);
  else if (acc.view?.learn) drawLearn();
  else drawReveal();
  window.scrollTo({ top: 0 });
  shown();
}

function nativeScore() { const g = acc.result.grade; return 100 / (1 + Math.pow(g.typical_total, g.slope)); }

// An Accentometer session's result: the habits it detected, secondary to the score.
function detectedHabits() {
  const s = acc.result.session;
  if (!s) return "";
  const found = s.habits.filter((h) => h.state === "found");
  return `<div class="card"><div class="small muted">We detected these habits</div>
    ${found.length ? found.map((h) => `<div class="row acc-sp"><span>${esc(h.name)}</span><span class="small muted">${h.hits} of ${h.chances}</span></div>`).join("") : `<div class="small">None for sure.</div>`}
    <button class="link small" id="acc-habits">Every habit and your vowels ›</button></div>`;
}

function againLink() { return `<button class="link" id="acc-again">Read again</button>`; }
function bindAgain(box) {
  box.querySelector("#acc-again")?.addEventListener("click", () => {
    if (acc.result?.session) { acc.result = null; location.hash = "#/habits"; return; }
    acc.result = null;
    $("acc-result").hidden = true;
    $("acc-read").hidden = false;
    $("acc-last").hidden = false;
    window.scrollTo({ top: 0 });
    shown();
  });
}

function drawReveal() {
  const box = $("acc-result"), g = acc.result.grade, t = accTree();
  const parts = t.tops.map((x) => x.id).filter((k) => t.share(k) > 0).sort((a, b) => t.share(b) - t.share(a));
  if (acc.open === null) acc.open = parts[0] || "";
  const cards = parts.map((k) => {
    const color = SB_COLORS[k] || C.axis, ds = t.kids(k).sort((a, b) => t.share(b) - t.share(a));
    const head = `<span class="acc-dot" style="background:${color}"></span><b>${esc(t.name(k))}</b>`;
    if (acc.open !== k || ds.length < 2) {
      const go = ds.length < 2 ? `data-dim="${ds[0] || k}"` : `data-part="${k}"`;
      return `<button class="card acc-part" ${go}><span class="row acc-sp"><span>${head}</span><span class="small muted">${Math.round(t.share(k) * 100)}% of the gap ›</span></span></button>`;
    }
    return `<div class="card acc-part open" style="border-color:${color}"><div class="row acc-sp"><span>${head} ${infoButton(k)}</span><span class="small muted">${Math.round(t.share(k) * 100)}% of the gap</span></div>
      ${infoText(k, cap(t.tree.groups.find((x) => x.id === k)?.about || "") + ".")}
      ${ds.map((d) => `<button class="acc-bar" data-dim="${d}"><span class="row acc-sp"><span>${esc(t.name(d))}</span><span class="small muted">${t.share(d) ? Math.round(t.share(d) * 100) + "%" : "like a native"} ›</span></span>
        <span class="acc-track"><i style="width:${t.share(d) * 100}%;background:${color}"></i></span></button>`).join("")}</div>`;
  }).join("");
  box.innerHTML = `
    <h2>Your accent</h2>
    <div class="acc-big">${Math.round(g.score)}<span>% native</span></div>
    ${acc.result.band ? `<div class="small muted">${acc.result.session?.sure ? `Sure to within ${Math.round((acc.result.band[1] - acc.result.band[0]) / 2)} points` : `Not sure yet: between ${Math.round(acc.result.band[0])} and ${Math.round(acc.result.band[1])}`}, ${acc.result.lines} lines read</div>` : ""}
    ${accScale(g.score, nativeScore(), acc.result.band)}
    <h3 class="acc-made">What your accent is made of ${infoButton("makeup")}</h3>
    ${infoText("makeup", "Each part's share of the distance between you and a typical native speaker. Tap a part.")}
    <div class="acc-donut">${accDonut(parts, g.score)}</div>
    ${cards || `<p class="small ontarget">✓ Nothing counted against you: you sound like a native.</p>`}
    ${detectedHabits()}
    <div class="row acc-sp" style="margin-top:10px"><button class="link" id="acc-more">Learn more</button>${againLink()}</div>
    <div class="row">${cards ? `<button class="grow" id="acc-start">Start practicing</button>` : `<button class="grow secondary" id="acc-free">Nothing to fix: play any exercise</button>`}</div>`;
  for (const s of box.querySelectorAll("[data-slice],[data-part]")) {
    s.addEventListener("click", () => {
      const k = s.dataset.slice || s.dataset.part, ds = t.kids(k);
      if (ds.length === 1) { acc.view = { dim: ds[0] }; return drawAccent(); }
      acc.open = k;
      drawReveal();
      shown();
    });
  }
  for (const b of box.querySelectorAll("[data-dim]")) b.addEventListener("click", () => { acc.view = { dim: b.dataset.dim }; drawAccent(); });
  $("acc-more").addEventListener("click", () => { acc.view = { learn: true }; drawAccent(); });
  $("acc-start")?.addEventListener("click", () => { location.hash = "#/"; });
  $("acc-free")?.addEventListener("click", () => { location.hash = "#/exercises"; });
  $("acc-habits")?.addEventListener("click", () => { hb.keep = true; location.hash = "#/habits"; });
  bindAgain(box);
  bindInfo(box);
}

function cap(s) { return s ? s[0].toUpperCase() + s.slice(1) : s; }

function infoButton(id) {
  return `<button class="acc-i" data-info="${id}" aria-label="What is this?">i</button>`;
}
function infoText(id, text) {
  return `<p class="small muted acc-info" data-info-text="${id}" ${acc.info === id ? "" : "hidden"}>${esc(text)}</p>`;
}
function bindInfo(el) {
  for (const b of el.querySelectorAll("[data-info]")) {
    b.addEventListener("click", (e) => {
      e.stopPropagation();
      acc.info = acc.info === b.dataset.info ? null : b.dataset.info;
      for (const t of el.querySelectorAll("[data-info-text]")) t.hidden = t.dataset.infoText !== acc.info;
      shown();
    });
  }
}

// You on a 0-100 line, with where native speakers land.
// `band`: where the score surely is (an Accentometer session's), drawn around you.
function accScale(you, native, band) {
  const W = 300, x = (v) => 8 + Math.max(0, Math.min(100, v)) / 100 * (W - 16);
  return `<svg viewBox="0 0 ${W} 50" style="width:100%;max-width:600px;display:block">
    <rect x="8" y="17" width="${W - 16}" height="8" rx="4" fill="${C.meter}"/>
    <rect x="${x(native)}" y="17" width="${x(100) - x(native)}" height="8" rx="4" fill="${C.native}"/>
    ${band ? `<rect x="${x(band[0])}" y="13" width="${Math.max(2, x(band[1]) - x(band[0]))}" height="16" rx="8" fill="${C.fg}" opacity=".25"/>` : ""}
    <text x="${W - 8}" y="11" text-anchor="end" style="fill:${C.native};font-size:12px">natives</text>
    <circle cx="${x(you)}" cy="21" r="7.5" fill="${C.fg}"/>
    <text x="${x(you)}" y="45" text-anchor="middle" style="fill:${C.fg};font-size:12px">you</text>
    <text x="8" y="45" style="fill:${C.muted};font-size:11px">0</text>
    <text x="${W - 8}" y="45" text-anchor="end" style="fill:${C.muted};font-size:11px">100</text></svg>`;
}

// The top parts as a donut, each slice its share of the gap, the score in the middle.
function accDonut(parts, score) {
  const t = accTree(), S = 220, c = S / 2;
  if (!parts.length) {
    return `<svg viewBox="0 0 ${S} ${S}" style="display:block;margin:0 auto;width:${S}px;max-width:100%;height:auto"><circle cx="${c}" cy="${c}" r="${S * 0.36}" fill="none" stroke="${C.native}" stroke-width="${S * 0.17}"/>
      <text x="${c}" y="${c + 6}" text-anchor="middle" style="fill:${C.fg};font-size:16px;font-weight:600">Like a native</text></svg>`;
  }
  const pt = (r, a) => [c + r * Math.sin(a), c - r * Math.cos(a)];
  let a = 0, out = "";
  for (const k of parts) {
    const sh = t.share(k), a1 = a + sh * 2 * Math.PI - (parts.length === 1 ? 1e-4 : 0);
    const lit = acc.open === k, r0 = S * 0.29, r1 = S * (lit ? 0.48 : 0.45);
    const [x0, y0] = pt(r1, a), [x1, y1] = pt(r1, a1), [x2, y2] = pt(r0, a1), [x3, y3] = pt(r0, a), big = a1 - a > Math.PI ? 1 : 0;
    out += `<path data-slice="${k}" d="M${x0},${y0} A${r1},${r1} 0 ${big} 1 ${x1},${y1} L${x2},${y2} A${r0},${r0} 0 ${big} 0 ${x3},${y3}Z"
      fill="${SB_COLORS[k] || C.axis}" opacity="${lit ? 1 : 0.45}" stroke="${C.bg}" stroke-width="2" style="cursor:pointer"><title>${esc(t.name(k))}</title></path>`;
    const [ex, ey] = pt(S * 0.375, (a + a1) / 2);
    if (sh >= 0.06) out += `<text x="${ex}" y="${ey + 7}" text-anchor="middle" style="font-size:19px;pointer-events:none">${ACC_EMOJI[k] || ""}</text>`;
    a = a1;
  }
  out += `<text x="${c}" y="${c + 6}" text-anchor="middle" style="fill:${C.fg};font-size:30px;font-weight:700">${Math.round(score)}%</text>
    <text x="${c}" y="${c + 26}" text-anchor="middle" style="fill:${C.muted};font-size:13px">native</text>`;
  return `<svg viewBox="0 0 ${S} ${S}" style="display:block;margin:0 auto;width:${S}px;max-width:100%;height:auto">${out}</svg>`;
}

// One dimension: what it measures, you against the natives, and the places it showed, each
// to hear; then practice it.
function drawDimension(id) {
  const box = $("acc-result"), r = acc.result, t = accTree(), g = r.grade;
  const part = t.top(id), dim = t.tree.dimensions.find((d) => d.id === id);
  const all = t.m.dimensions[id]?.findings || [];
  const fs = all.filter((f) => f.sure !== false), slips = all.length - fs.length;  // a session's one-off slips aren't examples
  const places = fs.flatMap((f) => f.rows.map((row) => ({ row, what: findingName(f, t.name(id)) })));
  const mine = g.dimensions[id]?.score;
  const habit = (t.m.habits || []).find((h) => h.dimension === id);
  const crumb = part !== id ? `<button class="link" data-back>Your accent</button> › ${esc(t.name(part))}` : `<button class="link" data-back>Your accent</button>`;
  box.innerHTML = `
    <div class="small muted acc-crumbs">${crumb}</div>
    <h2 style="margin:4px 0 2px">${ACC_EMOJI[id] || ""} ${esc(t.name(id))}</h2>
    <p class="small muted" style="margin:0">${t.share(id) ? `${Math.round(t.share(id) * 100)}% of the gap. ` : ""}${esc(cap(dim?.unit || ""))}.</p>
    ${mine != null ? `<div class="small muted" style="margin:14px 0 0">You and the natives, on this alone</div>${accScale(mine, nativeScore())}` : ""}
    <div class="small muted" style="margin:14px 0 4px">${places.length ? `Where it showed: ${places.length} ${places.length === 1 ? "place" : "places"}` : ""}</div>
    ${places.length ? places.map((p, i) => acc.place === i
      ? `<div class="card acc-place open"><div class="row acc-sp"><b>${esc(p.row.cells[0])}</b><span class="small bad-t">${esc(p.what)}</span></div>
          <div class="row" style="margin-top:8px"><button class="grow secondary" data-play="${i}" data-who="you">▶ You</button>${p.row.ref ? `<button class="grow secondary" data-play="${i}" data-who="ref">▶ Native</button>` : ""}</div></div>`
      : `<button class="card acc-place" data-place="${i}"><span class="row acc-sp"><span>${esc(p.row.cells[0])}</span><span class="small muted">▶ ›</span></span></button>`).join("")
      : t.share(id) ? `<p class="small muted">${slips ? "Nothing here showed in more than one line." : "Measured over the whole recording, not word by word."}</p>` : `<p class="small ontarget">✓ Nothing here counted against you.</p>`}
    ${slips && places.length ? `<p class="small muted">Not shown: ${slips} one-off ${slips === 1 ? "slip" : "slips"}, seen in one line only.</p>` : ""}
    ${habit ? `<div class="row" style="margin-top:10px"><button class="grow" id="acc-practice">Practice this</button></div>` : ""}
    <p class="small muted">Each dimension is one thing you can practice on its own.</p>`;
  box.querySelector("[data-back]").addEventListener("click", () => { acc.view = null; acc.place = 0; drawAccent(); });
  for (const b of box.querySelectorAll("[data-place]")) b.addEventListener("click", () => { acc.place = Number(b.dataset.place); drawDimension(id); shown(); });
  for (const b of box.querySelectorAll("[data-play]")) {
    b.addEventListener("click", () => {
      const row = places[Number(b.dataset.play)].row, ref = b.dataset.who === "ref", span = ref ? row.ref : row.you;
      // a session's row: in its line's recordings
      const line = r.session?.lines.find((l) => l.index === row.line);
      const url = line ? (ref ? line.ref_audio_url : line.you_audio_url) : (ref ? r.reference : r.you).audio_url;
      if (span && url) decode(url).then(() => playSpan(url, span[0] - 0.15, span[1] + 0.15, b, b.dataset.who)).catch((e) => showError(visibleStatus(), e.message));
    });
  }
  $("acc-practice")?.addEventListener("click", () => {
    const s = tdStore();
    s.focus = { ...habit, since: Date.now() };
    tdSave(s);
    location.hash = "#/";
  });
}

// How the score works: how much each dimension counts, the three steps, the Lab.
function drawLearn() {
  const box = $("acc-result"), t = accTree(), shares = acc.result.grade.fitted?.shares || {};
  const ds = Object.keys(shares).sort((a, b) => shares[b] - shares[a]);
  const top = Math.max(...ds.map((k) => shares[k]), 1e-9);
  box.innerHTML = `
    <div class="small muted acc-crumbs"><button class="link" data-back>Your accent</button> › Learn more</div>
    <h2 style="margin:4px 0 10px">How the score works</h2>
    <div class="small muted">Each dimension: how much it counts</div>
    ${ds.map((k) => `<div class="acc-weight"><i style="width:${shares[k] / top * 62}%;background:${SB_COLORS[t.top(k)] || C.axis}"></i><span>${esc(t.name(k))}</span></div>`).join("")}
    <div class="card"><b>1.</b> Each dimension is measured in your recording and compared with how much natives vary on it.</div>
    <div class="card"><b>2.</b> Each counts by how well it alone predicts what American listeners hear.</div>
    <div class="card"><b>3.</b> The total becomes a score: a typical native gets ${Math.round(nativeScore())}.</div>
    ${acc.result.session ? `<div class="card"><b>4.</b> Every line you read counts by how much it holds; the band is where the score lands when the lines are drawn again at random, 8 times in 10.</div>` : `<button class="link" id="acc-lab">Open this take in the Lab: spectrograms, formants, every part ›</button>`}`;
  box.querySelector("[data-back]").addEventListener("click", () => { acc.view = null; drawAccent(); });
  $("acc-lab")?.addEventListener("click", () => openInLab(acc.result, ["Back to your accent", () => { acc.view = { learn: true }; openAccent(); }]).catch((e) => showError(visibleStatus(), e.message, e.code)));
}

// A finding in words: a sound said as another, dropped, or added; else the dimension's words.
function findingName(f, dimName) {
  if (f.expected && f.heard === "nothing") return `${f.expected} dropped`;
  if (f.expected) return `${f.expected} said as ${f.heard}`;
  if (f.heard) return `Extra ${f.heard}`;
  return `Words: ${dimName.toLowerCase()}`;
}
