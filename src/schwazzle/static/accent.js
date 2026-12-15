// Your accent: read one paragraph, then see the score and what the accent is made of (a
// donut of the parts of the gap to the natives), drilled down to the sounds behind each part.
// Everything shown comes from the take's `makeup` (distance.py); shares the page's globals
// (index.html, live.js, lab.js): $, api, startLive, stopLive, decode, playSpan, SB_COLORS.

const ACC_EMOJI = {
  segments: "🔤", vowels: "👄", consonants: "👅", prosody: "🎶", fluency: "🌊",
  vowel_substitutions: "👄", weak_vowels: "🪶", consonant_substitutions: "👅", consonant_deletions: "✂️",
  insertions: "➕", word_stress: "🔨", intonation: "🎵", pace: "⏱️", pauses: "⏸️",
};
const acc = { result: null, path: [], info: null };

function openAccent() {
  showScreen("accent");  // live.js
  const it = Object.values(items).find((x) => x.id === "passage-stella") || Object.values(items).at(-1);
  $("acc-text").textContent = it?.text || "";
  if (acc.result) drawAccent();
}

$("acc-rec").addEventListener("click", async () => {
  const btn = $("acc-rec");
  if (live) {
    btn.classList.remove("recording");
    $("acc-cancel").hidden = true;
    busy(btn, true, "Listening to your take…");
    const take = await stopLive();
    if (take) await accentSubmit({ ...take, text: $("acc-text").textContent });
    busy(btn, false, "Record again");
    return;
  }
  try {
    const onFrames = (fs, error, code) => {
      if (!fs) return showError($("acc-status"), error, code);
      if (fs.some((f) => f.f0)) shown();  // the red Stop button is the answer while you speak
    };
    await startLive({ record: true, onFrames, status: $("acc-status") });
    setStatus($("acc-status"), "");
    btn.textContent = "Done"; btn.classList.add("recording");
    $("acc-cancel").hidden = false;
  } catch (e) { showError($("acc-status"), e.message, e.code); }
});

$("acc-cancel").addEventListener("click", async () => {
  if (!live) return;
  $("acc-cancel").hidden = true;
  const btn = $("acc-rec");
  btn.classList.remove("recording");
  btn.textContent = "Record";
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
    acc.path = [];
    acc.info = null;
    drawAccent();
    $("acc-result").scrollIntoView({ behavior: "smooth", block: "start" });
  } catch (e) {
    showError($("acc-status"), from + e.message, e.code);
  }
}

LAST.accent = async (take) => {
  if ($("accent").hidden) location.hash = "#/accent";
  waiting($("acc-status"), "Analyzing your last take here…");
  await accentSubmit(take, "Your last take here: ");
};

// ---------- the result ----------

function drawAccent() {
  const r = acc.result, box = $("acc-result");
  palette();
  result = r;  // playSpan and the Lab's helpers read the page's current result
  box.hidden = false;
  const g = r.grade, m = r.makeup;
  if (!g || !m) {
    box.innerHTML = `<div class="card"><h3>Not scored</h3><p class="small muted">The score isn't fitted for this accent yet.</p></div>`;
    return shown();
  }
  const native = 100 / (1 + Math.pow(g.typical_total, g.slope));
  box.innerHTML = `
    <h2>Your accent</h2>
    <div class="acc-big">${Math.round(g.score)}<span>% native</span></div>
    ${accScale(g.score, native)}
    <h3 style="margin-top:18px">What your accent is made of ${infoButton("makeup")}</h3>
    ${infoText("makeup", "Each part's share of the distance between you and a typical native speaker. Tap a part.")}
    <div class="acc-donut">${accDonut(m)}</div>
    <div id="acc-detail"></div>
    <div class="row" style="margin-top:14px">
      <button class="link" id="acc-more">Learn more: how it's measured</button>
    </div>
    <div class="row"><button class="grow" id="acc-start">Start practicing</button></div>`;
  for (const s of box.querySelectorAll("[data-slice]")) s.addEventListener("click", () => { acc.path = [s.dataset.slice]; drawAccent(); });
  $("acc-more").addEventListener("click", () => { checkCarry = r; location.hash = "#/check"; });
  $("acc-start").addEventListener("click", () => { location.hash = "#/"; });
  bindInfo(box);
  drawDetail();
  shown();
}

function infoButton(id) {
  return `<button class="acc-i" data-info="${id}" aria-label="What is this?">i</button>`;
}
function infoText(id, text) {
  return `<p class="small muted acc-info" data-info-text="${id}" ${acc.info === id ? "" : "hidden"}>${esc(text)}</p>`;
}
function bindInfo(el) {
  for (const b of el.querySelectorAll("[data-info]")) {
    b.addEventListener("click", () => {
      acc.info = acc.info === b.dataset.info ? null : b.dataset.info;
      for (const t of el.querySelectorAll("[data-info-text]")) t.hidden = t.dataset.infoText !== acc.info;
      shown();
    });
  }
}

// You on a 0-100 line, with where a typical native speaker lands.
function accScale(you, native) {
  const W = 600, x = (v) => 12 + Math.max(0, Math.min(100, v)) / 100 * (W - 24);
  return `<svg viewBox="0 0 ${W} 58" style="width:100%;max-width:${W}px;display:block">
    <rect x="12" y="22" width="${W - 24}" height="8" rx="4" fill="${C.meter}"/>
    <rect x="${x(native)}" y="22" width="${x(100) - x(native)}" height="8" rx="4" fill="${C.ref}"/>
    <text x="${x(native)}" y="14" text-anchor="middle" style="fill:${C.ref};font-size:13px">typical native</text>
    <circle cx="${x(you)}" cy="26" r="8" fill="${C.you}"/>
    <text x="${x(you)}" y="52" text-anchor="middle" style="fill:${C.you};font-size:13px;font-weight:600">you</text>
    <text x="12" y="52" style="fill:${C.muted};font-size:12px">0</text>
    <text x="${W - 12}" y="52" text-anchor="end" style="fill:${C.muted};font-size:12px">100</text></svg>`;
}

// The top parts as a donut, each slice its share of the gap. The chosen slice is lit and
// pulled out; the others dim. The donut itself never changes shape.
function accDonut(m) {
  const tops = acc.result.dimensions.groups.filter((x) => !x.parent);
  const S = 220, c = S / 2, chosen = acc.path[0] || null;
  const parts = tops.map((t) => ({ ...t, share: m.groups[t.id]?.share || 0 })).filter((t) => t.share > 0);
  if (!parts.length) {
    return `<svg viewBox="0 0 ${S} ${S}" style="display:block;margin:0 auto;width:${S}px;max-width:100%;height:auto"><circle cx="${c}" cy="${c}" r="${S * 0.36}" fill="none" stroke="${C.ref}" stroke-width="${S * 0.17}"/>
      <text x="${c}" y="${c + 6}" text-anchor="middle" style="fill:${C.fg};font-size:16px;font-weight:600">Like a native</text></svg>`;
  }
  const pt = (r, a) => [c + r * Math.sin(a), c - r * Math.cos(a)];
  let a = 0, out = "";
  for (const p of parts) {
    const a1 = a + p.share * 2 * Math.PI - (parts.length === 1 ? 1e-4 : 0);
    const lit = !chosen || chosen === p.id, r0 = S * 0.27, r1 = S * (chosen === p.id ? 0.48 : 0.44);
    const [x0, y0] = pt(r1, a), [x1, y1] = pt(r1, a1), [x2, y2] = pt(r0, a1), [x3, y3] = pt(r0, a), big = a1 - a > Math.PI ? 1 : 0;
    out += `<path data-slice="${p.id}" d="M${x0},${y0} A${r1},${r1} 0 ${big} 1 ${x1},${y1} L${x2},${y2} A${r0},${r0} 0 ${big} 0 ${x3},${y3}Z"
      fill="${SB_COLORS[p.id] || C.axis}" opacity="${lit ? 1 : 0.3}" stroke="${C.bg}" stroke-width="2" style="cursor:pointer"><title>${esc(p.name)}</title></path>`;
    const [ex, ey] = pt(S * 0.36, (a + a1) / 2);
    if (p.share >= 0.06) out += `<text x="${ex}" y="${ey + 7}" text-anchor="middle" style="font-size:19px;pointer-events:none">${ACC_EMOJI[p.id] || ""}</text>`;
    a = a1;
  }
  const mid = chosen ? parts.find((p) => p.id === chosen) : null;
  out += mid
    ? `<text x="${c}" y="${c + 2}" text-anchor="middle" style="fill:${C.fg};font-size:26px;font-weight:700">${Math.round(mid.share * 100)}%</text>
       <text x="${c}" y="${c + 22}" text-anchor="middle" style="fill:${C.muted};font-size:12px">${esc(mid.name)}</text>`
    : `<text x="${c}" y="${c + 6}" text-anchor="middle" style="fill:${C.muted};font-size:13px">tap a part</text>`;
  const legend = parts.map((p) => `<button class="acc-key" data-slice="${p.id}" aria-pressed="${chosen === p.id}"><i style="background:${SB_COLORS[p.id] || C.axis}"></i>${ACC_EMOJI[p.id] || ""} ${esc(p.name)} <b>${Math.round(p.share * 100)}%</b></button>`).join("");
  return `<svg viewBox="0 0 ${S} ${S}" style="display:block;margin:0 auto;width:${S}px;max-width:100%;height:auto">${out}</svg><div class="acc-keys">${legend}</div>`;
}

// Below the donut: the chosen part, its parts as bars (share of the gap), down to a
// dimension's findings, the sounds and words behind it, each to hear.
function drawDetail() {
  const box = $("acc-detail");
  const id = acc.path.at(-1);
  if (!id) { box.innerHTML = ""; return; }
  const r = acc.result, tree = r.dimensions, m = r.makeup;
  const group = tree.groups.find((x) => x.id === id), dim = tree.dimensions.find((d) => d.id === id);
  const name = (k) => tree.groups.find((x) => x.id === k)?.name || tree.dimensions.find((d) => d.id === k)?.name || k;
  const shareOf = (k) => (m.groups[k] || m.dimensions[k])?.share || 0;
  const color = SB_COLORS[acc.path[0]] || C.axis;
  const crumbs = acc.path.length > 1
    ? `<div class="small muted acc-crumbs">${acc.path.slice(0, -1).map((k, i) => `<button class="link" data-crumb="${i}">${esc(name(k))}</button>`).join(" › ")} ›</div>` : "";
  const about = group ? group.about : dim?.unit;
  let h = `${crumbs}<div class="row" style="justify-content:space-between"><h3 style="margin:0">${ACC_EMOJI[id] || ""} ${esc(name(id))} ${about ? infoButton(id) : ""}</h3>
    <span class="small muted">${Math.round(shareOf(id) * 100)}% of the gap</span></div>${about ? infoText(id, about[0].toUpperCase() + about.slice(1) + ".") : ""}`;
  if (group) {
    const kids = [
      ...tree.groups.filter((x) => x.parent === id).map((x) => x.id),
      ...tree.dimensions.filter((d) => d.group === id).map((d) => d.id),
    ].sort((a, b) => shareOf(b) - shareOf(a));
    h += kids.map((k) => `<button class="acc-bar" data-kid="${k}">
      <span class="row" style="justify-content:space-between"><span>${ACC_EMOJI[k] || ""} ${esc(name(k))}</span><span class="small muted">${shareOf(k) ? Math.round(shareOf(k) * 100) + "%" : "like a native"} ›</span></span>
      <span class="acc-track"><i style="width:${Math.max(shareOf(k) * 100, 0)}%;background:${color}"></i></span></button>`).join("");
  } else {
    const fs = m.dimensions[id]?.findings || [];
    if (!fs.length) h += `<p class="small ontarget">✓ Nothing here counted against you.</p>`;
    h += fs.map((f, i) => `<div class="acc-find">
      <div class="row" style="justify-content:space-between"><b>${esc(findingName(f, name(id)))}</b><span class="small muted">${f.of ? `${f.count} of ${f.of}` : `${f.count}×`}</span></div>
      <div class="acc-words">${f.rows.map((row, j) => `<span class="acc-word">${esc(row.cells[0])}
        <button class="y" data-play="${i}.${j}" data-who="you">▶ you</button>${row.ref ? `<button class="r" data-play="${i}.${j}" data-who="ref">▶ native</button>` : ""}</span>`).join("")}</div></div>`).join("");
  }
  box.innerHTML = `<div class="card acc-panel" style="border-color:${color}">${h}</div>`;
  for (const b of box.querySelectorAll("[data-kid]")) b.addEventListener("click", () => { acc.path.push(b.dataset.kid); drawDetail(); shown(); });
  for (const b of box.querySelectorAll("[data-crumb]")) b.addEventListener("click", () => { acc.path = acc.path.slice(0, Number(b.dataset.crumb) + 1); drawDetail(); shown(); });
  for (const b of box.querySelectorAll("[data-play]")) {
    b.addEventListener("click", () => {
      const [i, j] = b.dataset.play.split(".").map(Number), row = m.dimensions[id].findings[i].rows[j];
      const ref = b.dataset.who === "ref", span = ref ? row.ref : row.you, rec = ref ? r.reference : r.you;
      if (span) playSpan(rec.audio_url, span[0] - 0.15, span[1] + 0.15, b, b.dataset.who);
    });
  }
  bindInfo(box);
}

// A finding in words: a sound said as another, dropped, or added; else the dimension's words.
function findingName(f, dimName) {
  if (f.expected && f.heard === "nothing") return `${f.expected} dropped`;
  if (f.expected) return `${f.expected} said as ${f.heard}`;
  if (f.heard) return `Extra ${f.heard}`;
  return `Words: ${dimName.toLowerCase()}`;
}
