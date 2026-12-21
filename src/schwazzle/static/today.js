// Today, the home page: this week's focus (one habit from the latest test, accent.js), words
// and phrases dense in it (the server picks them, today.py), each take checked on the focus
// only, and the end of the session. Until there are accounts, the history lives in this
// browser (localStorage). Shares the page's globals (index.html, live.js, accent.js).

const TD_KEY = "schwazzle.today";
const WEEK_MS = 7 * 24 * 3600 * 1000;
const td = { material: null, kind: null, i: 0, take: null, ref: null, busyText: null };

function tdStore() {
  try { return JSON.parse(localStorage.getItem(TD_KEY)) || {}; } catch { return {}; }
}
function tdSave(s) { localStorage.setItem(TD_KEY, JSON.stringify(s)); }
const tdDay = (d = new Date()) => d.toLocaleDateString("en-CA");  // 2026-12-15, local time

// A test (accent.js) is in: kept, and the focus picked when there is none or it is a week old.
function tdTestDone(r) {
  const s = tdStore();
  const habits = r.makeup?.habits || [];
  (s.tests ||= []).push({ day: tdDay(), at: Date.now(), score: r.grade?.score, habits: habits.slice(0, 8) });
  if (!s.focus || Date.now() - s.focus.since > WEEK_MS) s.focus = habits[0] ? { ...habits[0], since: Date.now() } : null;
  tdSave(s);
}

// The focus in words.
function focusName(f) {
  if (!f) return "";
  if (f.expected === "nothing") return `Extra ${f.heard}`;
  if (f.expected && f.heard === "nothing") return `${f.expected} dropped`;
  if (f.dimension === "connected") return `${f.expected}`;
  if (f.expected) return `${f.expected} said as ${f.heard}`;
  if (f.heard) return `Extra ${f.heard}`;
  return ACC_NAMES[f.dimension] || f.dimension.replace(/_/g, " ");
}
const ACC_NAMES = { word_stress: "Word stress", rhythm: "Rhythm", intonation: "Intonation", pace: "Pace", pauses: "Pauses", connected: "Connected speech" };
const focusSound = (f) => (f?.expected ? f.expected.replace(/^\/|\/$/g, "") : null);

function streak(s) {
  let n = 0;
  for (let d = new Date(); s.days?.[tdDay(d)]?.tries; d.setDate(d.getDate() - 1)) n++;
  return n;
}

// ---------- the home page ----------

async function openToday() {
  showScreen("today");
  const s = tdStore(), box = $("today-main");
  if (!s.tests?.length) {
    box.innerHTML = `<div class="card td-start"><h2>How native do you sound?</h2>
      <p>Read one short paragraph. You'll see what your accent is made of, and what to practice first.</p>
      <button id="td-first" class="grow">Start: about 30 seconds</button></div>`;
    $("td-first").addEventListener("click", () => { location.hash = "#/accent"; });
    return shown();
  }
  const f = s.focus, last = s.tests.at(-1), due = last.at + WEEK_MS - Date.now(), n = streak(s);
  const today = s.days?.[tdDay()] || {};
  const dots = (done, of) => `<span class="td-dots">${Array.from({ length: of }, (_, k) => `<i class="${k < done ? "on" : ""}"></i>`).join("")}</span>`;
  box.innerHTML = `
    <div class="row" style="justify-content:space-between"><h2 style="margin:0">Today</h2>${n ? `<span class="small muted">🔥 ${n} day${n === 1 ? "" : "s"}</span>` : ""}</div>
    ${f ? `<div class="card td-focus"><div class="small muted">This week's focus</div>
      <div class="td-focus-name">${ACC_EMOJI[f.dimension] || ""} ${esc(focusName(f))}</div>
      <div class="small muted">${Math.round(f.share * 100)}% of the gap in your last test</div>
      ${tdTrend(s)}</div>` : `<div class="card"><p>Your last test found nothing to work on. Take the weekly test again whenever you like.</p></div>`}
    ${f && focusSound(f) ? `<button class="card td-ex" data-ex="words"><b>1. Words with ${esc(f.expected)}</b>${dots(today.words || 0, WORDS_N)}</button>` : ""}
    ${f ? `<button class="card td-ex" data-ex="phrases"><b>${focusSound(f) ? "2" : "1"}. Phrases for your focus</b>${dots(today.phrases || 0, PHRASES_N)}</button>` : ""}
    <button class="card td-ex td-test" data-test><b>📋 Weekly test</b><span class="small muted">${due > 0 ? `in ${Math.ceil(due / 86400000)} day${due > 86400000 ? "s" : ""}` : "due now"}</span></button>`;
  for (const b of box.querySelectorAll("[data-ex]")) b.addEventListener("click", () => startExercise(b.dataset.ex));
  box.querySelector("[data-test]").addEventListener("click", () => { location.hash = "#/accent"; });
  shown();
}
const WORDS_N = 6, PHRASES_N = 6;

// The focus over the last days: the share of its chances said like a native.
function tdTrend(s) {
  const days = Object.entries(s.days || {}).filter(([, v]) => v.chances).slice(-7);
  if (!days.length) return "";
  const W = 280, H = 70, bw = Math.min(30, (W - 20) / days.length - 8);
  const bars = days.map(([d, v], k) => {
    const h = (v.hits / v.chances) * (H - 22), x = 10 + k * (bw + 8);
    return `<rect x="${x}" y="${H - 16 - h}" width="${bw}" height="${Math.max(h, 1)}" rx="3" fill="${C.ref}" opacity="${d === tdDay() ? 1 : 0.5}"/>
      <text x="${x + bw / 2}" y="${H - 3}" text-anchor="middle" style="fill:${C.muted};font-size:10px">${new Date(d + "T12:00").toLocaleDateString("en", { weekday: "short" })}</text>`;
  }).join("");
  return `<div class="small muted" style="margin-top:8px">Said like a native, by day</div><svg viewBox="0 0 ${W} ${H}" style="width:${W}px;max-width:100%;height:auto">${bars}</svg>`;
}

// ---------- the exercises: one item at a time ----------

async function startExercise(kind) {
  const s = tdStore(), f = s.focus;
  td.kind = kind;
  td.i = 0;
  location.hash = "#/practice";
  $("pr-say").textContent = "";
  $("pr-result").innerHTML = "";
  waiting($("pr-status"), "Choosing words for you…");
  try {
    td.material = await api("/api/today", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ sound: focusSound(f), seed: tdDay() }) });
    setStatus($("pr-status"), "");
    showItem();
  } catch (e) { showError($("pr-status"), e.message, e.code); }
}

function openPractice() {
  if (!td.kind) { location.hash = "#/"; return; }  // opened directly: nothing chosen yet
  showScreen("practice");
}

const items_ = () => (td.kind === "words" ? td.material.words : td.material.phrases);

async function showItem() {
  const list = items_(), text = list[td.i];
  const f = tdStore().focus;
  $("pr-where").textContent = `${td.kind === "words" ? `Words with ${f.expected}` : "Phrases for your focus"}: ${td.i + 1} of ${list.length}`;
  $("pr-say").textContent = text;
  $("pr-say").classList.toggle("td-phrase", td.kind !== "words");
  $("pr-result").innerHTML = "";
  $("pr-next").hidden = true;
  td.ref = null;
  td.busyText = text;
  const buttons = [$("pr-hear"), $("pr-rec")];
  for (const b of buttons) busy(b, true);
  $("pr-rec").textContent = "Record";
  try {
    const r = await api("/api/reference", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ text, voice: $("voice").value }) });
    await decode(r.reference.audio_url);
    if (td.busyText !== text) return;
    td.ref = r.reference;
  } catch (e) {
    if (td.busyText === text) showError($("pr-status"), e.message, e.code);
  }
  if (td.busyText === text) for (const b of buttons) busy(b, false);
}

$("pr-hear").addEventListener("click", () => { if (td.ref) playSpoken(td.ref, $("pr-hear"), "ref"); else showItem(); });

$("pr-rec").addEventListener("click", async () => {
  const btn = $("pr-rec");
  if (live) {
    btn.classList.remove("recording");
    $("pr-cancel").hidden = true;
    busy(btn, true, "Listening to your take…");
    const take = await stopLive();
    if (take) await practiceSubmit(take, items_()[td.i]);
    busy(btn, false, "Again");
    return;
  }
  try {
    const onFrames = (fs, error, code) => {
      if (!fs) return showError($("pr-status"), error, code);
      if (fs.some((x) => x.f0)) shown();
    };
    await startLive({ record: true, onFrames, status: $("pr-status") });
    setStatus($("pr-status"), "");
    btn.textContent = "Done"; btn.classList.add("recording");
    $("pr-cancel").hidden = false;
  } catch (e) { showError($("pr-status"), e.message, e.code); }
});

$("pr-cancel").addEventListener("click", async () => {
  if (!live) return;
  $("pr-cancel").hidden = true;
  const btn = $("pr-rec");
  btn.classList.remove("recording");
  btn.textContent = "Record";
  setStatus($("pr-status"), "");
  shown();
  await stopLive();
});

$("pr-next").addEventListener("click", () => {
  if (td.i + 1 < items_().length) { td.i++; showItem(); } else location.hash = "#/done";
});

async function practiceSubmit(take, text, from = "") {
  const form = new FormData();
  form.append("audio", take.blob, take.name);
  form.append("text", text);
  form.append("voice", $("voice").value);
  form.append("mergers", mergersSetting().join(","));
  setStatus($("pr-status"), "");
  try {
    const r = await api("/api/attempt", { method: "POST", body: form });
    saveTake("practice", { blob: take.blob, name: take.name, text });
    await Promise.all([decode(r.reference.audio_url), decode(r.you.audio_url)]);
    if (items_()[td.i] !== text) return;
    showCheck(r);
  } catch (e) {
    showError($("pr-status"), from + e.message, e.code);
  }
}

LAST.practice = async (take) => {
  if (!td.material || items_()[td.i] !== take.text) return setStatus($("pr-status"), "Your last take was of another text.");
  waiting($("pr-status"), "Analyzing your last take here…");
  await practiceSubmit(take, take.text, "Your last take here: ");
};

// The take, checked on the focus only: each chance of it, said like a native or not.
function showCheck(r) {
  result = r;
  const f = tdStore().focus, sound = focusSound(f);
  let chances = [];
  if (sound) {
    const ran = r.comparison.pairs.some((p) => p.heard !== null);
    if (!ran) {
      $("pr-result").innerHTML = `<p class="small muted">The sound checker isn't running right now, so this take can't be checked. Listen and compare instead.</p>${tdPlays(r)}`;
      $("pr-next").hidden = false;
      return shown();
    }
    chances = r.comparison.pairs.filter((p) => p.ipa === sound && p.you_time && p.checked !== false)
      .map((p) => ({ word: p.word, ok: !p.codes.includes("substituted") && !p.codes.includes("deleted"), heard: p.codes.includes("deleted") ? "dropped" : p.heard ? `said as [${p.heard}]` : "", you: p.you_time, ref: p.ref_time }));
  } else {
    const fs = r.makeup?.dimensions?.[f.dimension]?.findings || [];
    chances = fs.flatMap((x) => x.rows.map((row) => ({ word: row.cells[0], ok: false, heard: "", you: row.you, ref: row.ref })));
  }
  const ok = chances.filter((c) => c.ok).length;
  // today's tally, for the end of the session and the trend
  const s = tdStore(), d = ((s.days ||= {})[tdDay()] ||= { tries: 0, hits: 0, chances: 0 });
  d.tries++; d.hits += ok; d.chances += chances.length;
  d[td.kind] = Math.max(d[td.kind] || 0, td.i + 1);
  tdSave(s);
  const head = sound
    ? (chances.length ? `<b>${esc(f.expected)}</b> <span class="ontarget">${ok} ✓</span> <span class="bad-t">${chances.length - ok} ✗</span>` : `<span class="small muted">No ${esc(f.expected)} was heard in this take.</span>`)
    : (chances.length ? `<b>${esc(focusName(f))}</b>: <span class="bad-t">${chances.length} to fix</span>` : `<b>${esc(focusName(f))}</b> <span class="ontarget">✓ like a native</span>`);
  $("pr-result").innerHTML = `<div class="card"><div>${head}</div>${chances.map((c, k) => `<div class="td-chance"><span>${esc(c.word)}</span>
    <span class="${c.ok ? "ontarget" : "bad-t"}">${c.ok ? "✓" : `✗ ${esc(c.heard)}`}</span>
    <span class="plays"><button class="y" data-c="${k}" data-who="you">▶ you</button>${c.ref ? `<button class="r" data-c="${k}" data-who="ref">▶ native</button>` : ""}</span></div>`).join("")}
    <p class="small muted" style="margin:8px 0 0">Only this week's focus is checked.</p></div>`;
  for (const b of $("pr-result").querySelectorAll("[data-c]")) {
    b.addEventListener("click", () => {
      const c = chances[Number(b.dataset.c)], ref = b.dataset.who === "ref", span = ref ? c.ref : c.you;
      if (span) playSpan((ref ? r.reference : r.you).audio_url, span[0] - 0.2, span[1] + 0.2, b, b.dataset.who);
    });
  }
  $("pr-next").hidden = false;
  $("pr-next").textContent = td.i + 1 < items_().length ? "Next →" : "Finish";
  shown();
}

function tdPlays(r) {
  return `<div class="row"><button class="secondary" onclick="playSpoken(result.you, this, 'you')">▶ you</button><button class="secondary" onclick="playSpoken(result.reference, this, 'ref')">▶ native</button></div>`;
}

// ---------- the end of the session ----------

function openDone() {
  showScreen("done");
  palette();
  const s = tdStore(), d = s.days?.[tdDay()], days = Object.entries(s.days || {}).filter(([, v]) => v.chances);
  const prev = days.filter(([k]) => k !== tdDay()).at(-1)?.[1];
  const pct = (v) => (v?.chances ? Math.round((100 * v.hits) / v.chances) : null);
  const now = pct(d), before = pct(prev), n = streak(s);
  $("done-main").innerHTML = `<h2>Done for today</h2>${n ? `<p class="small muted">🔥 ${n} day${n === 1 ? "" : "s"} in a row</p>` : ""}
    <div class="card">${tdTrend(s) || `<p class="small muted">Nothing checked today yet.</p>`}</div>
    ${now !== null ? `<div class="card row" style="justify-content:space-between"><span>${focusSound(s.focus) ? `Your ${esc(s.focus.expected)}` : esc(focusName(s.focus))}, like a native</span><b>${now}%</b></div>` : ""}
    ${now !== null && before !== null ? `<div class="card row" style="justify-content:space-between"><span>Last time</span><b>${before}%</b></div>` : ""}
    <div class="row"><button class="secondary grow" id="done-more">One more round</button><button class="grow" id="done-close">Close</button></div>`;
  $("done-more").addEventListener("click", () => startExercise(td.kind || "phrases"));
  $("done-close").addEventListener("click", () => { location.hash = "#/"; });
  shown();
}
