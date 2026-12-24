// Today, the home page: this week's focus (one habit from the latest test, accent.js), words
// and phrases dense in it (the server picks them, today.py), each take checked on the focus
// only, and the end of the session. Until there are accounts, the history lives in this
// browser (localStorage). Shares the page's globals (index.html, live.js, accent.js).

const TD_KEY = "schwazzle.today";
const WEEK_MS = 7 * 24 * 3600 * 1000;
const td = { material: null, kind: null, i: 0, take: null, ref: null, busyText: null, free: null };
// What the exercises work on: this week's focus, or what was picked on the Exercises panel
// (td.free; those takes don't count toward Today).
const tdFocus = () => td.free || tdStore().focus;
const tdHome = () => (td.free ? "#/exercises" : "#/");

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
      <p>Read a few lines out loud. You'll see what your accent is made of, and what to practice first.</p>
      <button id="td-first" class="grow">Start: about two minutes</button></div>`;
    $("td-first").addEventListener("click", () => { location.hash = "#/habits"; });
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
    ${confusion(f) ? `<button class="card td-ex" data-duel><b>3. ${s.confirmed?.[duelKey(confusion(f))]?.habit ? `Duel: ${esc(f.expected)} against /${esc(confusion(f).other)}/` : `Is ${esc(f.expected)} → /${esc(confusion(f).other)}/ a habit?`}</b></button>` : ""}
    <button class="card td-ex td-test" data-test><b>📋 Weekly test</b><span class="small muted">${due > 0 ? `in ${Math.ceil(due / 86400000)} day${due > 86400000 ? "s" : ""}` : "due now"}</span></button>`;
  for (const b of box.querySelectorAll("[data-ex]")) b.addEventListener("click", () => startExercise(b.dataset.ex));
  box.querySelector("[data-duel]")?.addEventListener("click", () => startDuel());
  box.querySelector("[data-test]").addEventListener("click", () => { location.hash = "#/habits"; });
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

async function startExercise(kind, free = null) {
  td.free = free;
  const f = tdFocus();
  td.kind = kind;
  td.i = 0;
  location.hash = "#/practice";
  $("pr-say").textContent = "";
  $("pr-result").innerHTML = "";
  waiting($("pr-status"), "Choosing words for you…");
  try {
    td.material = await api("/api/today", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ sound: focusSound(f), seed: free ? String(Math.random()) : tdDay() }) });
    setStatus($("pr-status"), "");
    showItem();
  } catch (e) { showError($("pr-status"), e.message, e.code); }
}

function openPractice() {
  if (!td.kind) { location.hash = "#/"; return; }  // opened directly: nothing chosen yet
  showScreen("practice");
  $("pr-back").textContent = td.free ? "← Exercises" : "← Today";
}

const items_ = () => (td.kind === "words" ? td.material.words : td.material.phrases);

async function showItem() {
  const list = items_(), text = list[td.i];
  const f = tdFocus();
  $("pr-where").textContent = `${td.kind === "words" ? `Words with ${f.expected}` : td.free ? `Phrases for ${focusName(f)}` : "Phrases for your focus"}: ${td.i + 1} of ${list.length}`;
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
  if (td.i + 1 < items_().length) { td.i++; showItem(); } else location.hash = td.free ? "#/exercises" : "#/done";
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
  const f = tdFocus(), sound = focusSound(f);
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
  if (!td.free) {  // today's tally, for the end of the session and the trend
    const s = tdStore(), d = ((s.days ||= {})[tdDay()] ||= { tries: 0, hits: 0, chances: 0 });
    d.tries++; d.hits += ok; d.chances += chances.length;
    d[td.kind] = Math.max(d[td.kind] || 0, td.i + 1);
    tdSave(s);
  }
  const head = sound
    ? (chances.length ? `<b>${esc(f.expected)}</b> <span class="ontarget">${ok} ✓</span> <span class="bad-t">${chances.length - ok} ✗</span>` : `<span class="small muted">No ${esc(f.expected)} was heard in this take.</span>`)
    : (chances.length ? `<b>${esc(focusName(f))}</b>: <span class="bad-t">${chances.length} to fix</span>` : `<b>${esc(focusName(f))}</b> <span class="ontarget">✓ like a native</span>`);
  $("pr-result").innerHTML = `<div class="card"><div>${head}</div>${chances.map((c, k) => `<div class="td-chance"><span>${esc(c.word)}</span>
    <span class="${c.ok ? "ontarget" : "bad-t"}">${c.ok ? "✓" : `✗ ${esc(c.heard)}`}</span>
    <span class="plays"><button class="y" data-c="${k}" data-who="you">▶ you</button>${c.ref ? `<button class="r" data-c="${k}" data-who="ref">▶ native</button>` : ""}</span></div>`).join("")}
    <p class="small muted" style="margin:8px 0 0">${td.free ? `Only ${esc(sound ? f.expected : focusName(f))} is checked.` : "Only this week's focus is checked."}</p></div>`;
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

// ---------- consonants and vowels: is it a habit? then the duel ----------
// A sound said as another: first say a few words with it once each (is it a habit, or only
// sometimes?); only a habit gets the duel, minimal pairs (very, berry) where the recognizer
// decides which word it heard. Server: /api/duel (today.py).

const DUEL_WIN = 5;
const duel = { f: null, data: null, phase: "confirm", i: 0, marks: [], me: 0, them: 0, target: null, last: null, busyText: null };
const confusion = (f) => {
  const other = f?.heard && f.heard !== "nothing" ? f.heard.replace(/^\[|\]$/g, "") : null;
  return focusSound(f) && f.expected !== "nothing" && other ? { sound: focusSound(f), other } : null;
};
const duelKey = (c) => `${c.sound}>${c.other}`;

// `free`: a sound and the one said instead, picked on the Exercises panel, with the phase to
// start in; otherwise this week's focus, confirmed first.
async function startDuel(free = null, phase = null) {
  td.free = free;
  const f = tdFocus(), c = confusion(f);
  if (!c) return;
  Object.assign(duel, { f, data: null, i: 0, marks: [], me: 0, them: 0, target: null, last: null });
  duel.phase = phase || (tdStore().confirmed?.[duelKey(c)]?.habit ? "duel" : "confirm");
  location.hash = "#/duel";
  $("du-main").innerHTML = "";
  waiting($("du-status"), "Choosing words for you…");
  try {
    duel.data = await api("/api/duel", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ ...c, seed: free ? String(Math.random()) : tdDay() }) });
    setStatus($("du-status"), "");
    if (duel.phase === "duel") nextTarget();
    drawDuel();
  } catch (e) { showError($("du-status"), e.message, e.code); }
}

function openDuel() {
  if (!duel.f) { location.hash = "#/"; return; }  // opened directly: nothing chosen yet
  showScreen("duel");
  $("du-back").textContent = td.free ? "← Exercises" : "← Today";
}

function nextTarget() {
  const ps = duel.data.pairs;
  if (!ps.length) { duel.target = null; return; }
  const [a, b] = ps[Math.floor(Math.random() * ps.length)];
  // mostly the word with your sound; sometimes the other, so you tell them apart
  duel.target = Math.random() < 0.7 ? { pair: [a, b], word: a, sound: duel.data.sound } : { pair: [a, b], word: b, sound: duel.data.other };
}

const duelWord = () => (duel.phase === "confirm" ? duel.data.confirm[duel.i] : duel.target?.word);

function drawDuel() {
  const d = duel.data, c = { s: d.sound, o: d.other }, box = $("du-main");
  const dim = duel.f.dimension, crumb = `${ACC_EMOJI[dim] || ""} ${esc(ACC_NAMES[dim] || dim[0].toUpperCase() + dim.slice(1))}`;
  let h;
  if (duel.phase === "confirm") {
    const done = duel.i >= d.confirm.length, bad = duel.marks.filter((m) => m.heard === c.o).length;
    h = `<div class="small muted">${crumb} › is it a habit?</div><h2 style="margin:4px 0">Confirm: /${esc(c.s)}/</h2>
      <p class="small muted" style="margin:0">Say each word once. We check if /${esc(c.s)}/ turns into /${esc(c.o)}/ every time or only sometimes.</p>
      <div class="card du-list">${d.confirm.map((w, k) => {
        const m = duel.marks[k];
        const right = !m ? (k === duel.i ? `<span class="small muted">now</span>` : "") : m.heard === null ? `<span class="small muted">not checked</span>` : m.ok ? `<span class="ontarget">✓ /${esc(c.s)}/</span>` : `<span class="bad-t">heard ${m.heard === "" ? "nothing" : `/${esc(m.heard)}/`}</span>`;
        return `<div class="row acc-sp du-item${k === duel.i ? " now" : ""}"><span>${esc(w)}</span>${right}</div>`;
      }).join("")}</div>`;
    if (done) {
      const habit = bad >= Math.ceil(d.confirm.length / 2);
      h += `<div class="card" style="border:2px solid var(--${habit ? "bad" : "native"})"><b>${bad} of ${d.confirm.length}: ${habit ? "a habit." : "not a habit."}</b>
        <div class="small muted">${habit ? (d.pairs.length ? `Confirmed: the duel against /${esc(c.o)}/ starts. Only a habit gets a duel.` : `Confirmed, but no word pairs differ only by these two sounds. Practice the words instead.`) : `You said /${esc(c.s)}/ right most times. No duel needed: keep it up in phrases.`}</div></div>
        <div class="row">${habit && d.pairs.length ? `<button class="grow" id="du-go">Start the duel</button>` : `<button class="grow" id="du-home">Back to ${td.free ? "exercises" : "Today"}</button>`}</div>`;
    }
  } else if (duel.phase === "duel") {
    const t = duel.target, l = duel.last;
    h = `<div class="small muted">${crumb} › duel</div><h2 style="margin:4px 0">/${esc(c.s)}/ against /${esc(c.o)}/</h2>
      <p class="small muted" style="margin:0">Say the word in purple. The recognizer picks which one it heard.</p>
      <div class="row du-pair">${t.pair.map((w) => `<div class="du-word${w === t.word ? " on" : ""}">${esc(w)}</div>`).join("")}</div>
      ${l ? `<div class="card" style="border:2px solid var(--${l.ok ? "native" : "bad"})"><div class="row acc-sp"><b>${l.heardWord ? `Heard: ${esc(l.heardWord)}` : l.heard === null ? "Not checked: the sound checker isn't running" : `Heard /${esc(l.heard || "nothing")}/: neither word`}</b><span class="${l.ok ? "ontarget" : "bad-t"}">${l.ok ? "✓" : "✗"}</span></div>
        <div class="small muted">You were to say “${esc(l.word)}”.</div>
        <div class="row" style="margin-top:8px"><button class="grow secondary" data-du="you">▶ You</button><button class="grow secondary" data-du="ref">▶ Native</button></div></div>` : ""}
      <div class="card"><div class="small muted">The duel</div><div class="row acc-sp"><span>/${esc(c.s)}/ <b class="ontarget">${duel.me}</b></span><span class="small muted">first to ${DUEL_WIN}</span><span>/${esc(c.o)}/ <b class="bad-t">${duel.them}</b></span></div>
        <div class="acc-track"><i style="width:${(duel.me / DUEL_WIN) * 100}%;background:var(--native)"></i></div></div>`;
  } else {
    const won = duel.me >= DUEL_WIN;
    h = `<h2>${won ? "You won the duel" : `/${esc(c.o)}/ won this time`}</h2>
      <div class="card"><div class="row acc-sp"><span>/${esc(c.s)}/ <b class="ontarget">${duel.me}</b></span><span>/${esc(c.o)}/ <b class="bad-t">${duel.them}</b></span></div></div>
      <p class="small muted">${won ? "Keep it in phrases: that's where the habit comes back." : "Listen to the pairs again, then try another duel."}</p>
      <div class="row"><button class="grow secondary" id="du-again">Another duel</button><button class="grow" id="du-home">Back to ${td.free ? "exercises" : "Today"}</button></div>`;
  }
  box.innerHTML = h;
  const ready = duel.phase === "duel" || (duel.phase === "confirm" && duel.i < d.confirm.length);
  $("du-controls").hidden = !ready;
  if (ready) $("du-hear").textContent = `▶ Native “${duelWord()}”`;
  $("du-go")?.addEventListener("click", () => { duel.phase = "duel"; nextTarget(); drawDuel(); });
  $("du-home")?.addEventListener("click", () => { location.hash = tdHome(); });
  $("du-again")?.addEventListener("click", () => { Object.assign(duel, { phase: "duel", me: 0, them: 0, last: null }); nextTarget(); drawDuel(); });
  for (const b of box.querySelectorAll("[data-du]")) {
    b.addEventListener("click", () => {
      const l = duel.last, ref = b.dataset.du === "ref";
      const span = ref ? l.ref : l.you, rec = ref ? l.r.reference : l.r.you;
      if (span) playSpan(rec.audio_url, span[0] - 0.25, span[1] + 0.25, b, b.dataset.du); else playSpoken(rec, b, b.dataset.du);
    });
  }
  shown();
}

$("du-hear").addEventListener("click", async () => {
  const text = duelWord(), btn = $("du-hear");
  if (!text) return;
  busy(btn, true);
  try {
    const r = await api("/api/reference", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ text, voice: $("voice").value }) });
    await decode(r.reference.audio_url);
    busy(btn, false);
    playSpoken(r.reference, btn, "ref");
  } catch (e) { busy(btn, false); showError($("du-status"), e.message, e.code); }
});

$("du-rec").addEventListener("click", async () => {
  const btn = $("du-rec");
  if (live) {
    btn.className = "grow rec";
    $("du-cancel").hidden = true;
    busy(btn, true, "Listening…");
    const take = await stopLive();
    if (take) await duelSubmit(take, duelWord());
    busy(btn, false, "Record");
    return;
  }
  try {
    const onFrames = (fs, error, code) => {
      if (!fs) return showError($("du-status"), error, code);
      if (fs.some((x) => x.f0)) shown();
    };
    await startLive({ record: true, onFrames, status: $("du-status") });
    setStatus($("du-status"), "");
    btn.className = "grow";
    btn.textContent = "■ Done";
    $("du-cancel").hidden = false;
    shown();
  } catch (e) { showError($("du-status"), e.message, e.code); }
});

$("du-cancel").addEventListener("click", async () => {
  if (!live) return;
  $("du-cancel").hidden = true;
  const btn = $("du-rec");
  btn.className = "grow rec";
  btn.textContent = "Record";
  shown();
  await stopLive();
});

// What the recognizer heard where `sound` should be: null if it isn't running, "" if nothing.
function heardAt(r, sound) {
  const ps = r.comparison.pairs;
  if (!ps.some((p) => p.heard !== null)) return { heard: null };
  const p = ps.find((x) => x.ipa === sound && x.you_time) || ps.find((x) => x.ipa === sound);
  if (!p) return { heard: "" };
  const wrongly = p.codes.includes("substituted") || p.codes.includes("deleted");
  return { heard: p.codes.includes("deleted") ? "" : wrongly ? p.heard : sound, you: p.you_time, ref: p.ref_time };
}

async function duelSubmit(take, word) {
  const form = new FormData();
  form.append("audio", take.blob, take.name);
  form.append("text", word);
  form.append("voice", $("voice").value);
  form.append("mergers", mergersSetting().join(","));
  setStatus($("du-status"), "");
  try {
    const r = await api("/api/attempt", { method: "POST", body: form });
    await Promise.all([decode(r.reference.audio_url), decode(r.you.audio_url)]);
    if (duelWord() !== word) return;
    result = r;
    const d = duel.data;
    if (duel.phase === "confirm") {
      const h = heardAt(r, d.sound);
      duel.marks[duel.i] = { ...h, ok: h.heard === d.sound };
      duel.i++;
      if (duel.i >= d.confirm.length) {
        const s = tdStore(), bad = duel.marks.filter((m) => m.heard === d.other).length;
        (s.confirmed ||= {})[duelKey(d)] = { habit: bad >= Math.ceil(d.confirm.length / 2), of: d.confirm.length, bad, at: Date.now() };
        tdSave(s);
      }
    } else {
      const t = duel.target, h = heardAt(r, t.sound);
      const otherSound = t.sound === d.sound ? d.other : d.sound;
      const heardWord = h.heard === t.sound ? t.word : h.heard === otherSound ? t.pair.find((w) => w !== t.word) : null;
      const ok = h.heard === t.sound;
      if (h.heard !== null) { if (ok) duel.me++; else duel.them++; }
      duel.last = { ...h, ok, heardWord, word: t.word, r };
      if (duel.me >= DUEL_WIN || duel.them >= DUEL_WIN) duel.phase = "end";
      else nextTarget();
    }
    drawDuel();
  } catch (e) {
    showError($("du-status"), e.message, e.code);
  }
}

// ---------- the Exercises panel: every exercise, on anything, at will ----------
// For trying each exercise and giving feedback on it: pick a sound (and the one said instead
// of it) or a part of the accent. Takes here don't count toward Today. The parts without their
// own exercise yet run the phrases checked on that part, and link to their approved mockup.

const EX_MOCKUPS = "https://claude.ai/artifact/7KGrUDZs3GqjjzcRABVr6y";
const EX_PARTS = [
  ["word_stress", "Tap the strong syllable, then say the word"],
  ["rhythm", "Big and small beats: weak syllables short"],
  ["intonation", "Follow the native's pitch line"],
  ["pace", "Read along as the words light up at the native's pace"],
  ["pauses", "Break only where the native does"],
  ["connected", "Link word pairs (call‿Stella), tap the t in “bitter”"],
];
const ex = { sound: null, other: "" };

function openExercises() {
  showScreen("exercises");
  const phones = Object.values(accent.phones);
  ex.sound ||= tdFocus() && focusSound(tdFocus()) || "ɹ";
  const opt = (p) => `<option value="${esc(p.ipa)}">/${esc(p.ipa)}/  ${esc(p.example)}</option>`;
  const mine = [...new Set((tdStore().tests || []).flatMap((t) => t.habits || [])
    .filter((h) => focusSound(h) === ex.sound && confusion(h)).map((h) => confusion(h).other))];
  const isVowel = phones.find((p) => p.ipa === ex.sound)?.vowel;
  const kin = phones.filter((p) => p.ipa !== ex.sound && !!p.vowel === !!isVowel);
  const f = exFocus(), c = confusion(f);
  $("ex-main").innerHTML = `
    <h2>Exercises</h2>
    <p class="small muted" style="margin-top:0">Every exercise, on any sound. Takes here don't count toward Today.</p>
    <div class="card">
      <label class="small muted" for="ex-sound">Sound</label>
      <select id="ex-sound"><optgroup label="Vowels">${phones.filter((p) => p.vowel).map(opt).join("")}</optgroup>
        <optgroup label="Consonants">${phones.filter((p) => !p.vowel).map(opt).join("")}</optgroup></select>
      <label class="small muted" for="ex-other" style="display:block;margin-top:8px">Said instead (for the habit check and the duel)</label>
      <select id="ex-other"><option value="">Choose a sound</option>
        ${mine.length ? `<optgroup label="Heard in your tests">${mine.map((o) => `<option value="${esc(o)}">/${esc(o)}/</option>`).join("")}</optgroup>` : ""}
        <optgroup label="${isVowel ? "Vowels" : "Consonants"}">${kin.map(opt).join("")}</optgroup></select>
    </div>
    <button class="card td-ex" data-ex="words"><b>${ACC_EMOJI[f.dimension]}&nbsp; Words with /${esc(ex.sound)}/</b><span class="small muted">›</span></button>
    <button class="card td-ex" data-ex="phrases"><b>${ACC_EMOJI[f.dimension]}&nbsp; Phrases with /${esc(ex.sound)}/</b><span class="small muted">›</span></button>
    <button class="card td-ex" data-duel="confirm" ${c ? "" : "disabled"}><b>Is /${esc(ex.sound)}/ → /${esc(ex.other || "?")}/ a habit?</b><span class="small muted">${c ? "›" : "pick above"}</span></button>
    <button class="card td-ex" data-duel="duel" ${c ? "" : "disabled"}><b>Duel: /${esc(ex.sound)}/ against /${esc(ex.other || "?")}/</b><span class="small muted">${c ? "›" : "pick above"}</span></button>
    ${isVowel ? `<a class="card td-ex" href="#/vowels"><b>🎯 Live vowel chart</b><span class="small muted">›</span></a>
      <a class="card td-ex" href="#/diphthongs"><b>🌊 Live vowel movement</b><span class="small muted">›</span></a>` : ""}
    <h3>The other parts</h3>
    <p class="small muted" style="margin-top:0">Phrases checked on that part only. Their own exercises are mockups so far.</p>
    ${EX_PARTS.map(([d, own]) => `<div class="card"><button class="td-ex ex-part" data-part="${d}"><b>${ACC_EMOJI[d]} ${esc(ACC_NAMES[d])}: phrases</b><span class="small muted">›</span></button>
      <div class="small muted">Own exercise: ${esc(own)}. <a href="${EX_MOCKUPS}" target="_blank" rel="noopener">Mockup ›</a></div></div>`).join("")}`;
  $("ex-sound").value = ex.sound;
  $("ex-other").value = ex.other;
  $("ex-sound").addEventListener("change", () => { ex.sound = $("ex-sound").value; ex.other = ""; openExercises(); });
  $("ex-other").addEventListener("change", () => { ex.other = $("ex-other").value; openExercises(); });
  for (const b of $("ex-main").querySelectorAll("[data-ex]")) b.addEventListener("click", () => startExercise(b.dataset.ex, exFocus()));
  for (const b of $("ex-main").querySelectorAll("[data-duel]")) b.addEventListener("click", () => startDuel(exFocus(), b.dataset.duel));
  for (const b of $("ex-main").querySelectorAll("[data-part]")) b.addEventListener("click", () => startExercise("phrases", { dimension: b.dataset.part }));
  shown();
}

// The pick as a focus, as the test gives one (accent.js makeup habits).
function exFocus() {
  const vowel = Object.values(accent.phones).find((p) => p.ipa === ex.sound)?.vowel;
  return { dimension: vowel ? "vowels" : "consonants", expected: `/${ex.sound}/`, heard: ex.other ? `[${ex.other}]` : null };
}
