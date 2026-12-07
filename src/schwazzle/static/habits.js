// "Find my habits": you read line after line (random words, then a sentence, and so on)
// while the microphone streams; each line is sent for analysis as soon as you move on, and
// the server keeps the evidence for every habit. Shares the page's globals (index.html,
// live.js): $, api, esc, accent, startLive, stopLive, live, decode, playSpan, mergersSetting.

const hb = {
  session: null,  // the latest state from the server
  index: 0,  // the line being read
  rec: null, chunks: [],  // this line's recording
  voiced: 0, lastVoiced: null, now: 0,  // seconds of voice in this line, last voiced frame, latest frame
  pending: 0,  // lines sent, not analysed yet
  reading: false,
  timer: null,
};
// Auto-advance: move on after this long without voice, once the line has had at least
// VOICE_PER_WORD seconds of voice for each of its words (enough that it was read).
const PAUSE_TO_ADVANCE = 1.0, VOICE_PER_WORD = 0.12;
const STATE_TEXT = {
  found: "Found: one of your habits",
  checking: "Still checking",
  waiting: "No chance to check yet",
  cleared: "Not a habit of yours",
  unavailable: "Can't check here",
};
const ASPECT_TEXT = {
  sounds: "sounds", vowels: "vowels", voicing: "voicing", length: "length", stress: "word stress",
  rhythm: "rhythm", intonation: "intonation", phrasing: "phrasing",
};

function openHabits() {
  showScreen("habits");
  if (!hb.session) {
    $("hb-intro").hidden = false;
    $("hb-reader").hidden = true;
    $("hb-progress").innerHTML = "";
  } else renderHabits();
}

function hbLeave() {
  if (hb.reading) hbStop();
}

$("hb-start").addEventListener("click", async () => {
  const btn = $("hb-start");
  btn.disabled = true;
  setStatus($("hb-status"), "Starting…");
  try {
    hb.session = await api("/api/habits", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ voice: $("voice").value, mergers: mergersSetting() }),
    });
    hb.index = 0; hb.pending = 0;
    prefetch(0, 3);
    await startLive({ onFrames: hbFrames, profile: JSON.parse(localStorage.getItem(profileKey()) || "null") });
    hb.reading = true;
    $("hb-intro").hidden = true;
    $("hb-reader").hidden = false;
    setStatus($("hb-status"), "");
    beginLine();
    hb.timer = setInterval(tick, 1000);
    renderHabits();
  } catch (e) {
    hb.session = null;
    showError($("hb-status"), e.message);
  } finally { btn.disabled = false; }
});

// Prepare the native recordings of the coming lines, so their analysis needn't wait for them.
function prefetch(from, n) {
  for (const line of hb.session.plan.slice(from, from + n)) {
    api("/api/reference", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ text: line.text, voice: hb.session.voice }) }).catch(() => {});
  }
}

function beginLine() {
  const plan = hb.session.plan, line = plan[hb.index], next = plan[hb.index + 1];
  $("hb-now").textContent = line.text;
  $("hb-now").classList.toggle("words", line.kind === "words");
  $("hb-next").textContent = next ? next.text : "";
  hb.voiced = 0; hb.lastVoiced = null;
  hb.chunks = [];
  hb.rec = new MediaRecorder(live.stream);
  const chunks = hb.chunks;
  hb.rec.ondataavailable = (e) => chunks.push(e.data);
  hb.rec.start(250);
  prefetch(hb.index + 2, 1);
  tick();
}

// Moves on to the next line, and sends the one just read (if it was read: a line with
// hardly any voice was skipped). `late`: keep recording the old line a moment longer, as
// a tap may come while its last word still sounds.
function advance(late) {
  const rec = hb.rec, chunks = hb.chunks, index = hb.index;
  if (!rec) return;
  const words = hb.session.plan[index].text.split(/\s+/).length;
  const read = hb.voiced >= VOICE_PER_WORD * words / 2;
  hb.index++;
  if (hb.index < hb.session.plan.length && hb.reading) beginLine();
  else hb.rec = null;
  setTimeout(() => {
    rec.onstop = () => { if (read) sendLine(index, chunks, rec.mimeType); };
    rec.stop();
  }, late ? 400 : 0);
}

async function sendLine(index, chunks, type) {
  type ||= "audio/webm";
  const ext = type.includes("mp4") ? ".m4a" : type.includes("ogg") ? ".ogg" : ".webm";
  const form = new FormData();
  form.append("audio", new Blob(chunks, { type }), "line" + ext);
  hb.pending++;
  tick();
  try {
    const s = await api(`/api/habits/${hb.session.id}/lines/${index}`, { method: "POST", body: form });
    if (s.id === hb.session.id && s.lines.length >= hb.session.lines.length) hb.session = s;
  } catch (e) {
    showError($("hb-status"), e.message);
  } finally {
    hb.pending--;
    renderHabits();
    tick();
  }
}

function hbFrames(frames, error) {
  if (!frames) { if (hb.reading) { showError($("hb-status"), error); hbStop(); } return; }
  for (const f of frames) {
    hb.now = f.t;
    if (f.f0 !== null) { hb.voiced += 0.02; hb.lastVoiced = f.t; }
  }
  if (!hb.reading || !$("hb-auto").checked || hb.lastVoiced === null) return;
  const words = hb.session.plan[hb.index].text.split(/\s+/).length;
  if (hb.voiced >= VOICE_PER_WORD * words && hb.now - hb.lastVoiced >= PAUSE_TO_ADVANCE) advance(false);
}

$("hb-advance").addEventListener("click", () => { if (hb.reading) advance(true); });
document.addEventListener("keydown", (e) => {
  if ($("habits").hidden || !hb.reading || e.repeat) return;
  if (e.key === "Enter" || e.key === " ") { e.preventDefault(); advance(true); }
});
$("hb-stop").addEventListener("click", () => hbStop());

function hbStop() {
  if (!hb.reading) return;
  hb.reading = false;
  if (hb.rec) advance(true);
  clearInterval(hb.timer);
  setTimeout(stopLive, 500);  // after the last line's recorder has stopped
  $("hb-reader").hidden = true;
  $("hb-intro").hidden = false;
  $("hb-start").textContent = "● Start a new session";
  $("hb-explain").hidden = true;
  renderHabits();
}

function minutesLeft() {
  return hb.session.minutes * 60 - (Date.now() / 1000 - hb.session.started);
}

// The line counter, the clock and the analysis queue; stops reading when time is up or
// every habit is decided.
function tick() {
  if (!hb.session) return;
  const left = minutesLeft();
  if (hb.reading && (left <= 0 || hb.session.finished)) {
    hbStop();
    return;
  }
  const clock = left > 0 ? `${Math.floor(left / 60)}:${String(Math.floor(left % 60)).padStart(2, "0")} left` : "time's up";
  const queue = hb.pending ? ` · analysing ${hb.pending} line${hb.pending === 1 ? "" : "s"}…` : "";
  $("hb-meter").textContent = (hb.reading ? `Line ${hb.index + 1} · ${clock}` : "") + queue;
}

function renderHabits() {
  const s = hb.session, box = $("hb-progress");
  if (!s) { box.innerHTML = ""; return; }
  const by = {};
  for (const h of s.habits) (by[h.state] ||= []).push(h);
  const decided = s.habits.filter((h) => ["found", "cleared", "unavailable"].includes(h.state)).length;
  const done = s.lines.filter((l) => !l.error).length, failed = s.lines.length - done;
  let head;
  if (s.finished) head = "Every habit is decided.";
  else if (!hb.reading && !hb.pending && s.lines.length) head = `Stopped with ${s.habits.length - decided} habit${s.habits.length - decided === 1 ? "" : "s"} still undecided: those need more reading.`;
  else head = "Keep reading: each line adds evidence.";
  let h = `<div class="card"><h3>${esc(head)}</h3>
    <div class="hb-bar" role="progressbar" aria-valuemin="0" aria-valuemax="${s.habits.length}" aria-valuenow="${decided}"><i style="width:${(100 * decided / s.habits.length).toFixed(1)}%"></i></div>
    <p class="small muted" style="margin:6px 0 0">${decided} of ${s.habits.length} habits decided · ${done} line${done === 1 ? "" : "s"} analysed${failed ? ` · ${failed} couldn't be used` : ""}</p></div>`;
  for (const state of ["found", "checking", "waiting", "cleared", "unavailable"]) {
    const list = by[state];
    if (!list) continue;
    // found and still-checking habits open; the rest folded, to keep the page short
    const open = state === "found" || state === "checking" ? " open" : "";
    h += `<details class="hb-group"${open}><summary class="hb-state ${state}">${STATE_TEXT[state]} <span class="muted">(${list.length})</span></summary>`;
    if (state === "unavailable") h += `<p class="small muted">These need the phone recogniser, which isn't running on this server.</p>`;
    h += `<ul class="hb-list">${list.map((x) => habitRow(x, s)).join("")}</ul></details>`;
  }
  const lastError = [...s.lines].reverse().find((l) => l.error);
  if (lastError) h += `<p class="small muted">Line ${lastError.index + 1} couldn't be used: ${esc(lastError.error)}</p>`;
  box.innerHTML = h;
  for (const b of box.querySelectorAll("[data-ex]")) b.addEventListener("click", () => playExample(b));
}

function habitRow(x, s) {
  const evidence = x.chances
    ? `${x.hits} of ${x.chances} time${x.chances === 1 ? "" : "s"}, in ${x.items === 1 ? "1" : x.items + " different"} ${x.lines === "sentences" ? "sentence" : "word"}${x.items === 1 ? "" : "s"}`
    : "";
  // how sure the habit is yours: 0 (surely not) to 1 (surely)
  const meter = x.chances && x.state !== "unavailable"
    ? `<span class="hb-p" title="How likely this is a habit of yours"><i style="width:${(100 * x.p).toFixed(0)}%"></i></span>` : "";
  const examples = x.state === "found" || x.state === "checking"
    ? x.examples.map((e, k) => exampleChip(e, k, x.id, s)).join("") : "";
  return `<li><div class="hb-row"><b>${esc(x.name)}</b> <span class="chip-aspect">${esc(ASPECT_TEXT[x.aspect] || x.aspect)}</span></div>
    <div class="small muted">${esc(x.about)}</div>
    ${evidence ? `<div class="small hb-ev">${meter}${esc(evidence)}</div>` : ""}
    ${examples ? `<div class="hb-ex">${examples}</div>` : ""}</li>`;
}

function exampleChip(e, k, id, s) {
  const line = s.lines.find((l) => l.index === e.line);
  if (!line?.you_audio_url || !e.you_time) return "";
  const label = e.item.length > 24 ? e.item.slice(0, 22) + "…" : e.item;
  return `<span class="plays"><span class="small" title="${esc(e.item)}">${esc(label)}${e.detail ? ` <span class="muted">${esc(e.detail)}</span>` : ""}</span>` +
    `<button class="y" data-ex="${esc(id)}:${k}" data-who="you">▶ you</button>` +
    (e.ref_time ? `<button class="r" data-ex="${esc(id)}:${k}" data-who="ref">▶ native</button>` : "") + `</span>`;
}

async function playExample(b) {
  const [id, k] = b.dataset.ex.split(":"), who = b.dataset.who;
  const x = hb.session.habits.find((h) => h.id === id), e = x?.examples[Number(k)];
  const line = hb.session.lines.find((l) => l.index === e?.line);
  if (!line) return;
  const url = who === "ref" ? line.ref_audio_url : line.you_audio_url, [t0, t1] = who === "ref" ? e.ref_time : e.you_time;
  try {
    await decode(url);
    playSpan(url, t0 - 0.15, t1 + 0.15, b, who);
  } catch (err) { showError($("hb-status"), "Couldn't play it: " + err.message); }
}
