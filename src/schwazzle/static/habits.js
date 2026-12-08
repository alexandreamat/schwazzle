// Accentometer: you read line after line (random words, then a sentence, and so on)
// while the microphone streams; each line is sent for analysis as soon as you move on, and
// the server keeps the evidence for every habit. Shares the page's globals (index.html,
// live.js): $, api, esc, accent, startLive, stopLive, live, decode, playSpan, mergersSetting.

const hb = {
  session: null,  // the latest state from the server
  index: 0,  // the line being read
  rec: null, chunks: [],  // this line's recording
  voiced: 0,  // seconds of voice in this line
  pending: 0,  // lines sent, not analysed yet
  growing: false,  // asking for more lines
  reading: false,
  timer: null,
  diagnosis: null, diagnosing: false, diagnosisError: "",  // the accent score and what moves it
};
const MIN_DIAGNOSIS = 3;  // lines analysed before the score is worth working out
// The plan grows as you read, chosen for the habits still undecided: when no more than AHEAD
// lines are left after the one being read, the server is asked for more.
const AHEAD = 4;
// A line counts as read with at least this much voice per word (seconds), half of it on a
// tap that may come early.
const VOICE_PER_WORD = 0.12;
const STATE_TEXT = {
  found: "Accented speech habits",
  occasional: "Occasional mistakes",
  checking: "Still checking",
  waiting: "Not seen",
  unavailable: "Needs the phone recogniser",
};
const ASPECT_TEXT = {
  sounds: "sounds", vowels: "vowels", voicing: "voicing", length: "length", stress: "word stress",
  rhythm: "rhythm", intonation: "intonation", phrasing: "phrasing",
};

function openHabits() {  // afresh each time: no old session
  showScreen("habits");
  hb.session = null;
  $("hb-start").textContent = "● Start reading";
  $("hb-footer").hidden = true;
  $("hb-intro").hidden = false;
  $("hb-reader").hidden = true;
  $("hb-progress").innerHTML = "";
  setStatus($("hb-status"), "");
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
      body: JSON.stringify({ voice: $("voice").value, mergers: mergersSetting(), confidence: Number($("hb-confidence").value) }),
    });
    hb.index = 0; hb.pending = 0; hb.growing = false;
    hb.diagnosis = null; hb.diagnosisError = "";
    prefetch(0, 3);
    await startLive({ onFrames: hbFrames });
    hb.reading = true;
    $("hb-intro").hidden = true;
    $("hb-reader").hidden = false;
    $("hb-footer").hidden = false;
    setStatus($("hb-status"), "");
    beginLine();
    hb.timer = setInterval(tick, 1000);
    renderHabits();
  } catch (e) {
    hb.session = null;
    showError($("hb-status"), e.message, e.code);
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
  hb.voiced = 0;
  hb.chunks = [];
  hb.rec = new MediaRecorder(live.stream);
  const chunks = hb.chunks;
  hb.rec.ondataavailable = (e) => chunks.push(e.data);
  hb.rec.start(250);
  prefetch(hb.index + 2, 1);
  grow();
  tick();
}

function grow() {
  const id = hb.session.id;
  if (hb.growing || hb.session.plan.length - hb.index - 1 > AHEAD) return;
  hb.growing = true;
  api(`/api/habits/${id}/plan`, {
    method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ upto: hb.index + 1 + 2 * AHEAD }),
  }).then((s) => { if (hb.session && s.id === hb.session.id) adopt(s); })
    .catch(() => {})  // the plan still has lines; the next line asks again
    .finally(() => { if (hb.session && hb.session.id === id) hb.growing = false; });
}

// Takes a state from the server: the evidence if it is newer, the plan if it is longer
// (answers can arrive out of order; a plan only ever grows).
function adopt(s) {
  const plan = s.plan.length >= hb.session.plan.length ? s.plan : hb.session.plan;
  if (s.lines.length >= hb.session.lines.length) hb.session = s;
  hb.session.plan = plan;
  const next = plan[hb.index + 1];
  if (hb.reading && next) $("hb-next").textContent = next.text;
}

// Moves on to the next line, and sends the one just read (if it was read: a line with
// hardly any voice was skipped). The old line records a moment longer, as the tap may come
// while its last word still sounds.
function advance() {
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
  }, 400);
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
    if (s.id === hb.session.id) adopt(s);
  } catch (e) {
    showError($("hb-status"), e.message, e.code);
  } finally {
    hb.pending--;
    renderHabits();
    tick();
    maybeDiagnose();
  }
}

function hbFrames(frames, error) {
  if (!frames) { if (hb.reading) { showError($("hb-status"), error); hbStop(); } return; }
  for (const f of frames) if (f.f0 !== null) hb.voiced += 0.02;
}

$("hb-advance").addEventListener("click", () => { if (hb.reading) advance(); });
document.addEventListener("keydown", (e) => {
  if ($("habits").hidden || !hb.reading || e.repeat) return;
  if (e.key === "Enter" || e.key === " ") { e.preventDefault(); advance(); }
});
$("hb-stop").addEventListener("click", () => hbStop());

function hbStop() {
  if (!hb.reading) return;
  hb.reading = false;
  if (hb.rec) advance();
  clearInterval(hb.timer);
  setTimeout(stopLive, 500);  // after the last line's recorder has stopped
  $("hb-reader").hidden = true;
  $("hb-footer").hidden = true;
  $("hb-intro").hidden = false;
  $("hb-start").textContent = "● Start a new session";
  renderHabits();
  setTimeout(maybeDiagnose, 1500);  // once the last line is on its way
}

// Stops reading once the session is done (every habit decided, or its last line read), and
// shows how far it is.
function tick() {
  if (!hb.session) return;
  if (hb.reading && hb.session.finished) return hbStop();
  renderFooter();
}

// At the bottom of the screen while reading: how far, a word of encouragement, and only the
// count of what was found so far (the habits themselves are shown at the end).
function renderFooter() {
  const s = hb.session, pct = s.progress;
  const count = (state) => s.habits.filter((h) => h.state === state).length;
  const n = (k, one, many) => `${k} ${k === 1 ? one : many}`;
  const cheer = pct < 10 ? "Good start: keep reading" : pct < 45 ? "Keep going" : pct < 60 ? "Halfway there"
    : pct < 85 ? "Keep going, you're doing great" : pct < 100 ? "Almost done" : "Done";
  const queue = hb.pending ? ` · analysing ${n(hb.pending, "line", "lines")}…` : "";
  $("hb-footer").innerHTML = `<div class="hb-bar" role="progressbar" aria-valuemin="0" aria-valuemax="100" aria-valuenow="${pct}"><i style="width:${Math.max(2, pct)}%"></i></div>
    <p class="small"><b>${cheer} · ${pct}%</b><span class="muted">${n(count("found"), "accented speech habit", "accented speech habits")} found · ${n(count("occasional"), "occasional mistake", "occasional mistakes")}${queue}</span></p>`;
}

// ---------- the accent score, and which habits move it ----------

const analysed = () => hb.session ? hb.session.lines.filter((l) => !l.error).length : 0;

// After reading (and once every line is analysed): score the session and measure each habit's
// cost on the score. Again only if more lines were analysed since.
function maybeDiagnose() {
  if (!hb.session || hb.reading || hb.pending || hb.diagnosing || analysed() < MIN_DIAGNOSIS) return;
  const latest = hb.session.lines.filter((l) => !l.error).slice(-20).map((l) => l.index).join();
  if (hb.diagnosis && hb.diagnosis.lines.join() === latest) return;
  diagnose();
}

async function diagnose() {
  const id = hb.session.id;
  hb.diagnosing = true; hb.diagnosisError = "";
  renderDiagnosis();
  try {
    const d = await api(`/api/habits/${id}/diagnosis`, { method: "POST" });
    if (hb.session?.id === id) hb.diagnosis = d;
  } catch (e) {
    if (hb.session?.id === id) hb.diagnosisError = e.message;
  } finally {
    hb.diagnosing = false;
    renderDiagnosis();
  }
}

function renderDiagnosis() {
  const box = $("hb-diagnosis"), d = hb.diagnosis;
  if (!hb.session) { box.innerHTML = ""; return; }
  if (hb.diagnosing) {
    box.innerHTML = `<div class="card"><h3>Accent score <span class="muted small">measuring…</span></h3></div>`;
    return;
  }
  if (hb.diagnosisError) {
    box.innerHTML = `<div class="card"><h3>Accent score</h3><p class="small">${esc(hb.diagnosisError)}</p><button class="secondary" id="hb-diag-again">Try again</button></div>`;
    $("hb-diag-again").addEventListener("click", diagnose);
    return;
  }
  if (!d) { box.innerHTML = ""; return; }
  palette();
  let h = `<div class="card score"><h3>Accent score: <span style="color:${C.you}">${d.score}</span><span class="muted small"> / 100 native</span></h3>
    ${gauge(d, null)}${accentsChart(d.accents, d.target)}`;  // score.js
  if (d.breakdown) h += gapChart(d.breakdown.gap) + fixesChart(d.breakdown.fix_points, false);
  const shown = d.effects.filter(clear);
  if (shown.length) {
    const most = Math.max(1, ...shown.map((e) => Math.abs(e.points)));
    h += `<h4 style="margin:14px 0 4px">Points gained by fixing</h4><ul class="hb-list">${shown.map((e) => effectRow(e, most)).join("")}</ul>`;
  }
  box.innerHTML = h + `</div>`;
  for (const b of box.querySelectorAll("[data-whole]")) b.addEventListener("click", () => playWhole(b));
}

function effectRow(e, most) {
  const w = Math.min(100, Math.abs(e.points) / most * 100);
  const plays = e.fixed_url
    ? `<span class="plays"><button class="y" data-whole="${esc(e.plain_url)}">▶ you</button><button class="r" data-whole="${esc(e.fixed_url)}">▶ fixed</button></span>` : "";
  return `<li><div class="hb-row"><span class="hb-gain">+${e.points}</span><b>${esc(e.habit.name)}</b></div>
    <span class="hb-p hb-wide"><i style="width:${w.toFixed(0)}%"></i></span>${plays}</li>`;
}

// A gain of a point or more: below that, one take's chance variation is bigger.
const clear = (e) => e.points >= 1;

async function playWhole(b) {
  const url = b.dataset.whole;
  try {
    const buf = await decode(url);
    playSpan(url, 0, buf.duration, b, "you");
  } catch (err) { showError($("hb-status"), "Couldn't play it: " + err.message); }
}

// The habits, once you stop reading: what was found, then what is left (not those cleared).
function renderHabits() {
  renderDiagnosis();
  const s = hb.session, box = $("hb-progress");
  if (!s || hb.reading) { box.innerHTML = ""; return; }
  const by = {};
  for (const h of s.habits) (by[h.state] ||= []).push(h);
  let h = "";
  for (const state of ["found", "occasional", "checking", "waiting", "unavailable"]) {
    const list = by[state];
    if (!list) continue;
    const open = ["found", "occasional", "checking"].includes(state) ? " open" : "";
    h += `<details class="hb-group"${open}><summary class="hb-state ${state}">${STATE_TEXT[state]} <span class="muted">(${list.length})</span></summary>
      <ul class="hb-list">${list.map((x) => habitRow(x, s)).join("")}</ul></details>`;
  }
  const lastError = [...s.lines].reverse().find((l) => l.error);
  if (lastError) h += `<p class="small muted">Line ${lastError.index + 1}: ${esc(lastError.error)}</p>`;
  box.innerHTML = h;
  for (const b of box.querySelectorAll("[data-ex]")) b.addEventListener("click", () => playExample(b));
  for (const b of box.querySelectorAll("[data-practise]")) b.addEventListener("click", () => practiseHabit(b.dataset.practise));
}

function habitRow(x, s) {
  // how sure the habit is yours: 0 (surely not) to 1 (surely)
  const meter = x.chances && x.state !== "unavailable"
    ? `<span class="hb-p"><i style="width:${(100 * x.p).toFixed(0)}%"></i></span><span class="small muted">${x.hits}/${x.chances}</span>` : "";
  const shows = ["found", "occasional", "checking"].includes(x.state);
  const examples = shows ? x.examples.map((e, k) => exampleChip(e, k, x.id, s)).join("") : "";
  return `<li><div class="hb-row"><b>${esc(x.name)}</b> <span class="chip-aspect">${esc(ASPECT_TEXT[x.aspect] || x.aspect)}</span>
    ${shows ? `<button class="link small" data-practise="${esc(x.id)}">Practise →</button>` : ""}</div>
    <div class="small muted">${esc(x.about)}</div>
    ${meter ? `<div class="hb-ev">${meter}</div>` : ""}
    ${examples ? `<div class="hb-ex">${examples}</div>` : ""}</li>`;
}

// The exercise for a habit: vowels and diphthongs in the vowel gym; the rest in the Words or
// Phrases drill, on the newest word or sentence where it showed.
function practiseHabit(id) {
  const x = hb.session.habits.find((h) => h.id === id);
  if (!x) return;
  if (x.kind === "vowel") { location.hash = "#/vowels"; return; }
  if (x.kind === "flat") { location.hash = "#/diphthongs"; return; }
  const example = x.examples[0]?.item;
  const kind = x.lines === "sentences" ? "phrases" : "words";
  if (example) practise(kind, example);  // live.js
  else location.hash = "#/" + kind;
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
