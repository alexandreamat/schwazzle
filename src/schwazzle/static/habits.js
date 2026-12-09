// Accentometer: you read line after line (random words, then a sentence, and so on)
// while the microphone streams; each line is sent for analysis as soon as you move on, and
// the server keeps the evidence for every habit. Shares the page's globals (index.html,
// live.js): $, api, esc, accent, startLive, stopLive, live, decode, playSpan, mergersSetting.

const hb = {
  session: null,  // the latest state from the server
  index: 0,  // the line being read
  rec: null, chunks: [],  // this line's recording
  voiced: 0,  // seconds of voice in this line
  pending: 0,  // lines sent, not analyzed yet
  growing: false,  // asking for more lines
  reading: false,
  timer: null,
  diagnosis: null, diagnosing: false, diagnosisError: "",  // the accent score and what moves it
  vowels: null, vowelsFor: "", vowelPick: null,  // every vowel read so far, the one shown
};
const MIN_DIAGNOSIS = 3;  // lines analyzed before the score is worth working out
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
  unavailable: "Needs the phone recognizer",
};
const ASPECT_TEXT = {
  sounds: "sounds", vowels: "vowels", voicing: "voicing", length: "length", stress: "word stress",
  rhythm: "rhythm", intonation: "intonation", phrasing: "phrasing",
};

function openHabits() {  // afresh each time: no old session
  showScreen("habits");
  hb.session = null;
  hb.vowels = null; hb.vowelsFor = ""; hb.vowelPick = null;
  $("hb-vowels").innerHTML = "";
  $("hb-start").textContent = "● Start reading";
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
  busy(btn, true);
  waiting($("hb-status"), "Starting…");
  try {
    hb.session = await api("/api/habits", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ voice: $("voice").value, mergers: mergersSetting(), confidence: Number($("hb-confidence").value) }),
    });
    hb.index = 0; hb.pending = 0; hb.growing = false;
    hb.diagnosis = null; hb.diagnosisError = "";
    prefetch(0, 3);
    // a line takes a while to read: nothing is shown for it until you tap Next
    await startLive({ onFrames: hbFrames, status: $("hb-status"), answer: [20, "Still listening. Tap Next line when you've read it."] });
    hb.reading = true;
    $("hb-intro").hidden = true;
    $("hb-reader").hidden = false;
    setStatus($("hb-status"), "");
    beginLine();
    hb.timer = setInterval(tick, 1000);
    renderHabits();
  } catch (e) {
    hb.session = null;
    showError($("hb-status"), e.message, e.code);
  } finally { busy(btn, false); }
});

// Prepare the native recordings of the coming lines, so their analysis needn't wait for them.
function prefetch(from, n) {
  for (const line of hb.session.plan.slice(from, from + n)) {
    api("/api/reference", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ text: line.text, voice: hb.session.voice }) }).catch(() => {});
  }
}

function beginLine() {
  const line = hb.session.plan[hb.index];
  $("hb-now").textContent = line.text;
  $("hb-now").classList.toggle("words", line.kind === "words");
  hb.voiced = 0;
  hb.chunks = [];
  shown();  // the new line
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
}

// Moves on to the next line, and sends the one just read (if it was read: a line with
// hardly any voice was skipped). The old line records a moment longer, as the tap may come
// while its last word still sounds.
function advance() {
  const rec = hb.rec, chunks = hb.chunks, index = hb.index;
  if (!rec) return;
  const words = hb.session.plan[index].text.split(/\s+/).length;
  const read = hb.voiced >= VOICE_PER_WORD * words / 2;
  if (!read) setStatus($("hb-status"), "I hardly heard that line, so it doesn't count. Read the next one a little louder or closer.");
  else setStatus($("hb-status"), "");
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

// Under the line being read: the count of what was found so far, big (the habits themselves
// are shown at the end), how far, and a word of encouragement.
function renderFooter() {
  const s = hb.session, pct = s.progress;
  const count = (state) => s.habits.filter((h) => h.state === state).length;
  const n = (k, one, many) => `${k} ${k === 1 ? one : many}`;
  const cheer = pct < 10 ? "Good start: keep reading" : pct < 45 ? "Keep going" : pct < 60 ? "Halfway there"
    : pct < 85 ? "Keep going, you're doing great" : pct < 100 ? "Almost done" : "Done";
  const queue = hb.pending ? `analyzing ${n(hb.pending, "line", "lines")}…` : "";
  const stat = (state, one, many) => { const k = count(state); return `<span class="${state}"><b>${k}</b>${k === 1 ? one : many}</span>`; };
  $("hb-footer").innerHTML = `<div class="hb-stats">${stat("found", "accented speech habit", "accented speech habits")}${stat("occasional", "occasional mistake", "occasional mistakes")}</div>
    <div class="hb-bar" role="progressbar" aria-valuemin="0" aria-valuemax="100" aria-valuenow="${pct}"><i style="width:${Math.max(2, pct)}%"></i></div>
    <div class="hb-cheer"><span>${cheer}</span><b>${pct}%</b></div>${queue ? `<p class="hb-queue small muted">${queue}</p>` : ""}`;
}

// ---------- the accent score, and what each habit costs on it ----------

const analyzed = () => hb.session ? hb.session.lines.filter((l) => !l.error).length : 0;

// After reading (and once every line is analyzed): score the session and measure each habit's
// cost on the score. Again only if more lines were analyzed since.
function maybeDiagnose() {
  if (!hb.session || hb.reading || hb.pending || hb.diagnosing || analyzed() < MIN_DIAGNOSIS) return;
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
    renderHabits();
  }
}

function renderDiagnosis() {
  const box = $("hb-diagnosis"), d = hb.diagnosis;
  if (!hb.session) { box.innerHTML = ""; return; }
  if (hb.diagnosing) {
    box.innerHTML = `<div class="card"><h3>Accent score <span class="muted small spin">measuring…</span></h3></div>`;
    return;
  }
  if (hb.diagnosisError) {
    box.innerHTML = `<div class="card"><h3>Accent score</h3><p class="small">${esc(hb.diagnosisError)}</p><button class="secondary" id="hb-diag-again">Try again</button></div>`;
    $("hb-diag-again").addEventListener("click", diagnose);
    return;
  }
  if (!d) { box.innerHTML = ""; return; }
  palette();
  const costs = d.effects.some((e) => e.points >= 1) ? `<p class="small muted">Each habit below shows the points it costs you.</p>` : "";
  box.innerHTML = `<div class="card score"><h3>Accent score: <span style="color:${C.you}">${d.score}</span><span class="muted small"> / 100 native</span></h3>
    ${gauge(d, null)}${accentsChart(d.accents, d.target)}${costs}</div>`;  // score.js
}

// ---------- your vowels: every one read so far, on the vowel chart ----------

// Asked again whenever more lines were analyzed (after reading, as the score is).
function loadVowels() {
  const s = hb.session, box = $("hb-vowels");
  if (!s || hb.reading) { box.innerHTML = ""; return; }
  const key = s.id + ":" + analyzed();
  if (!analyzed() || hb.vowelsFor === key) return;
  hb.vowelsFor = key;
  if (!hb.vowels) box.innerHTML = `<div class="card"><h3>Your vowels <span class="muted small spin">placing them…</span></h3></div>`;
  api(`/api/habits/${s.id}/vowels`)
    .then((v) => { if (hb.session?.id === s.id) { hb.vowels = v; drawVowelCloud(); } })
    .catch((e) => {
      if (hb.session?.id !== s.id) return;
      hb.vowelsFor = "";
      box.innerHTML = `<div class="card"><h3>Your vowels</h3><p class="small">${esc(e.message)}</p></div>`;
    });
}

// The average place of some vowels: of its middle, or of a diphthong's onset and offset (over
// those measured with both).
function meanOf(tokens) {
  const size = Math.max(...tokens.map((t) => t.points.length)), pts = tokens.map((t) => t.points).filter((p) => p.length === size);
  return pts[0].map((_, i) => [0, 1].map((k) => pts.reduce((t, p) => t + p[i][k], 0) / pts.length));
}

// Every stressed vowel you read, next to the native voice reading the same lines: all of
// them by the vowel they should be, or one vowel with both clouds' ovals. Tap a dot to hear
// its word.
function drawVowelCloud() {
  const box = $("hb-vowels"), v = hb.vowels;
  if (!v || !hb.session || hb.reading) { box.innerHTML = ""; return; }
  if (!v.tokens.length) {
    box.innerHTML = `<div class="card"><h3>Your vowels</h3><p class="small muted">No vowel could be measured in the lines read so far.</p></div>`;
    return;
  }
  palette();
  const order = [...new Set(Object.values(accent.phones).filter((p) => p.vowel).map((p) => p.ipa))];
  const info = (ipa) => Object.values(accent.phones).find((p) => p.ipa === ipa);
  const of = (list, ipa) => list.filter((t) => t.ipa === ipa);
  const said = order.filter((ipa) => of(v.tokens, ipa).length);
  const pick = said.includes(hb.vowelPick) ? hb.vowelPick : null;
  const W = Math.min(width(box) - 32, 620), H = Math.round(W * 0.8);
  const padL = 34, padB = 30, padT = 10, padR = 10, L = 2.6;
  const X = (z) => padL + (L - Math.max(-L, Math.min(L, z))) / (2 * L) * (W - padL - padR);
  const Y = (z) => padT + (Math.max(-L, Math.min(L, z)) + L) / (2 * L) * (H - padT - padB);
  const at = ([f1, f2]) => `${X(f2).toFixed(1)},${Y(f1).toFixed(1)}`;
  const halo = `paint-order:stroke;stroke:${C.bg};stroke-width:4px;stroke-linejoin:round`;
  const oval = (o, col) => {
    const pts = Array.from({ length: 48 }, (_, i) => {
      const t = (i / 48) * 2 * Math.PI, [a, b] = o.axes;
      return at([o.center[0] + Math.cos(t) * a[0] + Math.sin(t) * b[0], o.center[1] + Math.cos(t) * a[1] + Math.sin(t) * b[1]]);
    });
    return `<polygon points="${pts.join(" ")}" fill="${col}" fill-opacity=".12" stroke="${col}" stroke-width="2"/>`;
  };
  let s = `<rect x="${padL}" y="${padT}" width="${W - padL - padR}" height="${H - padT - padB}" fill="${C.bg}" stroke="${C.line}"/>
    ${vowelArea(L, padL, padT, W - padL - padR, H - padT - padB, 0.3)}
    <text x="${(padL + W - padR) / 2}" y="${H - 8}" text-anchor="middle" class="muted-t">F2 — front ← → back</text>
    <text x="12" y="${(padT + H - padB) / 2}" text-anchor="middle" class="muted-t" transform="rotate(-90 12 ${(padT + H - padB) / 2})">F1 — close ↑ ↓ open</text>`;
  const shown = [];  // the dots that can be tapped: [x, y, token, who]
  let off = 0;  // vowels off the chart (most likely a misread formant), left out
  const dot = (t, who, r, fill, opacity) => {
    if (t.points.some(([f1, f2]) => Math.abs(f1) > L || Math.abs(f2) > L)) { off++; return ""; }
    const p = t.points.at(-1);
    shown.push([X(p[1]), Y(p[0]), t, who]);
    const path = t.points.length > 1 ? `<polyline points="${t.points.map(at).join(" ")}" fill="none" stroke="${fill}" stroke-width="1.5" opacity="${opacity}"/>` : "";
    return `${path}<circle cx="${X(p[1]).toFixed(1)}" cy="${Y(p[0]).toFixed(1)}" r="${r}" fill="${fill}" fill-opacity="${opacity}" stroke="${C.bg}" stroke-width="1"/>`;
  };
  const label = (pts, text, col, size, weight) => `<text x="${X(pts[1]).toFixed(1)}" y="${(Y(pts[0]) + size / 3).toFixed(1)}" text-anchor="middle" class="ipa-t" style="font-size:${size}px;font-weight:${weight};fill:${col};${halo}">${esc(text)}</text>`;
  if (!pick) {
    // each vowel (not the diphthongs: they have no one place): your vowels as dots in the
    // color of the vowel they should be, a line from the native average to yours
    const mono = said.filter((ipa) => !info(ipa)?.offglide);
    for (const ipa of mono) {
      const native = of(v.native, ipa), mean = native.length ? meanOf(native)[0] : null;
      const col = vowelColor(mean || meanOf(of(v.tokens, ipa))[0]);
      for (const t of of(v.tokens, ipa)) s += dot(t, "you", 3.5, col, 0.85);
    }
    for (const ipa of mono) {
      const mine = meanOf(of(v.tokens, ipa))[0], native = of(v.native, ipa);
      if (native.length) {
        const m = meanOf(native)[0];
        s += `<line x1="${X(m[1])}" y1="${Y(m[0])}" x2="${X(mine[1])}" y2="${Y(mine[0])}" stroke="${C.fg}" stroke-width="1.5" opacity=".6"/>`;
        s += label(m, ipa, C.ref, 15, 600);
      }
      s += label(mine, ipa, C.you, 18, 800);
    }
  } else {
    // one vowel: both clouds, each with its oval; the other vowels' averages faint
    for (const ipa of said) {
      if (ipa !== pick && !info(ipa)?.offglide) s += `<g opacity=".35">${label(meanOf(of(v.tokens, ipa))[0], ipa, C.fg, 13, 500)}</g>`;
    }
    for (const o of v.native_ovals[pick] || []) s += oval(o, C.ref);
    for (const o of v.yours_ovals[pick] || []) s += oval(o, C.you);
    for (const t of of(v.native, pick)) s += dot(t, "ref", 3.5, C.ref, 0.6);
    for (const t of of(v.tokens, pick)) s += dot(t, "you", 4.5, C.you, 0.85);
    const parts = (list) => list.length ? meanOf(list) : [];
    parts(of(v.native, pick)).forEach((m, i, all) => { s += label(m, all.length > 1 ? (i ? "end" : "start") : pick, C.ref, 15, 700); });
    parts(of(v.tokens, pick)).forEach((m, i, all) => { s += label(m, all.length > 1 ? (i ? "end" : "start") : pick, C.you, 17, 800); });
  }
  const n = v.tokens.length, chip = (ipa, text, count) => `<button class="chip" data-v="${esc(ipa)}" aria-pressed="${pick === (ipa || null)}">${text}${count ? ` <span class="muted">${count}</span>` : ""}</button>`;
  const about = pick
    ? `Ovals: where most of each cloud falls. Principal component analysis finds the direction the dots spread most and the one across it; each half-axis is ${v.spread} standard deviations of the dots along it, which holds about 86% of them.${info(pick)?.offglide ? " Each line runs from where the vowel starts to its dot, where it ends." : ""}`
    : "Your vowels as dots, in the color of the vowel each should be; each symbol at the average, joined to the native voice's average on the same lines. Diphthongs: pick one above.";
  box.innerHTML = `<div class="card"><h3>Your vowels</h3>
    <p class="small muted">Every stressed vowel you read (${n}), next to the native voice reading the same lines. Tap a dot to hear its word.</p>
    <div class="chips">${chip("", "All vowels")}${said.map((ipa) => chip(ipa, `<span class="ipa">${esc(ipa)}</span> ${esc(info(ipa)?.example || "")}`, of(v.tokens, ipa).length)).join("")}</div>
    <div class="legend"><span><i style="background:${C.ref}"></i>native speaker</span><span><i style="background:${C.you}"></i>you</span></div>
    <svg width="${W}" height="${H}" viewBox="0 0 ${W} ${H}" style="touch-action:manipulation">${s}</svg>
    <p class="small muted">${about}${off ? ` ${off} ${off === 1 ? "vowel lies" : "vowels lie"} off the chart, most likely a misread formant.` : ""}</p><p class="status small" id="hb-vowel-status"></p></div>`;
  for (const b of box.querySelectorAll("[data-v]")) b.addEventListener("click", () => { hb.vowelPick = b.dataset.v || null; drawVowelCloud(); });
  const svg = box.querySelector("svg");
  svg.addEventListener("click", async (e) => {
    const r = svg.getBoundingClientRect(), x = e.clientX - r.left, y = e.clientY - r.top;
    const near = shown.map((d) => [Math.hypot(d[0] - x, d[1] - y), d]).sort((a, b) => a[0] - b[0])[0];
    const status = $("hb-vowel-status");
    if (!near || near[0] > 24) return setStatus(status, "Tap a dot to hear its word.");
    const [, , t, who] = near[1], line = hb.session.lines.find((l) => l.index === t.line);
    const url = line?.[who === "ref" ? "ref_audio_url" : "you_audio_url"];
    if (!url) return setStatus(status, "That line's recording isn't stored any more.");
    setStatus(status, `${who === "ref" ? "Native speaker" : "You"}: “${t.word.toLowerCase()}” (/${t.ipa}/), line ${t.line + 1}`);
    try { await decode(url); playSpan(url, t.start, t.end); } catch (err) { setStatus(status, err.message); }
  });
}

// The points a habit costs on the accent score (1 or more: below that, one take's chance
// variation is bigger), or null.
function cost(id) {
  const e = hb.diagnosis?.effects.find((x) => x.habit.id === id);
  return e && e.points >= 1 ? e.points : null;
}

// The habits, once you stop reading: what was found, then what is left (not those cleared).
function renderHabits() {
  renderDiagnosis();
  loadVowels();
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
  for (const b of box.querySelectorAll("[data-practice]")) b.addEventListener("click", () => practiceHabit(b.dataset.practice));
}

function habitRow(x, s) {
  // how sure the habit is yours: 0 (surely not) to 1 (surely)
  const meter = x.chances && x.state !== "unavailable"
    ? `<span class="hb-p"><i style="width:${(100 * x.p).toFixed(0)}%"></i></span><span class="small muted">${x.hits}/${x.chances}</span>` : "";
  const shows = ["found", "occasional", "checking"].includes(x.state), points = shows ? cost(x.id) : null;
  const examples = shows ? x.examples.map((e, k) => exampleChip(e, k, x.id, s)).join("") : "";
  return `<li><div class="hb-row"><b>${esc(x.name)}</b>${points ? ` <span class="hb-cost">−${points} ${points === 1 ? "point" : "points"}</span>` : ""} <span class="chip-aspect">${esc(ASPECT_TEXT[x.aspect] || x.aspect)}</span>
    ${shows ? `<button class="link small" data-practice="${esc(x.id)}">Practice →</button>` : ""}</div>
    <div class="small muted">${esc(x.about)}</div>
    ${meter ? `<div class="hb-ev">${meter}</div>` : ""}
    ${examples ? `<div class="hb-ex">${examples}</div>` : ""}</li>`;
}

// The exercise for a habit: vowels and diphthongs in the vowel gym; the rest in the Words or
// Phrases drill, on the newest word or sentence where it showed.
function practiceHabit(id) {
  const x = hb.session.habits.find((h) => h.id === id);
  if (!x) return;
  if (x.kind === "vowel") { location.hash = "#/vowels"; return; }
  if (x.kind === "flat") { location.hash = "#/diphthongs"; return; }
  const example = x.examples[0]?.item;
  const kind = x.lines === "sentences" ? "phrases" : "words";
  if (example) practice(kind, example);  // live.js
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
  busy(b, true);
  try {
    await decode(url);
    busy(b, false);
    playSpan(url, t0 - 0.15, t1 + 0.15, b, who);
  } catch (err) { busy(b, false); showError($("hb-status"), "Couldn't play it: " + err.message); }
}
