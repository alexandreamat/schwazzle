// The practice screens: home, live vowels and diphthongs, word and phrase drills (the
// habits session is in habits.js).
// Shares the page's globals (index.html): $, api, accent, items, result, buffers, decode,
// playSpan, renderers. All measuring is done by the server; this only streams the microphone
// and draws what comes back.

const SCREENS = ["home", "gym", "drill", "check", "habits"];
const profileKey = () => "schwazzle.profile." + accent.code;
// your calibration's vowels and recording, to show on the chart before any live try
const calibKey = () => "schwazzle.calibration.v2." + accent.code;  // v2: measured as live tries are
const myCalibration = () => JSON.parse(localStorage.getItem(calibKey()) || "null");

function showScreen(id) {
  if (id !== "habits") hbLeave();  // habits.js
  for (const s of SCREENS) $(s).hidden = s !== id;
  stopLive();
  stopSpan();
  window.scrollTo(0, 0);
}

function route() {
  const h = location.hash.replace(/^#\/?/, "");
  if (h === "vowels" || h === "diphthongs") openGym(h);
  else if (h === "words" || h === "phrases") openDrill(h);
  else if (h === "habits") openHabits();  // habits.js
  else if (h === "check") {
    showScreen("check");
    result = checkResult;
    go(step === 3 && !checkResult ? 1 : step);
  } else {
    showScreen("home");
    historyChart($("home-history"));  // score.js
  }
}
window.addEventListener("hashchange", route);

function initLive() {
  fillDrillItems();
  $("recalibrate").addEventListener("click", () => {
    localStorage.removeItem(profileKey());
    localStorage.removeItem(calibKey());
    document.querySelector(".settings").open = false;
    location.hash = "#/vowels";
    route();
  });
  route();
}

function redrawLive() {
  if (!$("gym").hidden && gym.setup) drawGym();
  if (!$("drill").hidden && drill.result) renderDrill();
  if (!$("drill").hidden) drawWordVowels();
}

function voiceChanged() {
  setups = {};
  if (!$("gym").hidden) openGym(gym.kind);
  if (!$("drill").hidden) drillText(drill.text, true);
}

// ---------- microphone: one stream for live analysis and the recording ----------

let live = null;  // { stream, ws, node, recorder, chunks }

// Opens the microphone, streams it to the server (16-bit samples, about 16 kHz) and calls
// onFrames with each batch of measured frames. With record, also keeps a recording.
async function startLive({ onFrames, record = false, profile = null, hello = {} }) {
  stopLive();
  // Safari only starts audio from a tap: create and resume it now, before any await
  audioCtx ||= new (window.AudioContext || window.webkitAudioContext)();
  const resumed = audioCtx.resume();
  const stream = await openMic({ audio: { echoCancellation: false, noiseSuppression: false, autoGainControl: false } });
  try {
    await resumed;
    return await streamMic(stream, { onFrames, record, profile, hello });
  } catch (e) {
    stream.getTracks().forEach((t) => t.stop());
    stopLive();
    throw e;
  }
}

let tapModule = null;  // the audio worklet is registered once per page

async function streamMic(stream, { onFrames, record, profile, hello }) {
  const factor = Math.max(1, Math.floor(audioCtx.sampleRate / 16000)), rate = audioCtx.sampleRate / factor;
  const proto = location.protocol === "https:" ? "wss" : "ws";
  const ws = new WebSocket(`${proto}://${location.host}/api/live`);
  const me = { stream, ws, node: null, recorder: null, chunks: [], queue: [], pending: new Float32Array(0) };
  live = me;
  ws.onopen = () => {
    ws.send(JSON.stringify({ ...hello, rate, profile }));
    for (const b of me.queue) ws.send(b);
    me.queue = [];
  };
  ws.onmessage = (e) => { if (live === me) { const d = JSON.parse(e.data); onFrames(d.frames, null, d.vowels || []); } };
  ws.onclose = (e) => { if (live === me) onFrames(null, e.code === 1003 ? e.reason : "The connection to the server closed."); };

  const send = (x) => {
    // average `factor` samples into one (a crude low-pass), then 16-bit
    const n = Math.floor(x.length / factor), out = new Int16Array(n);
    for (let i = 0; i < n; i++) {
      let v = 0;
      for (let k = 0; k < factor; k++) v += x[i * factor + k];
      out[i] = Math.max(-32768, Math.min(32767, Math.round(v / factor * 32767)));
    }
    if (ws.readyState === 1) ws.send(out.buffer); else if (ws.readyState === 0) me.queue.push(out.buffer);
  };
  const take = (block) => {  // collect about 50 ms before sending
    const all = new Float32Array(me.pending.length + block.length);
    all.set(me.pending); all.set(block, me.pending.length);
    const chunk = factor * Math.round(0.05 * rate);
    if (all.length >= chunk) { send(all); me.pending = new Float32Array(0); } else me.pending = all;
  };
  const src = audioCtx.createMediaStreamSource(stream), sink = audioCtx.createGain();
  sink.gain.value = 0;
  if (audioCtx.audioWorklet) {
    const code = "class Tap extends AudioWorkletProcessor { process(i) { if (i[0][0]) this.port.postMessage(i[0][0].slice(0)); return true; } } registerProcessor('tap', Tap);";
    tapModule ||= audioCtx.audioWorklet.addModule(URL.createObjectURL(new Blob([code], { type: "text/javascript" })))
      .catch((e) => { tapModule = null; throw e; });
    await tapModule;
    me.node = new AudioWorkletNode(audioCtx, "tap");
    me.node.port.onmessage = (e) => take(e.data);
  } else {
    me.node = audioCtx.createScriptProcessor(2048, 1, 1);
    me.node.onaudioprocess = (e) => take(new Float32Array(e.inputBuffer.getChannelData(0)));
  }
  src.connect(me.node).connect(sink).connect(audioCtx.destination);
  me.src = src;
  if (record) {
    me.recorder = new MediaRecorder(stream);
    me.recorder.ondataavailable = (e) => me.chunks.push(e.data);
    me.recorder.start(250);
  }
  return me;
}

// Stops the microphone; resolves to the recording (if one was kept) as { blob, name }.
function stopLive() {
  const me = live;
  live = null;
  if (!me) return Promise.resolve(null);
  try { me.src?.disconnect(); me.node?.disconnect(); } catch { /* already */ }
  try { me.ws.close(); } catch { /* already */ }
  const done = new Promise((resolve) => {
    if (!me.recorder || me.recorder.state === "inactive") return resolve(null);
    me.recorder.onstop = () => {
      const type = me.recorder.mimeType || "audio/webm";
      const ext = type.includes("mp4") ? ".m4a" : type.includes("ogg") ? ".ogg" : ".webm";
      resolve({ blob: new Blob(me.chunks, { type }), name: "recording" + ext });
    };
    me.recorder.stop();
  });
  return done.finally(() => me.stream.getTracks().forEach((t) => t.stop()));
}

// A plain recording (no live analysis), for calibration.
async function recordOnly(button, status, onDone) {
  if (live) {
    busy(button, true);
    const take = await stopLive();
    if (take) await onDone(take);
    busy(button, false, "● Record");
    return;
  }
  try {
    await startLive({ onFrames: () => {}, record: true });
    setStatus(status, "");
    button.textContent = "■ Stop"; button.classList.add("recording");
  } catch (e) { showError(status, e.message); }
}

// A record button while its take is processed: disabled, saying so.
function busy(button, on, label) {
  button.classList.remove("recording");
  button.disabled = on;
  button.textContent = on ? "Processing…" : label;
}

// ---------- live vowels and diphthongs ----------

let setups = {};  // voice -> live setup from the server
const gym = { kind: "vowels", setup: null, target: 0, stroke: [], last: null, scale: null };

async function getSetup() {
  const voice = $("voice").value;
  setups[voice] ||= api(`/api/live/setup?voice=${encodeURIComponent(voice)}`).catch((e) => { delete setups[voice]; throw e; });
  return setups[voice];
}

async function openGym(kind) {
  showScreen("gym");
  gym.kind = kind;
  gym.stroke = []; gym.last = null; gym.vowel = null;
  const diph = kind === "diphthongs";
  $("gym-title").textContent = diph ? "Diphthongs" : "Vowels";
  $("gym-about").textContent = diph
    ? "A diphthong moves from one vowel quality to another within one syllable, ending in a glide (j or w). The blue arrow is the native speaker's movement on the vowel chart, from one circle to the other; your calibration's is drawn in orange. Press Speak now, say the word or the vowel alone, and your voice draws its own path."
    : "The vowel chart: F1 (how open the vowel is) downward, F2 (how front) to the left, both fitted to each speaker's vowel space. The blue circle is where the native speaker's vowel sits. Your first try, from the calibration, is drawn in orange. Press Speak now, say the word or hold the vowel, and steer your dot into the circle.";
  setStatus($("gym-error"), "");
  const profile = JSON.parse(localStorage.getItem(profileKey()) || "null");
  $("calib").hidden = !!profile;
  $("gym-main").hidden = true;
  try {
    setStatus($("gym-error"), "Preparing the native speaker's vowels (up to a minute the first time)…");
    gym.setup = await getSetup();
    await decode(gym.setup.audio_url);
    setStatus($("gym-error"), "");
  } catch (e) { return showError($("gym-error"), e.message); }
  $("calib-words").textContent = gym.setup.calibration;
  if (!profile) return;
  $("gym-main").hidden = false;
  const list = targetsOfKind();
  gym.target = Math.min(gym.target, list.length - 1);
  $("gym-targets").innerHTML = list.map((t, i) => {
    const v = verdict(t, mine(t));
    const mark = v === null ? "" : `<span title="your calibration: ${v ? "in" : "outside"} the circle" style="color:${v ? "#1a7f37" : C.you}">${v ? " ✓" : " ✗"}</span>`;
    return `<button class="chip" data-t="${i}" aria-pressed="${i === gym.target}"><span class="ipa">/${esc(t.ipa)}/</span> ${esc(t.example)}${mark}</button>`;
  }).join("");
  for (const b of $("gym-targets").querySelectorAll("[data-t]")) {
    b.addEventListener("click", () => { gym.target = Number(b.dataset.t); openGymTargets(); drawGym(); });
  }
  openGymTargets();
  drawGym();
}

// A new target: your calibration's take on it is your first try, until you speak.
function openGymTargets() {
  for (const b of $("gym-targets").querySelectorAll("[data-t]")) b.setAttribute("aria-pressed", Number(b.dataset.t) === gym.target);
  const t = targetsOfKind()[gym.target], m = t && mine(t);
  gym.stroke = [];
  gym.last = m ? m.points.map((z) => ({ z })) : null;
  gym.vowel = m ? m.points : null;  // the part of the last try that was judged
  gym.ended = null;
  showGymMode();
  if (live?.ws?.readyState === 1) live.ws.send(JSON.stringify({ expect: gymExpect() }));
  gym.lastFromCalibration = !!m;
  $("gym-mine").hidden = !m;
  setStatus($("gym-status"), "");
  if (m) {
    const v = verdict(t, m), el = $("gym-status");
    el.className = v ? "ontarget" : "";
    el.textContent = `Your “${m.example}” from the calibration: ${v ? "✓ in the circle." : "outside the circle."} Press Speak now and ${v ? "try to keep it there" : "steer it in"}.`;
  } else if (t) {
    setStatus($("gym-status"), `Press Speak now and say “${t.example}”.`);
    if (!myCalibration()) {
      $("gym-status").insertAdjacentHTML("beforeend", ` <button class="link" type="button" style="padding:0">Redo the calibration</button> <span class="muted small">to see your own vowels here.</span>`);
      $("gym-status").querySelector("button").addEventListener("click", () => $("recalibrate").click());
    }
  }
}

// The same vowel in your calibration recording, if it had it.
function mine(t) { return myCalibration()?.vowels.find((v) => v.ipa === t.ipa) || null; }

// In the circle? A diphthong must start and end in its circles. null: nothing to judge.
function verdict(t, m) {
  return m && gym.setup ? judge(t, m.points).ok : null;
}

// A vowel (its F1, F2 z-scores frame by frame) against a target. A monophthong: is its middle
// (the median) in the circle, and how much of it is. A diphthong: does it start in the start
// circle and end in the end one (within its first and last quarter).
function judge(t, pts) {
  const tol = gym.setup.tolerance;
  if (t.points.length > 1 && pts.length > 1) {
    const n = Math.max(1, Math.round(pts.length / 4));
    const start = pts.slice(0, n).some((z) => near(z, t.points[0], tol));
    const end = pts.slice(-n).some((z) => near(z, t.points.at(-1), tol));
    return { ok: start && end, start, end };
  }
  const med = [0, 1].map((k) => { const v = pts.map((z) => z[k]).sort((a, b) => a - b); return v[Math.floor(v.length / 2)]; });
  const share = pts.filter((z) => t.points.some((q) => near(z, q, tol))).length / pts.length;
  return { ok: t.points.some((q) => near(med, q, tol)), share, middle: med };
}

function targetsOfKind() { return gym.setup.targets.filter((t) => t.diphthong === (gym.kind === "diphthongs")); }

$("calib-rec").addEventListener("click", () => recordOnly($("calib-rec"), $("calib-status"), async (take) => {
  const form = new FormData();
  form.append("audio", take.blob, take.name);
  form.append("voice", $("voice").value);
  try {
    const c = await api("/api/live/calibrate", { method: "POST", body: form });
    localStorage.setItem(profileKey(), JSON.stringify(c.profile));
    localStorage.setItem(calibKey(), JSON.stringify({ vowels: c.vowels, audio_url: c.audio_url }));
    setStatus($("calib-status"), "");
    openGym(gym.kind);
  } catch (e) { showError($("calib-status"), e.message); }
}));

$("gym-mine").addEventListener("click", async () => {
  const t = targetsOfKind()[gym.target], m = t && mine(t), url = myCalibration()?.audio_url;
  if (!m || !url) return;
  try { await decode(url); } catch { return showError($("gym-status"), "Your calibration recording is gone; redo the calibration (Settings)."); }
  playSpan(url, m.start - 0.03, m.end + 0.03, $("gym-mine"), "you");
});

$("gym-hear").addEventListener("click", () => {
  const t = targetsOfKind()[gym.target];
  if (t) playSpan(gym.setup.audio_url, t.start - 0.03, t.end + 0.03, $("gym-hear"), "ref");
});

$("gym-live").addEventListener("click", async () => {
  if (live) { stopLive(); gym.listening = false; gymLiveButton(false); return drawTrace(); }
  setStatus($("gym-status"), "");
  $("gym-live").disabled = true;
  try {
    await startLive({ profile: JSON.parse(localStorage.getItem(profileKey())), onFrames: gymFrames, hello: { voice: $("voice").value, expect: gymExpect() } });
    gym.listening = true;
    gymLiveButton(true);
  } catch (e) { showError($("gym-status"), e.message); }
  $("gym-live").disabled = false;
  drawTrace();
});

function gymLiveButton(on) {
  $("gym-live").textContent = on ? "■ Stop" : "● Speak now";
  $("gym-live").classList.toggle("recording", on);
}

function drawGym() {
  palette();
  const box = $("gym-chart"), W = Math.min(width(box), 620), H = Math.round(W * 0.8);
  const padL = 34, padB = 30, padT = 10, padR = 10, L = 2.6;
  const X = (z) => padL + (L - Math.max(-L, Math.min(L, z))) / (2 * L) * (W - padL - padR);
  const Y = (z) => padT + (Math.max(-L, Math.min(L, z)) + L) / (2 * L) * (H - padT - padB);
  const unit = (W - padL - padR) / (2 * L), tol = gym.setup.tolerance * unit;
  gym.scale = { X, Y };
  let s = `<defs><marker id="gym-end" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="${C.ref}"/></marker></defs>
    <rect x="${padL}" y="${padT}" width="${W - padL - padR}" height="${H - padT - padB}" fill="${C.bg}" stroke="${C.line}"/>
    <text x="${(padL + W - padR) / 2}" y="${H - 8}" text-anchor="middle" class="muted-t">F2 — front ← → back</text>
    <text x="12" y="${(padT + H - padB) / 2}" text-anchor="middle" class="muted-t" transform="rotate(-90 12 ${(padT + H - padB) / 2})">F1 — close ↑ ↓ open</text>`;
  const t = targetsOfKind()[gym.target];
  // the native speaker's other monophthongs, faint, for orientation (a diphthong has no one
  // place, so none is drawn as a point; the chosen one's parts are labelled below)
  for (const o of gym.setup.targets) {
    if (o === t || o.diphthong) continue;
    const [f1, f2] = o.points[0];
    s += `<text x="${X(f2)}" y="${Y(f1) + 5}" text-anchor="middle" class="ipa-t muted-t" style="font-size:15px;opacity:.5">${esc(o.ipa)}</text>`;
  }
  if (t) {
    // the native speaker's target (blue): a circle of tolerance around each point; for a
    // diphthong, around where it starts and where it ends, with an arrow between
    t.points.forEach(([f1, f2], i) => {
      s += `<circle class="gym-target" data-i="${i}" cx="${X(f2)}" cy="${Y(f1)}" r="${tol}" fill="${C.ref}" fill-opacity=".12" stroke="${C.ref}" stroke-opacity=".6" stroke-width="1.5"/>`;
    });
    // a diphthong's arrow, from between its symbols' centres (stopping short of them); none
    // when it barely moves, as then the two circles nearly coincide
    let apart = false;
    if (t.points.length > 1) {
      const [[a1, a2], [b1, b2]] = t.points, x0 = X(a2), y0 = Y(a1), x1 = X(b2), y1 = Y(b1);
      const d = Math.hypot(x1 - x0, y1 - y0);
      apart = d > 44;
      if (apart) {
        const ux = (x1 - x0) / d, uy = (y1 - y0) / d;
        s += `<line x1="${x0 + ux * 16}" y1="${y0 + uy * 16}" x2="${x1 - ux * 18}" y2="${y1 - uy * 18}" stroke="${C.ref}" stroke-width="3" marker-end="url(#gym-end)"/>`;
      }
    }
    // the symbol in the centre of its circle; a diphthong's onset and offset each in theirs
    const labels = apart && t.parts?.length === t.points.length ? t.parts : [t.ipa];
    labels.forEach((label, i) => {
      const [f1, f2] = t.points[i];
      s += `<text x="${X(f2)}" y="${Y(f1) + 7}" text-anchor="middle" class="ipa-t" style="font-size:22px;font-weight:700;fill:${C.ref}">${esc(label)}</text>`;
    });
  }
  s += `<g id="gym-trace"></g><text id="gym-state" x="${padL + 10}" y="${padT + 22}" style="font-size:16px;font-weight:600"></text>`;
  gym.example = t?.example || "";
  box.innerHTML = `<div class="legend"><span><i style="background:${C.ref}"></i>native speaker</span><span><i style="background:${C.you}"></i>you, live</span><span><i style="background:${C.you};opacity:.5"></i><span id="gym-last-name"></span></span></div>
    <svg viewBox="0 0 ${W} ${H}" height="${H}" style="max-width:${W}px">${s}</svg>`;
  drawTrace();
}

// The live part only: your last try (faint) and the current one, ending in a dot.
function drawTrace() {
  const g = document.getElementById("gym-trace");
  if (!g || !gym.scale) return;
  const { X, Y } = gym.scale, pts = (stroke) => stroke.map((f) => `${X(f.z[1]).toFixed(1)},${Y(f.z[0]).toFixed(1)}`).join(" ");
  let s = "";
  if (gym.last?.length && !gym.lastFromCalibration && gym.last.length > 1) {
    // your whole last try, faint: consonants and glides included
    s += `<polyline points="${pts(gym.last)}" fill="none" stroke="${C.you}" stroke-width="2" opacity=".25" stroke-linejoin="round"/>`;
  }
  if (gym.vowel?.length) {
    // the part judged: the vowel, bold, ending in a hollow dot (a diphthong) or a hollow dot
    // at its middle (a monophthong)
    const t0 = targetsOfKind()[gym.target], v = gym.vowel, dip = t0?.points.length > 1;
    const at = dip || !t0 ? v.at(-1) : judge(t0, v).middle;
    const word = gym.lastFromCalibration ? mine(t0)?.example : null;
    if (v.length > 1) s += `<polyline points="${v.map((z) => `${X(z[1]).toFixed(1)},${Y(z[0]).toFixed(1)}`).join(" ")}" fill="none" stroke="${C.you}" stroke-width="4" opacity=".75" stroke-linejoin="round" stroke-linecap="round"/>`;
    s += `<circle cx="${X(at[1])}" cy="${Y(at[0])}" r="7" fill="${C.bg}" stroke="${C.you}" stroke-width="3"/>`;
    if (word) s += `<text x="${X(at[1]) + 11}" y="${Y(at[0]) + 4}" style="fill:${C.you};font-size:13px">“${esc(word)}”</text>`;
  }
  const t = targetsOfKind()[gym.target], tol = gym.setup.tolerance, now = gym.stroke.at(-1);
  // which target circle you're in now (a diphthong's start or end), highlighted
  const inside = now && t ? t.points.findIndex((p) => near(now.z, p, tol)) : -1;
  for (const c of document.querySelectorAll(".gym-target")) {
    const on = Number(c.dataset.i) === inside;
    c.setAttribute("fill-opacity", on ? ".35" : ".12");
    c.setAttribute("stroke-width", on ? "4" : "1.5");
  }
  if (gym.stroke.length) {
    s += `<polyline points="${pts(gym.stroke)}" fill="none" stroke="${C.you}" stroke-width="3" stroke-linejoin="round" stroke-linecap="round"/>`;
    s += `<circle cx="${X(now.z[1])}" cy="${Y(now.z[0])}" r="9" fill="${C.you}" stroke="${C.bg}" stroke-width="2"/>`;
  }
  g.innerHTML = s;
  const name = document.getElementById("gym-last-name");
  if (name) name.textContent = gym.lastFromCalibration ? "you, in your calibration" : "your last try";
  const state = document.getElementById("gym-state");
  if (state) {
    const [text, col] = now
      ? inside >= 0 ? ["✓ In", "#1a7f37"] : ["Outside the circle", C.you]
      : gym.listening ? [`Listening… say “${gym.example}”`, C.muted] : ["", C.muted];
    state.textContent = text;
    state.style.fill = col;
  }
}

const near = (z, p, tol) => Math.hypot(z[0] - p[0], z[1] - p[1]) <= tol;

function gymFrames(frames, error, vowels = []) {
  if (!frames) {
    stopLive(); gym.listening = false; gymLiveButton(false); drawTrace();
    return showError($("gym-status"), error || "The live analysis stopped.");
  }
  for (const f of frames) {
    if (f.z) { gym.stroke.push(f); gym.gap = 0; continue; }
    gym.gap = (gym.gap || 0) + 1;
    if (gym.stroke.length && gym.gap >= 6) {  // 0.12 s without a vowel: that try is over
      if (gym.stroke.length >= 3) gym.ended = gym.stroke;
      gym.stroke = [];
    }
  }
  // the server's verdict on where the vowel was (live.py, `nucleus`): that part is judged
  for (const v of vowels) {
    gym.last = gym.ended || gym.last;
    gym.vowel = v.points;
    gym.lastFromCalibration = false;
    summarise(targetsOfKind()[gym.target], v);
  }
  gym.stroke = gym.stroke.slice(-150);  // the last 3 s
  requestAnimationFrame(drawTrace);
}

// How a try's vowel is found: by sound (its steady middle, any sound) or by word (the
// recogniser places the target vowel in the word you say).
const gymModeKey = "schwazzle.gym-judge";
const gymMode = () => (gym.setup?.words && localStorage.getItem(gymModeKey) === "word" ? "word" : "sound");
const gymExpect = () => (gymMode() === "word" ? targetsOfKind()[gym.target]?.ipa || null : null);

function showGymMode() {
  $("gym-mode").hidden = !gym.setup?.words;
  for (const b of $("gym-mode").querySelectorAll("[data-mode]")) b.setAttribute("aria-pressed", b.dataset.mode === gymMode());
  const t = targetsOfKind()[gym.target];
  $("gym-mode-about").textContent = gymMode() === "word"
    ? `Say “${t?.example || "the word"}”: only its vowel is judged, and you see what was heard.`
    : "Any sound: its steady middle is judged. Good for trying vowels freely.";
}

for (const b of $("gym-mode").querySelectorAll("[data-mode]")) {
  b.addEventListener("click", () => {
    localStorage.setItem(gymModeKey, b.dataset.mode);
    showGymMode();
    if (live?.ws?.readyState === 1) live.ws.send(JSON.stringify({ expect: gymExpect() }));
  });
}

// When a try ends: whether its vowel was on target, and in Words mode what was heard.
function summarise(t, v = {}) {
  if (!t || !gym.vowel) return;
  const el = $("gym-status");
  const heard = v.by === "word" ? `Heard [${(v.heard || []).join(" ")}]` : "";
  if (!gym.vowel.length) {
    el.className = "";
    el.textContent = `${heard || "Nothing heard"}: no vowel found where “${t.example}” has it. Say the word clearly, on its own.`;
    return;
  }
  const j = judge(t, gym.vowel);
  const which = v.by === "word"
    ? (v.expected ? `; the vowel: [${v.vowel}] ✓ the one expected. ` : `; the vowel: [${v.vowel}], not the /${t.ipa}/ expected. `)
    : "Last try: ";
  const where = t.points.length > 1
    ? `start ${j.start ? "✓ in" : "✗ outside"}, end ${j.end ? "✓ in" : "✗ outside"}`
    : `${j.ok ? "✓ in the circle" : "✗ outside the circle"}, ${Math.round(j.share * 100)}% of the vowel in it`;
  el.className = j.ok && (v.by !== "word" || v.expected) ? "ontarget" : "";
  el.textContent = `${heard}${which}${v.by === "word" ? where[0].toUpperCase() + where.slice(1) : where} (bold: the vowel, without the consonants).`;
}

// ---------- words and phrases: one text, record, the graphs ----------

const drill = { kind: "words", text: "", ref: null, result: null, prev: null, tries: {}, fromCheck: false, pendingWord: null, frames: [], state: {} };

function fillDrillItems() {
  const sel = $("drill-item");
  for (const g of accent.groups) {
    const og = document.createElement("optgroup");
    og.label = g.name;
    for (const it of g.items) og.append(new Option(it.title, it.id));
    sel.append(og);
  }
  sel.append(new Option("Your own words…", "own"));
  sel.addEventListener("change", () => drillItemChanged());
  $("drill-own").addEventListener("change", () => drillText($("drill-own").value.trim()));
}

function wordsOf(text) { return [...new Set(text.split(/[\s,.;:!?"“”()]+/).filter((w) => /\w/.test(w)))]; }
function sentencesOf(text) { return text.split(/(?<=[.?!])\s+/).map((x) => x.trim()).filter(Boolean); }
const isSentence = (x) => x.split(/\s+/).length >= 3 && (x.match(/,/g) || []).length <= 1;

// The chips under the item: its words (Words), or its sentences (Phrases).
function chipsOf(text) { return drill.kind === "words" ? wordsOf(text) : sentencesOf(text); }

function openWordDrill(word) {
  drill.fromCheck = true;
  drill.pendingWord = word;
  location.hash = "#/words";
  if (!$("drill").hidden) route();
}

function openDrill(kind) {
  showScreen("drill");
  const changed = drill.kind !== kind || !$("drill-item").dataset.ready;
  if (changed) {
    // each level keeps its own choice
    drill.state[drill.kind] = { item: $("drill-item").value, own: $("drill-own").value, text: drill.text };
    const first = kind === "phrases" ? accent.groups.flatMap((g) => g.items).find((it) => sentencesOf(it.text).some(isSentence)) : null;
    const st = drill.state[kind] || { item: (first || accent.groups[0].items[0]).id, own: "", text: first ? sentencesOf(first.text).find(isSentence) : null };
    $("drill-item").value = st.item;
    $("drill-own").value = st.own;
    $("drill-item").dataset.ready = "1";
    drill.prefer = st.text;
    drill.text = "";
  }
  drill.kind = kind;
  $("drill-title").textContent = kind === "words" ? "Words" : "Phrases";
  $("drill-back-check").hidden = !drill.fromCheck || kind !== "words";
  if (drill.pendingWord) {
    $("drill-item").value = "own";
    $("drill-own").value = drill.pendingWord;
    drill.pendingWord = null;
    drillItemChanged();
  } else if (changed || !drill.text) drillItemChanged();
  else renderDrill();
}

$("drill-back-check").addEventListener("click", () => { location.hash = "#/check"; });

function drillItemChanged() {
  const own = $("drill-item").value === "own";
  $("drill-own").hidden = !own;
  const text = own ? $("drill-own").value.trim() : items[$("drill-item").value].text;
  const chips = own ? [] : chipsOf(text);
  if (chips.length > 1) {
    $("drill-words").innerHTML = chips.map((w) => `<button class="chip" data-word="${esc(w)}">${esc(w)}</button>`).join("");
    for (const b of $("drill-words").querySelectorAll("[data-word]")) b.addEventListener("click", () => drillText(b.dataset.word));
    const prefer = drill.prefer;
    drill.prefer = null;
    drillText(chips.includes(prefer) ? prefer : chips[0]);
  } else {
    $("drill-words").innerHTML = "";
    drillText(text);
  }
}

async function drillText(text, force = false) {
  for (const b of $("drill-words").querySelectorAll("[data-word]")) b.setAttribute("aria-pressed", b.dataset.word === text);
  if (text === drill.text && !force) return;
  drill.text = text;
  drill.ref = drill.result = drill.prev = null;
  drill.refPath = drill.yourPath = drill.prevPath = null;
  $("drill-say").textContent = text;
  $("drill-panel").innerHTML = $("drill-live").innerHTML = $("drill-vowels").innerHTML = $("drill-score").innerHTML = $("drill-history").innerHTML = "";
  $("drill-progress").hidden = $("drill-more").hidden = true;
  if (!text) return;
  setStatus($("drill-status"), "Preparing the native recording…");
  try {
    const r = await api("/api/reference", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ text, voice: $("voice").value }) });
    if (drill.text !== text) return;
    await decode(r.reference.audio_url);
    drill.ref = r.reference;
    setStatus($("drill-status"), "");
  } catch (e) { return showError($("drill-status"), e.message); }
  loadWordVowels(text);
}

$("drill-hear").addEventListener("click", () => {
  if (!drill.ref) return;
  const ph = drill.ref.analysis.phones.filter((p) => p.word_index >= 0);
  const a = ph.length ? ph[0].start - 0.1 : 0, b = ph.length ? ph.at(-1).end + 0.1 : buffers[drill.ref.audio_url].duration;
  playSpan(drill.ref.audio_url, a, b, $("drill-hear"), "ref");
});

$("drill-rec").addEventListener("click", async () => {
  const btn = $("drill-rec");
  if (live) {
    busy(btn, true);
    const take = await stopLive();
    if (take) await drillSubmit(take);
    busy(btn, false, "● Record again");
    return;
  }
  if (!drill.text) return showError($("drill-status"), "Choose or type something to practise first.");
  drill.frames = [];
  try {
    await startLive({ record: true, profile: JSON.parse(localStorage.getItem(profileKey()) || "null"), onFrames: (fs, error) => { if (fs) { drill.frames.push(...fs); requestAnimationFrame(drawLivePitch); requestAnimationFrame(drawWordVowels); } else showError($("drill-status"), error); } });
    setStatus($("drill-status"), "");
    btn.textContent = "■ Stop"; btn.classList.add("recording");
    drawLivePitch();
  } catch (e) { showError($("drill-status"), e.message); }
});

// While recording: your F0 contour as you speak, over the native speaker's (faint), both in
// semitones from the speaker's usual pitch, starting together at the first voiced sound.
function drawLivePitch() {
  palette();
  const box = $("drill-live"), W = width(box), H = 150, L = 9, top = 8, plotH = H - 30;
  const ra = drill.ref?.analysis, mine = drill.frames.filter((f) => f.st !== null);
  const refPts = ra?.median_f0 ? ra.pitch.map(([t, f]) => [t, 12 * Math.log2(f / ra.median_f0)]) : [];
  const t0you = mine.length ? mine[0].t : 0, t0ref = refPts.length ? refPts[0][0] : 0;
  const end = Math.max(2, (drill.frames.at(-1)?.t || 0) - t0you + 0.3, refPts.length ? refPts.at(-1)[0] - t0ref + 0.3 : 0);
  const X = (t) => t / end * W, Y = (st) => top + (L - Math.max(-L, Math.min(L, st))) / (2 * L) * plotH;
  const path = (pts) => { let d = "", prev = -1; for (const [t, st] of pts) { d += `${prev < 0 || t - prev > 0.05 ? "M" : "L"}${X(t).toFixed(1)},${Y(st).toFixed(1)}`; prev = t; } return d; };
  let s = `<line x1="0" x2="${W}" y1="${Y(0)}" y2="${Y(0)}" stroke="${C.axis}"/><text x="${W}" y="${Y(0) - 3}" text-anchor="end" class="muted-t">your usual pitch</text>`;
  s += `<path d="${path(refPts.map(([t, st]) => [t - t0ref, st]))}" fill="none" stroke="${C.ref}" stroke-width="2" opacity=".5"/>`;
  s += `<path d="${path(mine.map((f) => [f.t - t0you, f.st]))}" fill="none" stroke="${C.you}" stroke-width="3" stroke-linejoin="round"/>`;
  box.innerHTML = `<div class="legend"><span><i style="background:${C.ref};opacity:.5"></i>native speaker</span><span><i style="background:${C.you}"></i>you, live</span><span>intonation (F0), from your first voiced sound</span></div>
    <svg viewBox="0 0 ${W} ${H}" height="${H}">${s}</svg>`;
}

async function drillSubmit(take) {
  const form = new FormData();
  form.append("audio", take.blob, take.name);
  form.append("text", drill.text);
  form.append("voice", $("voice").value);
  form.append("mergers", mergersSetting().join(","));
  try {
    const r = await api("/api/attempt", { method: "POST", body: form });
    await Promise.all([decode(r.reference.audio_url), decode(r.you.audio_url)]);
    if (r.text !== drill.text.split(/\s+/).join(" ")) return;
    drill.prev = drill.result;
    drill.result = r;
    const key = r.voice + "\n" + r.text, n = r.comparison.pairs.filter((p) => p.notes.length).length;
    const before = (drill.tries[key] ||= []).at(-1);
    drill.tries[key].push(n);
    $("drill-progress").hidden = false;
    $("drill-progress").innerHTML = `Take ${drill.tries[key].length}: <b>${n}</b> sound${n === 1 ? "" : "s"} differ from the native speaker` +
      (before === undefined ? "." : n < before ? `, down from ${before}. Better!` : n > before ? `, up from ${before}.` : ", the same as last time.");
    $("drill-live").innerHTML = "";
    setStatus($("drill-status"), "");
    renderDrill();
    loadYourPath(r);
    // the score takes a few more seconds and shows its own progress: the button needn't wait
    scoreCard($("drill-score"), r, drill.prev).then(() => historyChart($("drill-history"), { text: r.text }));  // score.js
  } catch (e) { showError($("drill-status"), e.message); }
}

// ---------- the word on the vowel chart: the native speaker's path and yours ----------

// Words only. The path of each speaker through the vowel chart while saying the word (from
// the server, measured as the live vowels are, in each speaker's own vowel space): thin where
// it passes through consonants and glides, bold on each vowel. While recording, your path
// draws live; after a take, from your recording, with the previous take dashed.
const refPaths = {};
function loadWordVowels(text) {
  if (drill.kind !== "words") return drawWordVowels();
  const key = $("voice").value + "\n" + text;
  refPaths[key] ||= api(`/api/path?text=${encodeURIComponent(text)}&voice=${encodeURIComponent($("voice").value)}`)
    .catch((e) => { delete refPaths[key]; throw e; });
  Promise.all([refPaths[key], getSetup().catch(() => null)]).then(([path, setup]) => {
    if (drill.text !== text) return;
    drill.refPath = path;
    gym.setup ||= setup;  // the native speaker's vowels, as landmarks
    drawWordVowels();
  }).catch(() => {});
}

async function loadYourPath(r) {
  const profile = JSON.parse(localStorage.getItem(profileKey()) || "null");
  if (drill.kind !== "words" || !profile) return drawWordVowels();
  try {
    const path = await api(`/api/attempts/${encodeURIComponent(r.id)}/path`, {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ profile }),
    });
    if (drill.result !== r) return;
    drill.prevPath = drill.prev && drill.prev.text === r.text ? drill.yourPath : null;
    drill.yourPath = path;
    drawWordVowels();
  } catch { /* the rest of the take is shown all the same */ }
}

function drawWordVowels() {
  const box = $("drill-vowels");
  if (drill.kind !== "words" || !drill.refPath) { box.innerHTML = ""; return; }
  palette();
  const W = Math.min(width(box), 620), H = Math.round(W * 0.75), padL = 34, padB = 30, padT = 10, padR = 10, L = 2.6;
  const c = (z) => Math.max(-L, Math.min(L, z));
  const X = (z) => padL + (L - c(z)) / (2 * L) * (W - padL - padR);
  const Y = (z) => padT + (c(z) + L) / (2 * L) * (H - padT - padB);
  const xy = (z) => `${X(z[1]).toFixed(1)},${Y(z[0]).toFixed(1)}`;
  const marker = (id, col) => `<marker id="${id}" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5" markerHeight="5" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="${col}"/></marker>`;
  let s = `<defs>${marker("wv-ref", C.ref)}${marker("wv-you", C.you)}</defs>
    <rect x="${padL}" y="${padT}" width="${W - padL - padR}" height="${H - padT - padB}" fill="${C.bg}" stroke="${C.line}"/>
    <text x="${(padL + W - padR) / 2}" y="${H - 8}" text-anchor="middle" class="muted-t">F2 — front ← → back</text>
    <text x="12" y="${(padT + H - padB) / 2}" text-anchor="middle" class="muted-t" transform="rotate(-90 12 ${(padT + H - padB) / 2})">F1 — close ↑ ↓ open</text>`;
  for (const t of gym.setup?.targets || []) {  // landmarks: the native speaker's plain vowels
    if (t.diphthong) continue;
    s += `<text x="${X(t.points[0][1])}" y="${Y(t.points[0][0]) + 5}" text-anchor="middle" class="ipa-t muted-t" style="font-size:14px;opacity:.4">${esc(t.ipa)}</text>`;
  }
  // a path: thin through every frame (broken at pauses), bold on each vowel, with its symbol
  const draw = (path, who, { dashed = false, url = null } = {}) => {
    const col = who === "ref" ? C.ref : C.you;
    let out = "", run = [], last = -1;
    const flush = () => { if (run.length > 1) out += `<polyline points="${run.join(" ")}" fill="none" stroke="${col}" stroke-width="1.5" opacity="${dashed ? 0.25 : 0.35}" stroke-linejoin="round"${dashed ? ' stroke-dasharray="3 3"' : ""}/>`; run = []; };
    for (const [t, f1, f2] of path.frames) { if (t - last > 0.05) flush(); run.push(xy([f1, f2])); last = t; }
    flush();
    let prevEnd = null;
    for (const v of path.vowels) {
      if (!v.points.length) continue;
      const pts = v.points.map(xy), [x0, y0] = pts[0].split(",");
      // from the vowel before to this one: the order through the word
      if (prevEnd) out += `<line x1="${prevEnd[0]}" y1="${prevEnd[1]}" x2="${x0}" y2="${y0}" stroke="${col}" stroke-width="1.5" stroke-dasharray="2 5" opacity="${dashed ? 0.3 : 0.6}"/>`;
      prevEnd = pts.at(-1).split(",");
      const play = url ? ` class="hit" data-url="${esc(url)}" data-a="${v.start}" data-b="${v.end}" data-who="${who}" style="cursor:pointer"` : "";
      out += `<g${play}><title>${who === "ref" ? "Native speaker" : dashed ? "Your previous take" : "You"}: /${esc(v.ipa)}/ in “${esc(v.word)}”${url ? " (tap to hear it)" : ""}</title>
        ${pts.length > 1 ? `<polyline points="${pts.join(" ")}" fill="none" stroke="${col}" stroke-width="${dashed ? 2.5 : 4}" stroke-linecap="round" stroke-linejoin="round"${dashed ? ' stroke-dasharray="5 4" opacity=".6"' : ""} marker-end="url(#wv-${who})"/>` : ""}
        <circle cx="${x0}" cy="${y0}" r="${dashed ? 3 : 5}" fill="${col}"${dashed ? ' opacity=".6"' : ""}/>
        ${dashed ? "" : `<text x="${+x0 + (who === "ref" ? 8 : -8)}" y="${+y0 - 8}" text-anchor="${who === "ref" ? "start" : "end"}" class="ipa-t" style="font-size:16px;font-weight:700;fill:${col}">${esc(v.ipa)}</text>`}
        <polyline points="${pts.join(" ")}" fill="none" stroke="transparent" stroke-width="16"/></g>`;
    }
    return out;
  };
  s += draw(drill.refPath, "ref", { url: drill.ref?.audio_url });
  if (drill.prevPath) s += draw(drill.prevPath, "you", { dashed: true });
  const recording = live && drill.frames.length;
  if (recording) {  // your path as you speak: every frame with a vowel position
    const pts = drill.frames.filter((f) => f.z);
    let run = [], last = -1;
    const flush = () => { if (run.length > 1) s += `<polyline points="${run.join(" ")}" fill="none" stroke="${C.you}" stroke-width="3" stroke-linejoin="round" stroke-linecap="round"/>`; run = []; };
    for (const f of pts) { if (f.t - last > 0.05) flush(); run.push(xy(f.z)); last = f.t; }
    flush();
    if (pts.length) s += `<circle cx="${X(pts.at(-1).z[1])}" cy="${Y(pts.at(-1).z[0])}" r="7" fill="${C.you}" stroke="${C.bg}" stroke-width="2"/>`;
  } else if (drill.yourPath) s += draw(drill.yourPath, "you", { url: drill.result?.you.audio_url });
  const calibrated = !!localStorage.getItem(profileKey());
  box.innerHTML = `<div class="card"><h3 style="margin-bottom:2px">The word on the vowel chart</h3>
    <p class="muted small" style="margin:0 0 6px">The way through the vowel chart while saying “${esc(drill.text)}”: bold on each vowel with an arrow where it ends, thin through the voiced consonants and glides, dotted from one vowel to the next. ${calibrated ? "Tap a vowel to hear it." : `To see your own path too, calibrate once on the <a href="#/vowels">Vowels</a> level.`}</p>
    <div class="legend"><span><i style="background:${C.ref}"></i>native speaker</span>${calibrated ? `<span><i style="background:${C.you}"></i>${recording ? "you, live" : "you"}</span>` : ""}${drill.prevPath ? `<span><i style="background:${C.you};opacity:.5"></i>your previous take (dashed)</span>` : ""}<span class="muted">grey: the native speaker's vowels, for orientation</span></div>
    <svg viewBox="0 0 ${W} ${H}" height="${H}" style="max-width:${W}px">${s}</svg></div>`;
  for (const g of box.querySelectorAll("[data-url]")) {
    g.addEventListener("click", async () => {
      await decode(g.dataset.url);
      playSpan(g.dataset.url, +g.dataset.a - 0.03, +g.dataset.b + 0.03, g, g.dataset.who);
    });
  }
}

// The graphs that matter at this level, drawn by the same code as the full check's tabs.
function renderDrill() {
  if (!drill.result) return;
  palette();
  result = drill.result;
  ghost = drill.prev && drill.prev.text === drill.result.text ? drill.prev : null;
  view.word = null;
  axes = [];
  const panel = $("drill-panel");
  panel.innerHTML = "";
  const parts = drill.kind === "words"
    ? [intonation, ...(result.comparison.pairs.some((p) => p.heard !== null) ? [phones] : []), duration]
    : [duration, intonation];
  for (const draw of parts) {
    const sec = document.createElement("div");
    sec.className = "drill-part";
    panel.append(sec);
    draw(sec);
  }
  ghost = null;
  bindPlays(panel);
  $("drill-more").hidden = false;
}

$("drill-full").addEventListener("click", async () => {
  $("item").value = "own";
  $("own").value = drill.text;
  textChanged();
  await showResults(drill.result);
  drill.fromCheck = true;
  location.hash = "#/check";
  go(3);
});
