// The practice screens: home, live vowels and diphthongs, word and phrase drills.
// Shares the page's globals (index.html): $, api, accent, items, result, buffers, decode,
// playSpan, renderers. All measuring is done by the server; this only streams the microphone
// and draws what comes back.

const SCREENS = ["home", "gym", "drill", "check"];
const profileKey = () => "schwazzle.profile." + accent.code;

function showScreen(id) {
  for (const s of SCREENS) $(s).hidden = s !== id;
  stopLive();
  stopSpan();
  window.scrollTo(0, 0);
}

function route() {
  const h = location.hash.replace(/^#\/?/, "");
  if (h === "vowels" || h === "diphthongs") openGym(h);
  else if (h === "words" || h === "phrases") openDrill(h);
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
    document.querySelector(".settings").open = false;
    location.hash = "#/vowels";
    route();
  });
  route();
}

function redrawLive() {
  if (!$("gym").hidden && gym.setup) drawGym();
  if (!$("drill").hidden && drill.result) renderDrill();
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
async function startLive({ onFrames, record = false, profile = null }) {
  stopLive();
  if (!navigator.mediaDevices?.getUserMedia) throw new Error("This browser can't use the microphone here (it needs https or localhost).");
  let stream;
  try {
    stream = await navigator.mediaDevices.getUserMedia({ audio: { echoCancellation: false, noiseSuppression: false } });
  } catch (e) {
    throw new Error(e.name === "NotAllowedError" ? micBlockedHelp() : "The microphone isn't available here.");
  }
  if (navigator.audioSession) navigator.audioSession.type = "play-and-record";
  audioCtx ||= new (window.AudioContext || window.webkitAudioContext)();
  await audioCtx.resume();
  const factor = Math.max(1, Math.floor(audioCtx.sampleRate / 16000)), rate = audioCtx.sampleRate / factor;
  const proto = location.protocol === "https:" ? "wss" : "ws";
  const ws = new WebSocket(`${proto}://${location.host}/api/live`);
  const me = { stream, ws, node: null, recorder: null, chunks: [], queue: [], pending: new Float32Array(0) };
  live = me;
  ws.onopen = () => {
    ws.send(JSON.stringify({ rate, profile }));
    for (const b of me.queue) ws.send(b);
    me.queue = [];
  };
  ws.onmessage = (e) => { if (live === me) onFrames(JSON.parse(e.data).frames); };
  ws.onclose = (e) => { if (live === me && e.code === 1003) onFrames(null, e.reason); };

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
    await audioCtx.audioWorklet.addModule(URL.createObjectURL(new Blob([code], { type: "text/javascript" })));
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
    button.disabled = true;
    const take = await stopLive();
    button.textContent = "● Record"; button.classList.remove("recording"); button.disabled = false;
    if (take) onDone(take);
    return;
  }
  try {
    await startLive({ onFrames: () => {}, record: true });
    button.textContent = "■ Stop"; button.classList.add("recording");
    setStatus(status, "Recording…");
  } catch (e) { showError(status, e.message); }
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
  gym.stroke = []; gym.last = null;
  const diph = kind === "diphthongs";
  $("gym-title").textContent = diph ? "Diphthongs" : "Vowels";
  $("gym-about").textContent = diph
    ? "A diphthong moves from one vowel quality to another within one syllable, ending in a glide (j or w). The arrow is the native speaker's movement on the vowel chart; say the word, or the vowel alone, and your voice draws its own path."
    : "The vowel chart: F1 (how open the vowel is) downward, F2 (how front) to the left, both fitted to each speaker's vowel space. The green circle is where the native speaker's vowel sits. Say the word, or hold the vowel, and steer the dot into it.";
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
  $("gym-targets").innerHTML = list.map((t, i) => `<button class="chip" data-t="${i}" aria-pressed="${i === gym.target}"><span class="ipa">/${esc(t.ipa)}/</span> ${esc(t.example)}</button>`).join("");
  for (const b of $("gym-targets").querySelectorAll("[data-t]")) {
    b.addEventListener("click", () => { gym.target = Number(b.dataset.t); gym.stroke = []; gym.last = null; openGymTargets(); drawGym(); });
  }
  drawGym();
}

function openGymTargets() {
  for (const b of $("gym-targets").querySelectorAll("[data-t]")) b.setAttribute("aria-pressed", Number(b.dataset.t) === gym.target);
  setStatus($("gym-status"), "");
}

function targetsOfKind() { return gym.setup.targets.filter((t) => t.diphthong === (gym.kind === "diphthongs")); }

$("calib-rec").addEventListener("click", () => recordOnly($("calib-rec"), $("calib-status"), async (take) => {
  setStatus($("calib-status"), "Measuring your vowels (a few seconds)…");
  const form = new FormData();
  form.append("audio", take.blob, take.name);
  form.append("voice", $("voice").value);
  try {
    const profile = await api("/api/live/calibrate", { method: "POST", body: form });
    localStorage.setItem(profileKey(), JSON.stringify(profile));
    setStatus($("calib-status"), "");
    openGym(gym.kind);
  } catch (e) { showError($("calib-status"), e.message); }
}));

$("gym-hear").addEventListener("click", () => {
  const t = targetsOfKind()[gym.target];
  if (t) playSpan(gym.setup.audio_url, t.start - 0.03, t.end + 0.03, $("gym-hear"), "ref");
});

$("gym-live").addEventListener("click", async () => {
  if (live) { stopLive(); return gymLiveButton(false); }
  try {
    await startLive({ profile: JSON.parse(localStorage.getItem(profileKey())), onFrames: gymFrames });
    gymLiveButton(true);
    setStatus($("gym-status"), "Listening… say the word, or hold the vowel.");
  } catch (e) { showError($("gym-status"), e.message); }
});

function gymLiveButton(on) {
  $("gym-live").textContent = on ? "■ Stop the microphone" : "● Start the microphone";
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
  // every vowel of the native speaker, faint, for orientation
  for (const t of gym.setup.targets) {
    const [f1, f2] = t.points[0];
    s += `<text x="${X(f2)}" y="${Y(f1) + 5}" text-anchor="middle" class="ipa-t muted-t" style="font-size:15px;opacity:.5">${esc(t.ipa)}</text>`;
  }
  const t = targetsOfKind()[gym.target];
  if (t) {
    for (const [f1, f2] of t.diphthong ? t.points : [t.points[0]]) {
      s += `<circle cx="${X(f2)}" cy="${Y(f1)}" r="${tol}" fill="${C.ok}" stroke="#1a7f37" stroke-opacity=".5"/>`;
    }
    if (t.diphthong && t.points.length > 1) {
      const [[a1, a2], [b1, b2]] = t.points;
      s += `<line x1="${X(a2)}" y1="${Y(a1)}" x2="${X(b2)}" y2="${Y(b1)}" stroke="${C.ref}" stroke-width="3" marker-end="url(#gym-end)"/>`;
    }
    const [f1, f2] = t.points[0];
    s += `<text x="${X(f2)}" y="${Y(f1) - tol - 6}" text-anchor="middle" class="ipa-t" style="font-size:20px;font-weight:700;fill:${C.ref}">${esc(t.ipa)}</text>`;
  }
  s += `<g id="gym-trace"></g>`;
  box.innerHTML = `<div class="legend"><span><i style="background:${C.ref}"></i>native speaker</span><span><i style="background:${C.you}"></i>you, live</span><span><i style="background:${C.you};opacity:.4"></i>your last try</span></div>
    <svg viewBox="0 0 ${W} ${H}" height="${H}" style="max-width:${W}px">${s}</svg>`;
  drawTrace();
}

// The live part only: your last try (faint) and the current one, ending in a dot.
function drawTrace() {
  const g = document.getElementById("gym-trace");
  if (!g || !gym.scale) return;
  const { X, Y } = gym.scale, pts = (stroke) => stroke.map((f) => `${X(f.z[1]).toFixed(1)},${Y(f.z[0]).toFixed(1)}`).join(" ");
  let s = "";
  if (gym.last?.length > 1) s += `<polyline points="${pts(gym.last)}" fill="none" stroke="${C.you}" stroke-width="2" opacity=".35" stroke-linejoin="round"/>`;
  if (gym.stroke.length) {
    s += `<polyline points="${pts(gym.stroke)}" fill="none" stroke="${C.you}" stroke-width="3" stroke-linejoin="round" stroke-linecap="round"/>`;
    const f = gym.stroke.at(-1);
    s += `<circle cx="${X(f.z[1])}" cy="${Y(f.z[0])}" r="8" fill="${C.you}" stroke="${C.bg}" stroke-width="2"/>`;
  }
  g.innerHTML = s;
}

const near = (z, p, tol) => Math.hypot(z[0] - p[0], z[1] - p[1]) <= tol;

function gymFrames(frames, error) {
  if (!frames) return showError($("gym-status"), error || "The live analysis stopped.");
  const t = targetsOfKind()[gym.target], tol = gym.setup.tolerance;
  for (const f of frames) {
    if (f.z) { gym.stroke.push(f); gym.gap = 0; continue; }
    gym.gap = (gym.gap || 0) + 1;
    if (gym.stroke.length && gym.gap >= 6) {  // 0.12 s without a vowel: that try is over
      if (gym.stroke.length >= 3) { gym.last = gym.stroke; summarise(t, tol); }
      gym.stroke = [];
    }
  }
  gym.stroke = gym.stroke.slice(-150);  // the last 3 s
  if (gym.stroke.length && t && !t.diphthong) {
    const on = near(gym.stroke.at(-1).z, t.points[0], tol);
    $("gym-status").className = on ? "small ontarget" : "small";
    $("gym-status").textContent = on ? "On target ✓" : "Off target: steer the dot into the circle.";
  }
  requestAnimationFrame(drawTrace);
}

// When a try ends: how much of it was on target.
function summarise(t, tol) {
  if (!t) return;
  const st = gym.last, el = $("gym-status");
  if (t.diphthong) {
    const n = Math.max(1, Math.round(st.length / 4));
    const start = st.slice(0, n).some((f) => near(f.z, t.points[0], tol));
    const end = st.slice(-n).some((f) => near(f.z, t.points.at(-1), tol));
    el.className = start && end ? "small ontarget" : "small";
    el.textContent = `Last try: start ${start ? "✓ on target" : "✗ off target"}, end ${end ? "✓ on target" : "✗ off target"}.`;
  } else {
    const share = st.filter((f) => near(f.z, t.points[0], tol)).length / st.length;
    el.className = share >= 0.5 ? "small ontarget" : "small";
    el.textContent = `Last try: ${Math.round(share * 100)}% of the vowel on target.`;
  }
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
  $("drill-say").textContent = text;
  $("drill-panel").innerHTML = $("drill-live").innerHTML = $("drill-score").innerHTML = $("drill-history").innerHTML = "";
  $("drill-progress").hidden = $("drill-more").hidden = true;
  if (!text) return;
  setStatus($("drill-status"), "Preparing the native recording…");
  try {
    const r = await api("/api/reference", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ text, voice: $("voice").value }) });
    if (drill.text !== text) return;
    await decode(r.reference.audio_url);
    drill.ref = r.reference;
    setStatus($("drill-status"), "");
  } catch (e) { showError($("drill-status"), e.message); }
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
    btn.disabled = true;
    const take = await stopLive();
    btn.textContent = "● Record again"; btn.classList.remove("recording");
    if (take) await drillSubmit(take);
    btn.disabled = false;
    return;
  }
  if (!drill.text) return showError($("drill-status"), "Choose or type something to practise first.");
  drill.frames = [];
  try {
    await startLive({ record: true, profile: JSON.parse(localStorage.getItem(profileKey()) || "null"), onFrames: (fs) => { if (fs) { drill.frames.push(...fs); requestAnimationFrame(drawLivePitch); } } });
    btn.textContent = "■ Stop"; btn.classList.add("recording");
    setStatus($("drill-status"), "Recording… your pitch shows as you speak. Press Stop when done.");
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
  setStatus($("drill-status"), "Analysing (a few seconds)…");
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
    await scoreCard($("drill-score"), r, drill.prev);  // score.js
    historyChart($("drill-history"), { text: r.text });
  } catch (e) { showError($("drill-status"), e.message); }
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
