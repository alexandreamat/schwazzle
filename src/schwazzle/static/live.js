// The practice screens: home, live vowels and diphthongs, the Lab's recording of a word or a
// phrase (its views: lab.js; the Accentometer, the habits session, is in habits.js).
// Shares the page's globals (index.html): $, api, accent, items, result, buffers, decode,
// playSpan, renderers. All measuring is done by the server; this only streams the microphone
// and draws what comes back.

const SCREENS = ["home", "today", "practice", "duel", "done", "accent", "gym", "drill", "habits", "bench", "exercises"];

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
  else if (h === "lab") openDrill(drill.kind);
  else if (h === "habits") openHabits();  // habits.js
  else if (h === "accent") openAccent();  // accent.js
  else if (h === "bench") openBench();  // bench.js
  else if (h === "dev") showScreen("home");  // the tools that aren't part of the app yet
  else if (h === "practice") openPractice();  // today.js
  else if (h === "done") openDone();  // today.js
  else if (h === "duel") openDuel();  // today.js
  else if (h === "exercises") openExercises();  // today.js
  else {
    openToday();  // today.js: the home page
  }
}
window.addEventListener("hashchange", route);

function initLive() {
  fillDrillItems();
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
// `status`: where to say what is wrong (watch and unanswered, below): required, so no live
// page can go without. `answer`: [seconds of your sound with nothing shown that make a
// problem, what to say if your voice was heard]: by default, 2 s and a bug.
async function startLive({ onFrames, status, answer = [2, "I hear your voice, but nothing came of it. That's a bug, and it has been logged."], record = false, profile = null, hello = {} }) {
  if (!status) throw new Error("startLive: no status element");
  stopLive();
  // Safari only starts audio from a tap: create and resume it now, before any await
  audioCtx ||= new (window.AudioContext || window.webkitAudioContext)();
  const resumed = audioCtx.resume();
  const stream = await openMic({ audio: { echoCancellation: false, noiseSuppression: false, autoGainControl: false } });
  try {
    await resumed;
    return await streamMic(stream, { onFrames, record, profile, hello, status, answer });
  } catch (e) {
    stream.getTracks().forEach((t) => t.stop());
    stopLive();
    throw e;
  }
}

// Every 0.5 s while streaming: a failure that keeps the analysis from working, said in
// `status` with a code; cleared when it is fixed. Quiet is not a failure: only no signal at
// all (a muted or missing microphone gives digital silence). The server answers sound, so
// when none comes back, first: is sound going out? An iPhone pauses the microphone's audio
// when a sound plays or the ringer switch or a call interrupts it (the page then sent
// nothing, and the server, hearing nothing, said nothing: the owner saw "the server has
// stopped answering"); the page asks for it back, and says so if it doesn't come.
function watch(me, status) {
  const now = performance.now(), up = now - me.opened > 2000;
  const sending = now - (me.lastSent || me.opened) < 1500;
  if (!sending && audioCtx && audioCtx.state !== "running") audioCtx.resume().catch(() => {});
  let p = null;
  if (me.ws.readyState !== 1 && up) p = ["NO-CONNECTION", "Can't reach the analysis server. Is it still running?"];
  else if (up && !sending) p = ["MIC-STOPPED", "The microphone stopped sending sound. On an iPhone, a sound playing, the ringer switch or a call can pause it. Stop live and start it again."];
  else if (up && now - (me.lastReply || me.opened) > 2000) p = ["SERVER-TIMEOUT", "The server has stopped answering (nothing for 2 s)."];
  else if (up && !(Math.max(...me.levels) > -100)) p = ["NO-MIC-SIGNAL", "No signal from the microphone. Check that it is selected, connected and not muted."];
  const key = p?.[0] || null;
  if (key === me.problem) return;
  if (p) problem(status, ...p);
  else if (me.problem) setStatus(status, "");
  me.problem = key;
}

// While the microphone is on: seconds of sound from you (well above the quietest the
// microphone has been) since anything was last shown (shown(), index.html). Past
// `me.answer[0]`, it says so: whatever a page does or forgets, you are never left talking to
// nothing. If the server heard voice in that sound, the page's own words; if not, noise.
function unanswered(me, status) {
  if (lastShown > me.shownSeen) { me.shownSeen = lastShown; me.since = { sound: me.sound, voice: me.voice }; return; }
  if (me.sound - me.since.sound < me.answer[0]) return;
  const voiced = me.voice - me.since.voice >= 0.3;
  me.since = { sound: me.sound, voice: me.voice };  // again only after as long again
  if (voiced) problem(status, "NOTHING-SHOWN", me.answer[1]);
  else problem(status, "NO-VOICE", "I hear sound, but can't make out a voice in it. Too noisy? Speak closer to the microphone, or somewhere quieter.");
}

function perfFlush(me) {
  const p = me.perf;
  if (!p.lag.length && !p.draw.length) return;
  const stat = (a) => {
    if (!a.length) return null;
    const s = [...a].sort((x, y) => x - y);
    return { n: s.length, p50: Math.round(s[s.length >> 1]), p95: Math.round(s[Math.floor(s.length * 0.95)]), max: Math.round(s.at(-1)) };
  };
  if (me.ws.readyState === 1) me.ws.send(JSON.stringify({ perf: { lag: stat(p.lag), handle: stat(p.handle), draw: stat(p.draw), sent: me.sent.length } }));
  p.lag = []; p.handle = []; p.draw = [];
}

// Draws on the next screen refresh, once however often it is asked for before then; timed for
// the live timings (perfFlush).
const drawSoon = (() => {
  const due = new Set();
  return (draw) => {
    if (due.has(draw)) return;
    due.add(draw);
    requestAnimationFrame(() => {
      due.delete(draw);
      const start = performance.now();
      draw();
      live?.perf?.draw.push(performance.now() - start);
    });
  };
})();

// What the microphone sent between t0 and t1 (s since it started, the frames' clock), as a
// WAV file.
function heard(me, t0, t1) {
  const all = new Int16Array(me.kept.reduce((n, b) => n + b.length, 0));
  me.kept.reduce((at, b) => (all.set(b, at), at + b.length), 0);
  const x = all.subarray(Math.max(0, Math.round(t0 * me.rate) - me.keptFrom), Math.max(0, Math.round(t1 * me.rate) - me.keptFrom));
  const v = new DataView(new ArrayBuffer(44 + 2 * x.length)), rate = Math.round(me.rate);
  [..."RIFF"].forEach((c, i) => v.setUint8(i, c.charCodeAt(0)));
  v.setUint32(4, 36 + 2 * x.length, true);
  [..."WAVEfmt "].forEach((c, i) => v.setUint8(8 + i, c.charCodeAt(0)));
  v.setUint32(16, 16, true); v.setUint16(20, 1, true); v.setUint16(22, 1, true);
  v.setUint32(24, rate, true); v.setUint32(28, 2 * rate, true); v.setUint16(32, 2, true); v.setUint16(34, 16, true);
  [..."data"].forEach((c, i) => v.setUint8(36 + i, c.charCodeAt(0)));
  v.setUint32(40, 2 * x.length, true);
  x.forEach((s, i) => v.setInt16(44 + 2 * i, s, true));
  return new Blob([v], { type: "audio/wav" });
}

let tapModule = null;  // the audio worklet is registered once per page

async function streamMic(stream, { onFrames, record, profile, hello, status, answer }) {
  const factor = Math.max(1, Math.floor(audioCtx.sampleRate / 16000)), rate = audioCtx.sampleRate / factor;
  const proto = location.protocol === "https:" ? "wss" : "ws";
  const ws = new WebSocket(`${proto}://${location.host}/api/live`);
  const me = { stream, ws, node: null, recorder: null, chunks: [], queue: [], pending: new Float32Array(0), sent: [], rate, kept: [], keptFrom: 0 };
  live = me;
  // timings, sent to the server every 2 s (kept with the session's record, trace.py): the
  // round trip (from the sound being captured to its frames arriving), handling and drawing
  me.perf = { lag: [], handle: [], draw: [], timer: setInterval(() => perfFlush(me), 2000) };
  me.opened = performance.now(); me.lastReply = 0; me.levels = []; me.problem = null;
  me.answer = answer; me.sound = 0; me.voice = 0; me.floor = Infinity; me.shownSeen = lastShown; me.since = { sound: 0, voice: 0 };
  me.watch = setInterval(() => { watch(me, status); unanswered(me, status); }, 500);
  ws.onopen = () => {
    ws.send(JSON.stringify({ ...hello, rate, profile, agent: navigator.userAgent }));
    for (const b of me.queue) ws.send(b);
    me.queue = [];
  };
  ws.onmessage = (e) => {
    if (live !== me) return;
    const start = performance.now(), d = JSON.parse(e.data);
    me.lastReply = start;
    if (d.n) me.perf.lag.push(start - me.sent[d.n - 1]);
    me.voice += (d.frames || []).filter((f) => f.f0 !== null).length * 0.02;
    onFrames(d.frames, null, d.vowels || [], d.voice);
    me.perf.handle.push(performance.now() - start);
  };
  ws.onclose = (e) => { if (live === me) onFrames(null, e.code === 1003 ? e.reason : "The connection to the server closed.", e.code === 1003 ? "BAD-REQUEST" : "CONNECTION-CLOSED"); };

  const send = (x) => {
    // average `factor` samples into one (a crude low-pass), then 16-bit
    const n = Math.floor(x.length / factor), out = new Int16Array(n);
    for (let i = 0; i < n; i++) {
      let v = 0;
      for (let k = 0; k < factor; k++) v += x[i * factor + k];
      out[i] = Math.max(-32768, Math.min(32767, Math.round(v / factor * 32767)));
    }
    me.sent.push(performance.now());
    me.lastSent = performance.now();
    let sum = 0;
    for (const v of out) sum += v * v;
    const db = 10 * Math.log10(sum / Math.max(1, n) / 32768 ** 2 + 1e-12);
    me.levels = [...me.levels.slice(-39), db];  // dB, last 2 s
    // the room's level: the quietest, rising 1 dB a second so a passing lull doesn't set it
    // (digital silence aside)
    if (db > -90) me.floor = Math.min(db, me.floor + 0.05);
    if (db > me.floor + 10) me.sound += n / rate;
    me.kept.push(out);  // the last few seconds, for by-word tries (heard)
    while (me.kept.length > 100) me.keptFrom += me.kept.shift().length;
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
  clearInterval(me.perf.timer);
  clearInterval(me.watch);
  perfFlush(me);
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

// ---------- live vowels and diphthongs ----------

let setups = {};  // voice -> live setup from the server
const gym = { kind: "vowels", mode: "sound", want: null, setup: null, target: 0, stroke: [], last: null, vowel: null, scale: null, take: null, quiet: 0, try: 0 };

async function getSetup() {
  const voice = $("voice").value;
  setups[voice] ||= api(`/api/live/setup?voice=${encodeURIComponent(voice)}`).catch((e) => { delete setups[voice]; throw e; });
  return setups[voice];
}

async function openGym(kind) {
  showScreen("gym");
  gym.kind = kind;
  gym.stroke = []; gym.last = null; gym.vowel = null; gym.take = null; gym.mode = "sound";
  gymLiveButton(false);  // the microphone was stopped on leaving (showScreen)
  const diph = kind === "diphthongs";
  $("gym-title").textContent = diph ? "Diphthongs" : "Vowels";
  setStatus($("gym-error"), "");
  $("gym-main").hidden = true;
  try {
    waiting($("gym-error"), "Preparing…");
    gym.setup = await getSetup();
    await decode(gym.setup.audio_url);
    setStatus($("gym-error"), "");
  } catch (e) { return showError($("gym-error"), e.message, e.code); }
  $("gym-main").hidden = false;
  const list = targetsOfKind();
  const wanted = list.findIndex((t) => t.ipa === gym.want);  // opened from a word (drawZoom)
  gym.want = null;
  gym.target = wanted >= 0 ? wanted : Math.min(gym.target, list.length - 1);
  $("gym-targets").innerHTML = list.map((t, i) =>
    `<button class="chip" data-t="${i}" aria-pressed="${i === gym.target}"><span class="ipa">/${esc(t.ipa)}/</span> ${esc(t.example)}</button>`).join("");
  for (const b of $("gym-targets").querySelectorAll("[data-t]")) {
    b.addEventListener("click", () => { gym.target = Number(b.dataset.t); openGymTargets(); drawGym(); });
  }
  openGymTargets();
  drawGym();
}

// A new target: a clean chart.
function openGymTargets() {
  for (const b of $("gym-targets").querySelectorAll("[data-t]")) b.setAttribute("aria-pressed", Number(b.dataset.t) === gym.target);
  const t = targetsOfKind()[gym.target];
  gym.stroke = []; gym.last = null; gym.vowel = null; gym.heardTry = null;
  $("gym-try").hidden = true;
  gym.try += 1;  // a by-word result still to come is for the old target: dropped
  showGymMode();
  $("gym-say").textContent = t ? t.example : "";
  setStatus($("gym-status"), "");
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

$("gym-hear").addEventListener("click", () => {
  const t = targetsOfKind()[gym.target];
  if (t) playSpan(gym.setup.audio_url, t.start - 0.03, t.end + 0.03, $("gym-hear"), "ref");
});

$("gym-live").addEventListener("click", async () => {
  if (live) { stopLive(); gymLiveButton(false); return drawTrace(); }
  setStatus($("gym-status"), "");
  busy($("gym-live"), true);
  try {
    // dots at once with the current voice's vowel space; from your first words the server
    // places you with the panel voice nearest yours and, until you've chosen a voice to hear,
    // switches to the one nearest yours (useVoice)
    await startLive({
      profile: gym.setup.reference, hello: { voices: true }, onFrames: gymFrames, status: $("gym-status"),
      answer: [2, "I hear your voice, but can't place it on the chart. Hold a vowel a little longer, like “ah”."],
    });
    gymLiveButton(true);
  } catch (e) { showError($("gym-status"), e.message, e.code || "MIC-ERROR"); }
  busy($("gym-live"), false);
  drawTrace();
});

function gymLiveButton(on) {
  $("gym-live").textContent = on ? "Stop live" : "Live";
  $("gym-live").classList.toggle("on", on);
}

// The voice to hear nearest yours, picked by the server from your first words (live.py
// nearest_voice): from then on it says the examples, and Settings shows it.
async function useVoice(voice) {
  voicePicked = true;
  const changed = voice !== $("voice").value;
  if (changed) { $("voice").value = voice; setups = {}; }
  saveSettings();
  try {
    gym.setup = await getSetup();
    await decode(gym.setup.audio_url);
  } catch (e) { return showError($("gym-error"), e.message, e.code); }
  gym.stroke = [];
  drawGym();
  setStatus($("gym-status"), changed ? `Playing ${accent.voices[voice]}: the native voice nearest yours (Settings).` : "");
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
    ${vowelArea(L, padL, padT, W - padL - padR, H - padT - padB, 0.7)}
    <text x="${(padL + W - padR) / 2}" y="${H - 8}" text-anchor="middle" class="muted-t">F2 — front ← → back</text>
    <text x="12" y="${(padT + H - padB) / 2}" text-anchor="middle" class="muted-t" transform="rotate(-90 12 ${(padT + H - padB) / 2})">F1 — close ↑ ↓ open</text>`;
  const t = targetsOfKind()[gym.target];
  // the native speaker's other monophthongs, faint, for orientation (a diphthong has no one
  // place, so none is drawn as a point; the chosen one's parts are labeled below)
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
    // a diphthong's arrow, from between its symbols' centers (stopping short of them); none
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
    // the symbol in the center of its circle; a diphthong's onset and offset each in theirs
    const labels = apart && t.parts?.length === t.points.length ? t.parts : [t.ipa];
    labels.forEach((label, i) => {
      const [f1, f2] = t.points[i];
      s += `<text x="${X(f2)}" y="${Y(f1) + 7}" text-anchor="middle" class="ipa-t" style="font-size:22px;font-weight:700;fill:${C.ref}">${esc(label)}</text>`;
    });
  }
  s += `<g id="gym-trace"></g>`;
  box.innerHTML = `<div class="legend"><span><i style="background:${C.ref}"></i>native speakers (where ${accent.panel.length} voices agree)</span><span><i style="background:${C.you}"></i>you, live</span><span><i style="background:${C.you};opacity:.5"></i>your last try</span></div>
    <svg viewBox="0 0 ${W} ${H}" height="${H}" style="max-width:${W}px">${s}</svg>`;
  drawTrace();
}

// The live part only: your last try (faint) and the current one, ending in a dot.
function drawTrace() {
  const g = document.getElementById("gym-trace");
  if (!g || !gym.scale) return;
  const { X, Y } = gym.scale;
  // a try's frames in runs of voice, split at every gap (a consonant): never a line across one
  const runs = (frames) => frames.reduce((out, f, i) => {
    if (!i || f.t - frames[i - 1].t > 0.03) out.push([]);
    out.at(-1).push([X(f.z[1]), Y(f.z[0]), f.level]);
    return out;
  }, []);
  let s = "";
  if (gym.last?.length > 1) {
    // your whole last try, faint: consonants and glides included
    s += ribbon(runs(gym.last), C.you, { max: 6, opacity: 0.25 });
  }
  if (gym.vowel?.length) {
    // the part judged: the vowel, bold, ending in a hollow dot (a diphthong) or a hollow dot
    // at its middle (a monophthong)
    const t0 = targetsOfKind()[gym.target], v = gym.vowel, dip = t0?.points.length > 1;
    const at = dip || !t0 ? v.at(-1) : judge(t0, v).middle;
    if (v.length > 1) s += `<polyline points="${v.map((z) => `${X(z[1]).toFixed(1)},${Y(z[0]).toFixed(1)}`).join(" ")}" fill="none" stroke="${C.you}" stroke-width="4" opacity=".75" stroke-linejoin="round" stroke-linecap="round"/>`;
    s += `<circle cx="${X(at[1])}" cy="${Y(at[0])}" r="7" fill="${C.bg}" stroke="${C.you}" stroke-width="3"/>`;
  }
  const t = targetsOfKind()[gym.target], tol = gym.setup.tolerance, now = gym.stroke.at(-1);
  // live: the target circle you're in now (a diphthong's start or end), highlighted; after a
  // try: the circles its vowel landed in, green
  const inside = now && t ? t.points.findIndex((p) => near(now.z, p, tol)) : -1;
  const j = !now && t && gym.vowel?.length ? judge(t, gym.vowel) : null;
  const landed = (i) => j && (t.points.length > 1 ? (i === 0 ? j.start : j.end) : j.ok);
  for (const c of document.querySelectorAll(".gym-target")) {
    const i = Number(c.dataset.i), col = landed(i) ? "#1a7f37" : C.ref, on = i === inside || landed(i);
    c.setAttribute("fill", col);
    c.setAttribute("stroke", col);
    c.setAttribute("fill-opacity", on ? ".35" : ".12");
    c.setAttribute("stroke-width", on ? "4" : "1.5");
  }
  if (gym.stroke.length && gymMode() === "sound") {  // by word is judged after, not drawn live
    s += ribbon(runs(gym.stroke), C.you, { max: 8 });
    s += `<circle cx="${X(now.z[1])}" cy="${Y(now.z[0])}" r="9" fill="${vowelColor(now.z)}" stroke="${C.fg}" stroke-width="2"/>`;
  }
  g.innerHTML = s;
}

const near = (z, p, tol) => Math.hypot(z[0] - p[0], z[1] - p[1]) <= tol;

// By sound, every frame is drawn as it comes. By word, nothing is drawn while you speak (only
// "Listening…"): after the word, its vowel as the server measured it. A try is a stretch of
// voice, over after 0.3 s without; it always ends in something shown: the line (by sound),
// the vowel measured (by word), or why there is nothing to draw.
function gymFrames(frames, error, code, voice) {
  if (voice && !voicePicked) useVoice(voice);
  if (!frames) {
    stopLive(); gymLiveButton(false); drawTrace();
    return showError($("gym-status"), error || "The live analysis stopped.", code);
  }
  for (const f of frames) {
    if (f.f0) {
      if (!gym.take) {
        gym.take = { start: f.t, placed: 0 };
        if (gymMode() === "word") setStatus($("gym-status"), `Listening… pause when you've said “${targetsOfKind()[gym.target]?.example || "the word"}”.`);
      }
      gym.quiet = 0;
      if (gymMode() === "word") shown();  // "Listening…" is the answer while you speak
    }
    if (f.z) { gym.stroke.push(f); gym.take.placed++; if (gymMode() === "sound") shown(); }
    if (gym.take && !f.f0 && ++gym.quiet === 15) { endTake(gym.take, f.t); gym.take = null; }
  }
  gym.stroke = gym.stroke.slice(-150);  // the last 3 s
  drawSoon(drawTrace);
}

function endTake(take, end) {
  const status = $("gym-status");
  gym.last = gym.stroke.filter((f) => f.t >= take.start - 0.05);
  gym.vowel = null;
  gym.stroke = [];
  if (gymMode() === "word") return measureTry(take.start - 0.3, end);
  if (!take.placed) return problem(status, "OFF-CHART", "I heard your voice, but not where a vowel can be. Say the word again, clearly.");
  setStatus(status, "");
}

const WORD_TIMEOUT = 4000;  // ms for the server to measure a word
function measureTry(t0, t1) {
  return measureAudio(heard(live, t0, t1));
}

LAST.gym = async (take, status) => {
  const i = targetsOfKind().findIndex((t) => t.ipa === take.ipa);
  if (take.kind !== gym.kind || i < 0) return setStatus(status, `The last take here was of /${take.ipa}/: open ${take.kind === "vowels" ? "Vowels" : "Diphthongs"} for it.`);
  gym.target = i;
  openGymTargets();
  drawGym();
  await measureAudio(take.blob);
};

async function measureAudio(audio) {
  const n = ++gym.try, t = targetsOfKind()[gym.target], status = $("gym-status");
  waiting(status, "Measuring…");
  const form = new FormData();
  form.append("audio", audio, "try.wav");
  form.append("ipa", t.ipa);
  form.append("voice", $("voice").value);
  const stop = new AbortController(), timer = setTimeout(() => stop.abort(), WORD_TIMEOUT);
  try {
    const r = await api("/api/live/word", { method: "POST", body: form, signal: stop.signal });
    if (n !== gym.try) return;
    gym.vowel = r.points.length ? r.points : null;
    showTry(audio, t);
    if (r.points.length) {
      setStatus(status, "");
      saveTake("gym", { blob: audio, kind: gym.kind, ipa: t.ipa });  // only takes that worked
    }
    else problem(status, "NO-VOWEL", `I couldn't measure the vowel of “${t.example}” in that. Say it again, a little louder.`);
  } catch (e) {
    if (n === gym.try) problem(status, e.code, e.message);
  } finally { clearTimeout(timer); }
  drawSoon(drawTrace);
}

// A by-word try, to hear: as you said it, and corrected (its vowels set to the native
// speaker's). The correction needs the whole analysis of the try, made only when asked.
function showTry(audio, t) {
  gym.heardTry = { audio, t, url: URL.createObjectURL(audio), fixed: null };
  $("gym-try").hidden = false;
}

$("gym-yours").addEventListener("click", async () => {
  const x = gym.heardTry;
  if (!x) return;
  try {
    const buf = await decode(x.url);
    playSpan(x.url, 0, buf.duration, $("gym-yours"), "you");
  } catch (e) { showError($("gym-status"), "Couldn't play it: " + e.message, "PLAY-ERROR"); }
});

$("gym-fixed").addEventListener("click", async () => {
  const x = gym.heardTry, b = $("gym-fixed");
  if (!x) return;
  busy(b, true);
  try {
    if (!x.fixed) {
      waiting($("gym-status"), "Making it…");
      const form = new FormData();
      form.append("audio", x.audio, "try.wav");
      form.append("text", x.t.example);
      form.append("voice", $("voice").value);
      form.append("mergers", mergersSetting().join(","));
      const r = await api("/api/attempt", { method: "POST", body: form });
      const c = await api(`/api/attempts/${encodeURIComponent(r.id)}/corrected`, {
        method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ fixes: ["vowels"] }),
      });
      x.fixed = c.audio_url;
      if (gym.heardTry === x) setStatus($("gym-status"), "");
    }
    const buf = await decode(x.fixed);
    if (gym.heardTry === x) playSpan(x.fixed, 0, buf.duration, b, "fixed");
  } catch (e) { if (gym.heardTry === x) showError($("gym-status"), e.message, e.code); }
  busy(b, false);
});

// How a try's vowel is found: by sound (its steady middle, any sound) or by word (the
// recognizer places the target vowel in the word you say).
const gymMode = () => gym.mode;

function showGymMode() {
  for (const b of $("gym-mode").querySelectorAll("[data-mode]")) b.setAttribute("aria-pressed", b.dataset.mode === gymMode());
}

for (const b of $("gym-mode").querySelectorAll("[data-mode]")) {
  b.addEventListener("click", () => {
    gym.mode = b.dataset.mode;
    showGymMode();
  });
}

// ---------- words and phrases: one text, record, the graphs ----------

const drill = { kind: "words", text: "", ref: null, result: null, prev: null, pendingText: null, state: {}, visit: 0 };

function fillDrillItems() {
  listDrillItems("words");
  $("drill-item").addEventListener("change", () => drillItemChanged());
  $("drill-own").addEventListener("change", () => drillText($("drill-own").value.trim()));
}

// What can be chosen at a level: what has words to say one by one (a word list) for Word,
// what has sentences for Phrase; an item with both is in both.
const hasSentence = (it) => sentencesOf(it.text).some(isSentence);
const hasWordList = (it) => sentencesOf(it.text).some((x) => !isSentence(x));
function listDrillItems(kind) {
  const sel = $("drill-item");
  sel.innerHTML = "";
  for (const g of accent.groups) {
    const its = g.items.filter(kind === "phrases" ? hasSentence : hasWordList);
    if (!its.length) continue;
    const og = document.createElement("optgroup");
    og.label = g.name;
    for (const it of its) og.append(new Option(it.title, it.id));
    sel.append(og);
  }
  sel.append(new Option("Your own words…", "own"));
}

function wordsOf(text) { return [...new Set(text.split(/[\s,.;:!?"“”()]+/).filter((w) => /\w/.test(w)))]; }
function sentencesOf(text) { return text.split(/(?<=[.?!])\s+/).map((x) => x.trim()).filter(Boolean); }
const isSentence = (x) => x.split(/\s+/).length >= 3 && (x.match(/,/g) || []).length <= 1;

// The chips under the item: its words (Words), or its sentences and the whole of it (Phrases).
function chipsOf(text) {
  if (drill.kind === "words") return wordsOf(text);
  const s = sentencesOf(text);
  return s.length > 1 ? [text, ...s] : s;
}
const chipLabel = (w, text) => (w === text ? "Whole paragraph" : w);

// Opens the Words or Phrases drill on `text`.
function practice(kind, text) {
  drill.pendingText = text;
  if (location.hash === "#/" + kind) route();
  else location.hash = "#/" + kind;
}

function openDrill(kind, start = null) {  // start: {item, own, text} to open on
  showScreen("drill");  // stops the microphone
  drill.visit += 1;  // a take still being analyzed from before is dropped
  $("drill-rec").classList.remove("recording");
  busy($("drill-rec"), false, "Record");
  $("drill-cancel").hidden = true;
  setStatus($("drill-status"), "");
  const changed = drill.kind !== kind || !$("drill-item").dataset.ready || !!start;
  if (changed) {
    // each level keeps its own choice
    drill.state[drill.kind] = { item: $("drill-item").value, own: $("drill-own").value, text: drill.text };
    listDrillItems(kind);
    const first = kind === "phrases" ? accent.groups.flatMap((g) => g.items).find((it) => hasSentence(it) && !hasWordList(it)) : null;
    const st = start || drill.state[kind] || { item: (first || accent.groups[0].items[0]).id, own: "", text: first ? sentencesOf(first.text).find(isSentence) : null };
    $("drill-item").value = st.item;
    $("drill-own").value = st.own;
    $("drill-item").dataset.ready = "1";
    drill.prefer = st.text;
    drill.text = "";
  }
  drill.kind = kind;
  for (const b of $("drill-mode").querySelectorAll("[data-mode]")) b.setAttribute("aria-pressed", b.dataset.mode === kind);
  $("drill-own").hidden = $("drill-item").value !== "own";
  if (drill.pendingText) {
    $("drill-item").value = "own";
    $("drill-own").value = drill.pendingText;
    drill.pendingText = null;
  } else if (!changed) drill.prefer = drill.text;  // the same word, but no old recording
  drill.text = "";
  drillItemChanged();
}


function drillItemChanged() {
  const own = $("drill-item").value === "own";
  $("drill-own").hidden = !own;
  const text = own ? $("drill-own").value.trim() : items[$("drill-item").value].text;
  const chips = own ? [] : chipsOf(text);
  if (chips.length > 1) {
    $("drill-words").innerHTML = chips.map((w) => `<button class="chip" data-word="${esc(w)}">${esc(chipLabel(w, text))}</button>`).join("");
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
  showSay();
  $("drill-panel").innerHTML = $("drill-zoom").innerHTML = $("drill-score").innerHTML = "";
  setStatus($("drill-status"), "");
  // the native recording first: until it's in, its button and Record wait, spinning
  const buttons = [$("drill-hear"), $("drill-rec")];
  for (const b of buttons) busy(b, !!text);
  if (!text) return;
  try {
    const r = await api("/api/reference", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ text, voice: $("voice").value }) });
    if (drill.text !== text) return;  // another text is loading: its buttons stay busy
    await decode(r.reference.audio_url);
    if (drill.text !== text) return;
    drill.ref = r.reference;
    showSay();
  } catch (e) {
    if (drill.text !== text) return;
    showError($("drill-status"), e.message, e.code);
  }
  for (const b of buttons) busy(b, false);
}

// The text to say, and once the native recording is in: in a phrase, the word the native
// speaker stresses in bold; under a word, its sounds with the stressed vowel in bold.
function showSay() {
  const ref = drill.ref, say = $("drill-say");
  say.textContent = drill.text;
  $("drill-ipa").innerHTML = "";
  if (!ref) return;
  const words = drill.text.split(/\s+/);
  if (drill.kind === "phrases" && ref.emphasis !== null && words.length === ref.transcription.length) {
    say.innerHTML = `<span>${words.map((w, i) => (i === ref.emphasis ? `<b>${esc(w)}</b>` : esc(w))).join(" ")}</span>`;
  }
  if (drill.kind === "words") {
    $("drill-ipa").innerHTML = "/" + ref.transcription.map((w) => w.map(([s, main]) => (main ? `<b>${esc(s)}</b>` : esc(s))).join("")).join(" ") + "/";
  }
}

$("drill-hear").addEventListener("click", () => {
  if (drill.ref) playSpoken(drill.ref, $("drill-hear"), "ref");
  else drillText(drill.text, true);  // it failed to load (the error is shown): try again
});

$("drill-rec").addEventListener("click", async () => {
  const btn = $("drill-rec");
  if (live) {
    btn.classList.remove("recording");
    $("drill-cancel").hidden = true;
    busy(btn, true, "Processing…");
    const take = await stopLive();
    if (take) await drillSubmit(take);
    busy(btn, false, "Record again");
    return;
  }
  if (!drill.text) return showError($("drill-status"), "Choose or type something to practice first.");
  try {
    // nothing drawn while you speak: the take is analyzed when you stop. The stream still
    // tells a silent microphone or a room with no voice in it (startLive's watchdogs).
    const onFrames = (fs, error, code) => {
      if (!fs) return showError($("drill-status"), error, code);
      if (fs.some((f) => f.f0)) shown();  // the red Stop button is the answer while you speak
    };
    await startLive({ record: true, onFrames, status: $("drill-status") });
    setStatus($("drill-status"), "");
    btn.textContent = "Stop recording"; btn.classList.add("recording");
    $("drill-cancel").hidden = false;
  } catch (e) { showError($("drill-status"), e.message, e.code); }
});

// ✕ Cancel while recording: the microphone stops and the take is dropped.
$("drill-cancel").addEventListener("click", async () => {
  if (!live) return;
  $("drill-cancel").hidden = true;
  const btn = $("drill-rec");
  btn.classList.remove("recording");
  btn.textContent = "Record";
  setStatus($("drill-status"), "");
  shown();  // the answer: Record is back
  await stopLive();
});

LAST.drill = async (take) => {
  await drillText(take.text);
  waiting($("drill-status"), `Analyzing your last take here (“${take.text}”)…`);
  await drillSubmit(take, `Your last take here (“${take.text}”): `);
};

async function drillSubmit(take, from = "") {  // from: what the take is, said before an error
  const form = new FormData();
  form.append("audio", take.blob, take.name);
  form.append("text", drill.text);
  form.append("voice", $("voice").value);
  form.append("mergers", mergersSetting().join(","));
  const visit = drill.visit, text = drill.text;
  setStatus($("drill-status"), "");  // the button says Processing
  try {
    const r = await api("/api/attempt", { method: "POST", body: form });
    saveTake("drill", { blob: take.blob, name: take.name, text });  // only takes that worked
    await Promise.all([decode(r.reference.audio_url), decode(r.you.audio_url)]);
    if (visit !== drill.visit || text !== drill.text) return;  // left, or chose another text
    drill.prev = drill.result;
    drill.result = r;
    setStatus($("drill-status"), "");
    renderDrill();
  } catch (e) {
    if (visit === drill.visit && text === drill.text) showError($("drill-status"), from + e.message, e.code);
  }
}

// The graphs that matter at this level (their drawing: index.html).
// Draws the take. Redrawn (a resize, a new theme) where you were: the page keeps its scroll.
function renderDrill() {
  if (!drill.result) return;
  const scrollY = window.scrollY;
  palette();
  result = drill.result;
  ghost = drill.prev && drill.prev.text === drill.result.text ? drill.prev : null;
  view.word = null;
  axes = [];
  const panel = $("drill-panel");
  panel.innerHTML = "";
  // the Lab (lab.js): the timeline, then the parts of the accent, one at a time (a side bar
  // on a wide screen)
  const top = document.createElement("div");
  top.className = "drill-part";
  panel.append(top);
  timeline(top);
  const board = document.createElement("div");
  board.className = "drill-part";
  panel.append(board);
  scoreboard(board);
  const body = document.createElement("div");
  body.className = "lab-body";
  panel.append(body);
  const nav = document.createElement("div"), main = document.createElement("div");
  nav.id = "lab-nav";
  main.id = "lab-main";
  body.append(nav, main);
  ghost = null;
  bindPlays(panel);
  drawParts();  // lab.js: binds its own plays
  drawZoom();
  drawDrillScore();
  window.scrollTo(0, scrollY);
}

// ---------- phrases: intonation, rhythm and stress ----------

// Both speakers' prosody (prosody.py), or a note to record again for a take analyzed before it.
function prosodyOf(panel) {
  const p = result.comparison.prosody;
  if (!p) panel.insertAdjacentHTML("beforeend", `<p class="small muted">Record the phrase again to see this.</p>`);
  return p;
}

// One row per speaker, each from its first word to its last, stretched to the same width (so
// they are compared at the same speed). rows(draw) calls draw(who, x, y0) for each.
function speakerRows(W, H, gap, draw) {
  let s = "";
  [["ref", result.reference, "native speaker"], ["you", result.you, "you"]].forEach(([who, rec, name], k) => {
    const ph = rec.analysis.phones.filter((p) => p.word_index >= 0), t0 = ph[0].start, t1 = ph.at(-1).end;
    const x = (t) => 8 + (t - t0) / (t1 - t0) * (W - 16), y0 = k * (H + gap);
    s += `<text x="0" y="${y0 + 13}" class="muted-t" style="fill:${C[who]};font-weight:700">${name}</text>`;
    s += draw(who, x, y0 + 22);
  });
  return s;
}

const wordsAt = (sylls) => sylls.filter((s, i) => !i || s.word_index !== sylls[i - 1].word_index);

// Intonation: pitch only. Each strong syllable a dot at its highest pitch, the nucleus (the last
// strong one) a ring; after it, in a statement, the pitch falls to the bottom of the voice.
function tune(panel) {
  header(panel, "Pitch of the strong syllables");
  const p = prosodyOf(panel);
  if (!p) return;
  const W = width(panel), H = 130, top = 12, bottom = -6, Y = (st, y0) => y0 + (top - Math.max(bottom, Math.min(top, st))) / (top - bottom) * H;
  const svg = speakerRows(W, H + 30, 26, (who, x, y0) => {
    const rec = who === "ref" ? result.reference : result.you, pr = p[who === "ref" ? "reference" : "you"], med = rec.analysis.median_f0;
    let s = `<line x1="0" x2="${W}" y1="${Y(0, y0)}" y2="${Y(0, y0)}" stroke="${C.line}"/>`;
    let d = "", last = -1;
    for (const [t, f] of rec.analysis.pitch) {
      d += `${t - last > 0.03 ? "M" : "L"}${x(t).toFixed(1)},${Y(12 * Math.log2(f / med), y0).toFixed(1)}`;
      last = t;
    }
    s += `<path d="${d}" fill="none" stroke="${C[who]}" stroke-width="2.6" stroke-linejoin="round" stroke-linecap="round"/>`;
    let room = -Infinity;  // where the last label above ended: a label that would touch it goes below
    pr.syllables.forEach((sy, i) => {
      if (!sy.strong || !sy.peak) return;
      const cx = x(sy.peak[0]), cy = Y(sy.peak[1], y0), nucleus = i === pr.nucleus;
      const word = sy.word.toLowerCase().replace(/[.,;:!?]/g, ""), half = word.length * 3.8 + 4, below = cx - half < room;
      if (!below) room = cx + half;
      s += nucleus ? `<circle cx="${cx}" cy="${cy}" r="9" fill="${C.bg}" stroke="${C[who]}" stroke-width="3"/>` : `<circle cx="${cx}" cy="${cy}" r="5.5" fill="${C[who]}"/>`;
      s += `<g class="hit" data-word="${sy.word_index}" data-who="${who}"><title>Play “${esc(sy.word)}”</title><text x="${cx}" y="${below ? cy + 24 : cy - 14}" text-anchor="middle" style="font-size:13px;font-weight:${nucleus ? 800 : 500};fill:${C[who]}">${esc(word)}</text></g>`;
    });
    return s;
  });
  const fall = (pr) => pr.fall === null ? null : -pr.fall;
  const [rf, yf] = [fall(p.reference), fall(p.you)];
  const say = (f) => f === null ? "couldn't be measured (no pitch at the end: creaky voice?)" : f >= 0.5 ? `falls ${f.toFixed(1)} semitones` : f <= -0.5 ? `rises ${(-f).toFixed(1)} semitones` : "stays level";
  const nucleusWord = (pr) => pr.nucleus === null ? "" : pr.syllables[pr.nucleus].word.replace(/[.,;:!?]/g, "");
  const advice = rf !== null && yf !== null && rf - yf >= 1.5 ? " Let your voice fall further after it, to the bottom of your voice." : "";
  panel.insertAdjacentHTML("beforeend", `<svg width="${W}" height="${2 * (H + 30) + 26 + 8}">${svg}</svg>
    <p class="small">After the nucleus, “${esc(nucleusWord(p.reference))}”, the native speaker's pitch ${say(rf)}; yours ${say(yf)}.${advice}</p>
    <p class="small muted">Dots: the strong syllables, each at its highest pitch; ring: the nucleus, the last strong syllable. In a statement each strong syllable is usually a little lower than the one before, and the pitch falls after the nucleus. Tap a word to hear it.</p>`);
}

// Rhythm: each syllable from its vowel to the next one's; strong ones in color, weak ones gray.
// In English the weak vowels between strong ones are said quickly.
function beats(panel) {
  header(panel, "Syllable lengths");
  const p = prosodyOf(panel);
  if (!p) return;
  const W = width(panel), H = 34;
  const svg = speakerRows(W, H + 40, 20, (who, x, y0) => {
    const sy = p[who === "ref" ? "reference" : "you"].syllables;
    let s = "";
    sy.forEach((a, i) => {
      const end = i + 1 < sy.length ? sy[i + 1].start : a.end, h = a.strong ? H : H * 0.45, x0 = x(a.start), x1 = Math.max(x0 + 2, x(end) - 2);
      s += `<rect x="${x0}" y="${y0 + (H - h) / 2}" width="${x1 - x0}" height="${h}" rx="4" fill="${a.strong ? C[who] : C.line}"/>`;
    });
    let room = -Infinity, row = 0;  // a word that would touch the one before goes a line lower
    for (const a of wordsAt(sy)) {
      const word = a.word.toLowerCase().replace(/[.,;:!?]/g, ""), x0 = x(a.start);
      row = x0 < room && row === 0 ? 1 : 0;
      if (!row) room = x0 + word.length * 7 + 4;
      s += `<g class="hit" data-word="${a.word_index}" data-who="${who}"><title>Play “${esc(a.word)}”</title><text x="${x0}" y="${y0 + H + 16 + 13 * row}" class="muted-t" style="font-size:12px">${esc(word)}</text></g>`;
    }
    return s;
  });
  const [r, y] = [p.reference.squeeze, p.you.squeeze];
  const pct = (v) => `${Math.round(100 * v)}%`;
  const verdict = r === null || y === null ? "" : y - r >= 0.1
    ? " Yours are longer: say the weak syllables more quickly, squeezed between the strong ones."
    : y - r <= -0.1 ? " Yours are even shorter than the native speaker's." : " About as short as the native speaker's.";
  panel.insertAdjacentHTML("beforeend", `<svg width="${W}" height="${2 * (H + 40) + 20 + 22}">${svg}</svg>
    ${r !== null && y !== null ? `<p class="small">A weak vowel lasts ${pct(r)} of a strong one for the native speaker, ${pct(y)} for you.${verdict}</p>` : ""}
    <p class="small muted">Colored: the strong syllables (the stressed syllable of each content word); gray: the weak ones. Each speaker from the first word to the last, so you are compared at the same speed. Tap a word to hear it.</p>`);
}

// Above the graphs: the take with timing, pitch and vowels set to the native speaker's, to
// hear next to yours. (The score is the Lab's, lab.js.)
async function drawDrillScore() {
  const box = $("drill-score"), r = drill.result;
  if (r.bench) {  // a bench speaker's take (bench.js)
    box.innerHTML = `<div class="card score"><p class="small muted">A bench speaker's take: corrected playback isn't made for it.</p>
      <span class="plays"><button class="y" id="drill-p-you">▶ ${esc(r.bench.speaker)}</button></span></div>`;
    $("drill-p-you").addEventListener("click", () => playSpoken(r.you, $("drill-p-you"), "you"));
    return;
  }
  box.innerHTML = `<div class="card score"><h4 style="margin:0 0 6px">Corrected</h4>
    <p class="small muted" style="margin:0 0 6px">Your take with its timing, pitch and vowels set to the native speaker's.</p>
    <span class="plays"><button class="y" id="drill-p-you">▶ You</button><button class="secondary" id="drill-p-fixed">▶ You, corrected</button></span>
    <div id="drill-fix-status" class="status small"></div></div>`;
  $("drill-p-you").addEventListener("click", () => playSpoken(r.you, $("drill-p-you"), "you"));
  $("drill-p-fixed").addEventListener("click", async () => {
    const b = $("drill-p-fixed");
    busy(b, true);
    waiting($("drill-fix-status"), "Making it…");
    try {
      const { audio_url } = await api(`/api/attempts/${encodeURIComponent(r.id)}/corrected`, {
        method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ fixes: ["duration", "intonation", "vowels"] }),
      });
      setStatus($("drill-fix-status"), "");
      busy(b, false);
      if (drill.result === r) await playAll(audio_url, b, "fixed");
    } catch (e) { busy(b, false); showError($("drill-fix-status"), e.message, e.code); }
  });
}

async function playAll(url, button, who) {
  try {
    const buf = await decode(url);
    playSpan(url, 0, buf.duration, button, who);
  } catch (e) { showError($("drill-fix-status"), "Couldn't play it: " + e.message, "PLAY-ERROR"); }
}

// A recording from its first word to its last.
function playSpoken(rec, button, who) {
  const ph = rec.analysis.phones.filter((p) => p.word_index >= 0);
  const a = ph.length ? ph[0].start - 0.1 : 0, b = ph.length ? ph.at(-1).end + 0.1 : buffers[rec.audio_url].duration;
  playSpan(rec.audio_url, a, b, button, who);
}

// Sentence stress: the word each of you makes stand out (the pitch moves most on it), in bold;
// tap it to hear it.
function sentenceStress(panel) {
  header(panel, "Sentence stress");
  let words = [];  // as aligned; as written if they match
  for (const p of result.reference.analysis.phones) if (p.word_index >= 0) words[p.word_index] = p.word;
  const written = result.text.split(/\s+/);
  if (written.length === words.length) words = written;
  const ref = result.reference.emphasis, you = result.you.emphasis;
  const line = (who, k, col) => `<p style="margin:4px 0;font-size:1.2rem"><span class="muted small" style="display:inline-block;width:4.5em">${who === "ref" ? "Native" : "You"}</span>` +
    words.map((w, i) => (i === k ? `<b class="hit" data-word="${i}" data-who="${who}" style="color:${col};cursor:pointer">${esc(w)}</b>` : esc(w))).join(" ") + `</p>`;
  const say = ref === null ? "The native speaker stresses no one word clearly here."
    : you === null ? `None of your words stands out: the native speaker stresses “${esc(words[ref])}”.`
    : you === ref ? "✓ The same word as the native speaker."
    : `You stress “${esc(words[you])}”; the native speaker stresses “${esc(words[ref])}”.`;
  panel.insertAdjacentHTML("beforeend", line("ref", ref, C.ref) + line("you", you, C.you) + `<p class="small${you === ref && ref !== null ? " ontarget" : " muted"}">${say}</p>`);
}

// Zooming in: from a phrase to one of its words (Words), from a word to one of its vowels
// (Vowels or Diphthongs).
async function drawZoom() {
  const box = $("drill-zoom"), r = drill.result;
  let links;
  if (drill.kind === "phrases") {
    links = wordsOf(r.text).map((w) => [w, () => practice("words", w)]);
  } else {
    const setup = await getSetup().catch(() => null);
    if (!setup || drill.result !== r) return;
    const of = new Map(setup.targets.map((t) => [t.ipa, t]));
    const vowels = [...new Set(r.comparison.pairs.filter((p) => p.vowel && of.has(p.ipa)).map((p) => p.ipa))];
    links = vowels.map((v) => [`<span class="ipa">/${esc(v)}/</span> as in ${esc(of.get(v).example)}`, () => openTarget(of.get(v))]);
  }
  if (!links.length) return;
  box.innerHTML = `<span class="muted small">${drill.kind === "phrases" ? "Practice a word" : "Practice a sound"}</span>` +
    links.map(([label], i) => `<button class="chip" data-zoom="${i}">${drill.kind === "phrases" ? esc(label) : label} →</button>`).join("");
  for (const b of box.querySelectorAll("[data-zoom]")) b.addEventListener("click", links[Number(b.dataset.zoom)][1]);
}

// A take that wasn't recorded here (a bench speaker's, your accent test's) in the Lab, as if
// just recorded: the timeline, the scores, the parts. `back`: [label, what it reopens].
async function openInLab(d, back) {
  await Promise.all([decode(d.reference.audio_url), decode(d.you.audio_url)]);
  showScreen("drill");
  drill.visit += 1;
  // the Lab's picker set to this text, so it stays consistent when you move on from here
  drill.state[drill.kind] = { item: $("drill-item").value, own: $("drill-own").value, text: drill.text };
  drill.kind = "phrases";
  listDrillItems("phrases");
  const same = Object.values(items).find((it) => it.text === d.text && hasSentence(it));
  $("drill-item").value = same ? same.id : "own";
  $("drill-own").value = same ? "" : d.text;
  $("drill-own").hidden = !!same;
  $("drill-item").dataset.ready = "1";
  for (const b of $("drill-mode").querySelectorAll("[data-mode]")) b.setAttribute("aria-pressed", b.dataset.mode === "phrases");
  drill.text = d.text;
  drill.ref = d.reference;
  drill.prev = null;
  drill.result = d;
  $("drill-say").textContent = d.text;
  $("drill-ipa").innerHTML = "";
  $("drill-words").innerHTML = "";
  setStatus($("drill-status"), "");
  $("drill-status").insertAdjacentHTML("beforeend", `<p class="small"><button class="link" id="drill-back">↩ ${esc(back[0])}</button></p>`);
  $("drill-back").addEventListener("click", back[1]);
  renderDrill();
}

function openTarget(t) {
  gym.want = t.ipa;
  location.hash = t.diphthong ? "#/diphthongs" : "#/vowels";
}

