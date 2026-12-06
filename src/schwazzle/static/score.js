// The accent score: how much the classifier hears the target accent, what moves it, and its
// history. Measured by the server (score.py); this only draws it.

const scores = {};  // attempt id -> promise of its score
function getScore(id) {
  scores[id] ||= api(`/api/attempts/${encodeURIComponent(id)}/score`, { method: "POST" })
    .catch((e) => { delete scores[id]; throw e; });
  return scores[id];
}

const pct = (p) => Math.round(p * 100);

// A card for one attempt: the score on a 0-100 scale against the native voice (and your
// previous take, if given), then what changes it.
async function scoreCard(box, r, previous = null) {
  palette();
  box.innerHTML = `<div class="card"><h3>Accent score</h3><p class="muted small" style="margin:0">Measuring how American you sound (a few seconds)…</p></div>`;
  let s, before = null;
  try {
    s = await getScore(r.id);
    if (previous) before = await getScore(previous.id).catch(() => null);
  } catch (e) {
    box.innerHTML = "";
    return;  // no classifier on this server, or it failed: the rest of the page is unaffected
  }
  if (!box.isConnected) return;
  const target = s.target;
  const change = before ? pct(s.you) - pct(before.you) : null;
  box.innerHTML = `<div class="card score">
    <h3>Accent score: <span style="color:${C.you}">${pct(s.you)}% ${esc(target)}</span>${change === null ? "" : ` <span class="small ${change > 0 ? "ontarget" : "muted"}">${change > 0 ? "▲ +" : change < 0 ? "▼ " : "= "}${change ? change : ""}${change ? " since your last take" : "same as your last take"}</span>`}</h3>
    <p class="muted small" style="margin:0 0 6px">How much a speech classifier (trained on speakers of 28 accents of English) hears ${esc(target)} English in this take. The native voice saying the same text scores ${pct(s.reference)}%. One take's score moves a few points by chance; the trend over takes is what counts.</p>
    ${gauge(s, before)}
    ${fixesChart(s, r)}
    ${wordsChart(s, r)}
  </div>`;
  for (const b of box.querySelectorAll("[data-fix]")) b.addEventListener("click", () => playFix(r, b.dataset.fix, b));
  bindPlays(box);
}

function gauge(s, before) {
  const W = 600, H = 58, x = (p) => 10 + p * (W - 20);
  const mark = (p, col, text, y, anchor = "middle") => `<circle cx="${x(p)}" cy="24" r="7" fill="${col}"/><text x="${x(p)}" y="${y}" text-anchor="${anchor}" style="fill:${col};font-weight:600">${text}</text>`;
  let g = `<rect x="10" y="20" width="${W - 20}" height="8" rx="4" fill="${C.meter}"/>
    <text x="10" y="54" class="muted-t">0%</text><text x="${W - 10}" y="54" text-anchor="end" class="muted-t">100%</text>`;
  if (before) g += `<circle cx="${x(before.you)}" cy="24" r="6" fill="none" stroke="${C.you}" stroke-dasharray="2 2"/><line x1="${x(before.you)}" x2="${x(s.you)}" y1="24" y2="24" stroke="${C.you}" stroke-width="2" opacity=".5"/>`;
  g += mark(s.reference, C.ref, `native ${pct(s.reference)}%`, 12, s.reference > 0.85 ? "end" : "middle");
  g += mark(s.you, C.you, `you ${pct(s.you)}%`, 50);
  return `<svg viewBox="0 0 ${W} ${H}" height="${H}" style="max-width:${W}px">${g}</svg>`;
}

// What moves it: your recording with its rhythm, its intonation, or both set to the native
// speaker's, scored again; each bar is the change in points, with a button to hear it.
function fixesChart(s, r) {
  const rows = [["duration", "Duration & rhythm like the native speaker's"], ["intonation", "Intonation like the native speaker's"], ["duration+intonation", "Both"]]
    .filter(([k]) => k in s.fixes);
  if (!rows.length) return "";
  const W = 600, rowH = 30, labelW = 290, mid = labelW + (W - labelW) / 2, scale = (W - labelW) / 2 / 0.5;  // ±50 points
  let g = `<line x1="${mid}" x2="${mid}" y1="0" y2="${rows.length * rowH}" stroke="${C.axis}"/>`;
  rows.forEach(([k, name], i) => {
    const d = s.fixes[k], y = i * rowH, w = Math.min(W - labelW, Math.abs(d) * scale);
    g += `<text x="0" y="${y + 19}">${esc(name)}</text>
      <rect x="${d >= 0 ? mid : mid - w}" y="${y + 6}" width="${Math.max(2, w)}" height="${rowH - 12}" rx="3" fill="${d >= 0 ? "#1a7f37" : C.bad}"/>
      <text x="${d >= 0 ? mid + w + 6 : mid - w - 6}" y="${y + 19}" text-anchor="${d >= 0 ? "start" : "end"}" class="${d >= 0 ? "" : "bad-t"}" style="font-weight:600">${d >= 0 ? "+" : "−"}${Math.abs(pct(d))}</text>`;
  });
  return `<h4 style="margin:14px 0 2px">What moves it</h4>
    <p class="muted small" style="margin:0 0 6px">Your own recording with one aspect set to the native speaker's (resynthesised), scored again: the bar is the change in points. The biggest gain is the aspect to work on first.</p>
    <svg viewBox="0 0 ${W} ${rows.length * rowH}" height="${rows.length * rowH}" style="max-width:${W}px">${g}</svg>
    <span class="plays">${rows.map(([k, name]) => `<button class="secondary" data-fix="${k}">▶ ${esc(k === "duration+intonation" ? "Both" : name.split(" like")[0])}</button>`).join("")}</span>`;
}

// Words: shaded by how much more foreign each sounds than your other words (score rises
// more without it).
function wordsChart(s, r) {
  if (!s.words.length) return "";
  const max = Math.max(0.05, ...s.words.map((w) => Math.abs(w.change)));
  return `<h4 style="margin:14px 0 2px">Which words</h4>
    <p class="muted small" style="margin:0 0 6px">Red: the classifier hears this word as more foreign than your others (you score higher without it); green: less. Tap to hear it.</p>
    <div class="chips">${s.words.map((w) => {
      const v = w.change / max, col = v > 0 ? C.bad : "#1a7f37", strength = Math.round(Math.min(1, Math.abs(v)) * 70);
      return `<button class="chip" data-word="${w.index}" data-who="you" style="background:color-mix(in srgb, ${col} ${strength}%, ${C.field});${strength > 40 ? `color:${C.on_accent};` : ""}" title="${w.change > 0 ? "+" : "−"}${Math.abs(pct(w.change))} points without it, compared with your other words">${esc(w.word)}</button>`;
    }).join("")}</div>`;
}

async function playFix(r, fix, button) {
  try {
    const { audio_url } = await api(`/api/attempts/${encodeURIComponent(r.id)}/corrected`, {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ fixes: fix.split("+") }),
    });
    await decode(audio_url);
    playSpan(audio_url, 0, buffers[audio_url].duration, button, "fixed");
  } catch (e) { /* the button just does nothing */ }
}

// ---------- history ----------

// Every scored take, oldest first, as dots; the line is the average of the last five, so a
// lucky or unlucky take doesn't hide the trend. Dashed: the native voice's average.
async function historyChart(box, { text = null } = {}) {
  palette();
  let all;
  try { all = await api("/api/history"); } catch { return; }
  const hs = text ? all.filter((h) => h.text === text) : all;
  if (hs.length < 2) { box.innerHTML = ""; return; }
  const W = Math.max(300, Math.min(width(box), 860)), H = 170, padL = 40, padB = 22, padT = 10, padR = 10;
  const X = (i) => padL + (hs.length === 1 ? 0 : i / (hs.length - 1)) * (W - padL - padR);
  const Y = (p) => padT + (1 - p) * (H - padT - padB);
  let g = "";
  for (const p of [0, 0.25, 0.5, 0.75, 1]) g += `<line x1="${padL}" x2="${W - padR}" y1="${Y(p)}" y2="${Y(p)}" stroke="${C.grid}"/><text x="${padL - 6}" y="${Y(p) + 4}" text-anchor="end" class="muted-t">${pct(p)}%</text>`;
  const native = hs.reduce((a, h) => a + h.reference, 0) / hs.length;
  g += `<line x1="${padL}" x2="${W - padR}" y1="${Y(native)}" y2="${Y(native)}" stroke="${C.ref}" stroke-dasharray="5 4"/><text x="${W - padR}" y="${Y(native) - 4}" text-anchor="end" style="fill:${C.ref}">native voice</text>`;
  const avg = hs.map((_, i) => { const w = hs.slice(Math.max(0, i - 4), i + 1); return w.reduce((a, h) => a + h.you, 0) / w.length; });
  g += `<polyline points="${avg.map((v, i) => `${X(i)},${Y(v)}`).join(" ")}" fill="none" stroke="${C.you}" stroke-width="3" stroke-linejoin="round"/>`;
  hs.forEach((h, i) => { g += `<circle cx="${X(i)}" cy="${Y(h.you)}" r="3.5" fill="${C.you}" opacity=".55"><title>${esc(h.text.slice(0, 60))}: ${pct(h.you)}%</title></circle>`; });
  g += `<text x="${padL}" y="${H - 4}" class="muted-t">first take</text><text x="${W - padR}" y="${H - 4}" text-anchor="end" class="muted-t">latest</text>`;
  box.innerHTML = `<div class="card"><h3>Your accent score over time${text ? " for this text" : ""}</h3>
    <div class="legend"><span><i style="background:${C.you};opacity:.55"></i>each take</span><span><i style="background:${C.you}"></i>average of the last five</span><span><i style="background:${C.ref}"></i>native voice, same texts</span></div>
    <svg viewBox="0 0 ${W} ${H}" height="${H}" style="max-width:${W}px">${g}</svg></div>`;
}
