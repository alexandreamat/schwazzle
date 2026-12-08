// The accent score: how much the classifier hears the target accent, against the native
// voice, and what moves it. Measured by the server (score.py); this only draws it.

const scores = {};  // attempt id -> promise of its score
function getScore(id) {
  scores[id] ||= api(`/api/attempts/${encodeURIComponent(id)}/score`, { method: "POST" })
    .catch((e) => { delete scores[id]; throw e; });
  return scores[id];
}

// A card for one attempt: the score with the native voice at 100 (and your previous take,
// if given), the accents heard, then what changes it.
async function scoreCard(box, r, previous = null) {
  palette();
  box.innerHTML = `<div class="card"><h3>Accent score <span class="muted small">measuring…</span></h3></div>`;
  let s, before = null;
  try {
    s = await getScore(r.id);
    if (previous) before = await getScore(previous.id).catch(() => null);
  } catch (e) {
    box.innerHTML = "";
    return;  // no classifier on this server, or it failed: the rest of the page is unaffected
  }
  if (!box.isConnected) return;
  const change = before ? s.score - before.score : null;
  box.innerHTML = `<div class="card score">
    <h3>Accent score: <span style="color:${C.you}">${s.score}</span><span class="muted small"> / 100 native</span>${change ? ` <span class="small ${change > 0 ? "ontarget" : "muted"}">${change > 0 ? "▲ +" : "▼ "}${Math.abs(change)}</span>` : ""}</h3>
    ${gauge(s, before)}
    ${accentsChart(s.accents, s.target)}
    ${gapChart(s.gap)}
    ${fixesChart(s.fix_points, true)}
    ${wordsChart(s)}
  </div>`;
  for (const b of box.querySelectorAll("[data-fix]")) b.addEventListener("click", () => playFix(r, b.dataset.fix, b));
  bindPlays(box);
}

function gauge(s, before) {
  const W = 600, H = 58, x = (v) => 10 + Math.min(100, v) / 100 * (W - 20);
  const mark = (v, col, text, y, anchor = "middle") => `<circle cx="${x(v)}" cy="24" r="7" fill="${col}"/><text x="${x(v)}" y="${y}" text-anchor="${anchor}" style="fill:${col};font-weight:600">${text}</text>`;
  let g = `<rect x="10" y="20" width="${W - 20}" height="8" rx="4" fill="${C.meter}"/><text x="10" y="54" class="muted-t">0</text>`;
  if (before) g += `<circle cx="${x(before.score)}" cy="24" r="6" fill="none" stroke="${C.you}" stroke-dasharray="2 2"/><line x1="${x(before.score)}" x2="${x(s.score)}" y1="24" y2="24" stroke="${C.you}" stroke-width="2" opacity=".5"/>`;
  g += mark(100, C.ref, "native", 12, "end");
  g += mark(s.score, C.you, "you", 50, s.score > 92 ? "end" : "middle");
  return `<svg viewBox="0 0 ${W} ${H}" height="${H}" style="max-width:${W}px">${g}</svg>`;
}

// The accents the classifier hears, most likely first; the target in the native colour.
function accentsChart(accents, target) {
  if (!accents || !accents.length) return "";
  const W = 600, rowH = 26, labelW = 160, max = accents[0][1];
  let g = "";
  accents.forEach(([a, p], i) => {
    const y = i * rowH, w = Math.max(2, p / max * (W - labelW - 10)), col = a === target ? C.ref : C.axis;
    g += `<text x="0" y="${y + 17}"${a === target ? ` style="fill:${C.ref};font-weight:600"` : ""}>${esc(a)}</text><rect x="${labelW}" y="${y + 5}" width="${w}" height="${rowH - 10}" rx="3" fill="${col}"/>`;
  });
  return `<h4 style="margin:14px 0 4px">Heard as</h4><svg viewBox="0 0 ${W} ${accents.length * rowH}" height="${accents.length * rowH}" style="max-width:${W}px">${g}</svg>`;
}

// The points between you and the native voice: how many timing, pitch and vowels set to the
// native speaker's win back together, and how many are left (consonants, voice quality).
function gapChart(gap) {
  if (!gap || gap.points <= 0) return "";
  const W = 600, H = 30, won = Math.max(0, gap.explained), left = Math.max(0, gap.left), total = Math.max(1, won + left);
  const x = (v) => v / total * W;
  const label = (x0, w, text, col) => w > 70 ? `<text x="${x0 + w / 2}" y="20" text-anchor="middle" style="fill:${col};font-weight:600">${text}</text>` : "";
  const g = `<rect x="0" y="4" width="${x(won)}" height="22" rx="3" fill="#1a7f37"/>${label(0, x(won), won, C.on_accent)}
    <rect x="${x(won)}" y="4" width="${x(left)}" height="22" rx="3" fill="${C.meter}"/>${label(x(won), x(left), left, C.fg)}`;
  const resynth = Math.abs(gap.resynthesis) >= 2
    ? ` Resynthesis on its own ${gap.resynthesis > 0 ? "adds" : "costs"} ${Math.abs(gap.resynthesis)}, counted in neither.` : "";
  const lost = gap.explained < 0 ? " (here they lose points)" : "";
  return `<h4 style="margin:14px 0 4px">Where the missing ${gap.points} points are</h4>
    <svg viewBox="0 0 ${W} ${H}" height="${H}" style="max-width:${W}px">${g}</svg>
    <div class="legend"><span><i style="background:#1a7f37"></i>timing, pitch and vowels: ${gap.explained}${lost}</span><span><i style="background:${C.meter}"></i>left: consonants and voice quality, ${left}</span></div>
    <p class="small muted">With all three set to the native speaker's, your recording wins back the green part; what is left is in what resynthesis can't change.${resynth}</p>`;
}

// What moves it: your recording with its rhythm, its intonation or its vowels set to the
// native speaker's, and all three, scored again; each bar is the change in points, with a
// button to hear it if `playable`.
const FIX_ROWS = [["duration", "Duration & rhythm"], ["intonation", "Intonation"], ["vowels", "Vowels"], ["duration+intonation+vowels", "All three"]];
function fixesChart(fixPoints, playable) {
  const rows = FIX_ROWS.filter(([k]) => fixPoints && k in fixPoints);
  if (!rows.length) return "";
  const W = 600, rowH = 30, labelW = 170, mid = labelW + (W - labelW) / 2, scale = (W - labelW) / 2 / 50;  // ±50 points
  let g = `<line x1="${mid}" x2="${mid}" y1="0" y2="${rows.length * rowH}" stroke="${C.axis}"/>`;
  rows.forEach(([k, name], i) => {
    const d = fixPoints[k], y = i * rowH, w = Math.min((W - labelW) / 2, Math.abs(d) * scale);
    g += `<text x="0" y="${y + 19}">${esc(name)}</text>
      <rect x="${d >= 0 ? mid : mid - w}" y="${y + 6}" width="${Math.max(2, w)}" height="${rowH - 12}" rx="3" fill="${d >= 0 ? "#1a7f37" : C.bad}"/>
      <text x="${d >= 0 ? mid + w + 6 : mid - w - 6}" y="${y + 19}" text-anchor="${d >= 0 ? "start" : "end"}" class="${d >= 0 ? "" : "bad-t"}" style="font-weight:600">${d >= 0 ? "+" : "−"}${Math.abs(d)}</text>`;
  });
  return `<h4 style="margin:14px 0 4px">Set to the native speaker's</h4>
    <svg viewBox="0 0 ${W} ${rows.length * rowH}" height="${rows.length * rowH}" style="max-width:${W}px">${g}</svg>
    ${playable ? `<span class="plays">${rows.map(([k, name]) => `<button class="secondary" data-fix="${k}">▶ ${esc(name)}</button>`).join("")}</span>` : ""}`;
}

// Words: shaded by how much more foreign each sounds than your other words (the score rises
// more without it).
function wordsChart(s) {
  if (s.words.length < 2) return "";
  const max = Math.max(5, ...s.words.map((w) => Math.abs(w.points)));
  return `<h4 style="margin:14px 0 4px">Words</h4>
    <div class="legend"><span><i style="background:${C.bad}"></i>less native than your others</span><span><i style="background:#1a7f37"></i>more native</span></div>
    <div class="chips">${s.words.map((w) => {
      const v = w.points / max, col = v > 0 ? C.bad : "#1a7f37", strength = Math.round(Math.min(1, Math.abs(v)) * 70);
      return `<button class="chip" data-word="${w.index}" data-who="you" style="background:color-mix(in srgb, ${col} ${strength}%, ${C.field});${strength > 40 ? `color:${C.on_accent};` : ""}">${esc(w.word)}</button>`;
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
