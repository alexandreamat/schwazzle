// The accent score card (the score itself: scoring.py, in each attempt's grade).

// A card for one attempt: the accent score (scoring.py, fitted to American listeners), with
// your previous take's, if given.
async function scoreCard(box, r, previous = null) {
  palette();
  const g = r.grade;
  if (!g) { box.innerHTML = ""; return; }
  const before = previous?.grade ? { score: Math.round(previous.grade.score) } : null;
  const s = { score: Math.round(g.score) }, change = before ? s.score - before.score : null;
  box.innerHTML = `<div class="card score">
    <h3>Accent score: <span style="color:${C.you}">${s.score}%</span><span class="muted small"> native</span>${change ? ` <span class="small ${change > 0 ? "ontarget" : "muted"}">${change > 0 ? "▲ +" : "▼ "}${Math.abs(change)}</span>` : ""}</h3>
    ${gauge(s, before)}
    <p class="small muted">As American listeners would rate it. Its makeup, part by part: the Lab.</p>
  </div>`;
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
