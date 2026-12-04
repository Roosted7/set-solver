// Checks a learn-mode soak run: the referee's recorded rounds (window.__learn.log()) against the
// simulator's ground truth (window.__sim.truth()). Used by referee_soak_node.mjs and sim_soak.mjs.
//
// analyze({ results, events, truth, roundNo, state, graceMs }) -> { ok, problems[], stats }

const fmt = x => (x == null ? '-' : Number.isFinite(x) ? +x.toFixed(3) : x);
const q = (a, p) => { if (!a.length) return null; const s = [...a].sort((x, y) => x - y); return s[Math.min(s.length - 1, Math.floor(p * s.length))]; };

export function analyze({ results, events = [], truth = [], roundNo, state, graceMs = 450, closeMs = 400 }) {
  const problems = [];
  const bad = (msg, r) => problems.push(r ? `round ${r.no}: ${msg}` : msg);

  // 1. every round recorded exactly once
  const nos = results.map(r => r.no);
  if (new Set(nos).size !== nos.length) bad('a round was recorded twice');
  const races = events.filter(e => e.type === 'race').length;
  const open = state === 'race' ? 1 : 0;
  if (roundNo != null && roundNo !== results.length + open) bad(`rounds started ${roundNo}, recorded ${results.length}, open ${open}`);
  for (let i = 1; i <= (roundNo ?? 0); i++) if (!nos.includes(i) && !(open && i === roundNo)) bad(`round ${i} never recorded`);

  // 2. outcomes
  const by = {};
  for (const r of results) { const k = `${r.winner}/${r.how}`; by[k] = (by[k] || 0) + 1; }
  const scored = results.filter(r => r.winner === 'player' || r.winner === 'app');
  const appRate = scored.length ? scored.filter(r => r.winner === 'app').length / scored.length : null;

  // 3. RoundResult sanity
  for (const r of results) {
    const isNum = x => typeof x === 'number' && Number.isFinite(x);
    if (r.winner === 'player') {
      if (!isNum(r.playerT) || r.playerT < 0) bad(`player win without playerT (${r.playerT})`, r);
      if (!r.takenSet || r.takenSet.length !== 3) bad('player win without takenSet', r);
      if (r.appCalledT != null) bad('player win with appCalledT', r);
    }
    if (r.how === 'call') {
      if (!isNum(r.appCalledT)) bad('call without appCalledT', r);
      if (r.appCalledT + 1e-6 < r.appT) bad(`app called at ${r.appCalledT} before its time ${r.appT}`, r);
      if (r.winner === 'app' && !isNum(r.censorT)) bad('app win without censorT', r);
    }
    for (const h of r.hintsShown || []) {
      if (r.appCalledT != null && h.t >= r.appCalledT) bad(`hint at ${h.t} not before the call ${r.appCalledT}`, r);
      if (h.t >= r.appT + 1e-6) bad(`hint at ${h.t} after the app's planned time ${r.appT}`, r);
    }
    if (r.noSet && r.winner !== 'none') bad(`no-set board scored for ${r.winner}`, r);
  }

  // 4. against the ground truth: the first thing the (simulated) player did on this board
  const lagErr = [], verdict = { agree: 0, disagree: 0, close: 0 }, disagreements = [];
  const used = new Set();
  for (const r of results) {
    if (r.how === 'abandoned') continue;
    const tb = truth.map((b, i) => [b, i]).filter(([b, i]) => !used.has(i) && b.key === r.key && Math.abs(b.t0 - r.tBoard) < 4000)
      .sort((a, b) => Math.abs(a[0].t0 - r.tBoard) - Math.abs(b[0].t0 - r.tBoard))[0];
    if (!tb) continue;
    used.add(tb[1]);
    const b = tb[0];
    const act = b.events.find(e => ['grab', 'shout', 'wrong', 'giveup', 'deal', 'falsecall'].includes(e.kind) && !(e.kind === 'deal' && r.how === 'call'));
    const callAt = r.tBoard + 1000 * r.appT;
    if (r.winner === 'player' && r.how === 'grab') {
      const g = b.events.find(e => e.kind === 'grab');
      if (g) lagErr.push(r.playerT - (g.at - r.tBoard) / 1000);
    }
    if (!act || act.kind === 'falsecall' || act.kind === 'wrong') continue;
    // expected winner if the referee were perfect: player's first touch/shout before the call + grace
    const holdStretch = (r.holdMs || 0) + 1000 * (r.appCalledT != null ? Math.max(0, r.appCalledT - r.appT) : 0);
    if (r.noSet || r.nSets === 0) continue;
    if (act.kind === 'giveup') { if (r.winner !== 'app') { verdict.disagree++; disagreements.push(`round ${r.no}: gave up at ${act.rel}s but recorded ${r.winner}/${r.how}`); } else verdict.agree++; continue; }
    const expectPlayer = act.at <= callAt + graceMs;
    const margin = Math.abs(act.at - (callAt + graceMs));
    const gotPlayer = r.winner === 'player';
    if (margin < closeMs) { verdict.close++; continue; }
    if (expectPlayer === gotPlayer) verdict.agree++;
    else if (!expectPlayer && gotPlayer && holdStretch > 0) verdict.agree++;   // a hold (e.g. a pointed-at card) delayed the call: fine
    else { verdict.disagree++; disagreements.push(`round ${r.no}: player acted (${act.kind}) at ${fmt((act.at - r.tBoard) / 1000)}s, app due ${fmt(r.appT)}s, called ${fmt(r.appCalledT)}, got ${r.winner}/${r.how}, holds ${r.holds} ${r.holdMs}ms`); }
  }
  if (verdict.disagree > Math.max(2, 0.03 * (verdict.agree + verdict.disagree))) bad(`verdict disagrees with ground truth in ${verdict.disagree} rounds`);

  const hints = results.reduce((s, r) => s + (r.hintsShown?.length || 0), 0);
  const wrong = results.reduce((s, r) => s + (r.wrong?.length || 0), 0);
  const tWrong = truth.reduce((s, b) => s + b.events.filter(e => e.kind === 'wrong').length, 0);
  const points = truth.reduce((s, b) => s + b.events.filter(e => e.kind === 'point').length, 0);
  const hovers = truth.reduce((s, b) => s + b.events.filter(e => e.kind === 'hover').length, 0);
  const stats = {
    rounds: results.length, races, outcomes: by, appRateScored: fmt(appRate),
    noSetBoards: results.filter(r => r.noSet).length, hintRounds: results.filter(r => r.hintsShown?.length).length, hints,
    wrongTriples: { referee: wrong, truth: tWrong },
    holds: { rounds: results.filter(r => r.holds).length, releases: results.reduce((s, r) => s + (r.releases || 0), 0), points, hovers,
      heldWins: results.filter(r => r.winner === 'player' && r.holds && r.playerT > r.appT).length },
    playerTminusTruth: { n: lagErr.length, p10: fmt(q(lagErr, 0.1)), median: fmt(q(lagErr, 0.5)), p90: fmt(q(lagErr, 0.9)), max: fmt(Math.max(...lagErr, -Infinity)) },
    verdict, abandoned: results.filter(r => r.how === 'abandoned').map(r => r.reason),
    late: results.filter(r => r.late).length,
  };
  return { ok: problems.length === 0, problems, disagreements: disagreements.slice(0, 30), stats };
}
