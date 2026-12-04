// Timeline of a learn-mode replay (referee_replay.mjs output): per step the referee's state, the cards it
// saw, touches / gone cards; the referee's events and recorded rounds, in seconds since the camera opened.
//
//   node scripts/learn/referee_replay_report.mjs <outDir>/replay.json [--steps]
import fs from 'node:fs';
const file = process.argv[2], steps = process.argv.includes('--steps');
const { log, learn, camOpen } = JSON.parse(fs.readFileSync(file, 'utf8'));
const T = at => ((at - camOpen) / 1000).toFixed(1);
if (steps) for (const s of log) {
  const L = s.learn || {};
  const known = s.cards.filter(c => c[0] && !String(c[0]).endsWith('?')).length;
  console.log(`${(s.t / 1000).toFixed(1).padStart(5)} ${String(L.state).padEnd(6)} cards ${s.cards.length} (${s.cards.filter(c => c[2]).length} seen)  ${s.status.slice(0, 40).padEnd(40)}` +
    (L.round ? ` r${L.round} el ${L.el} app ${(+L.appT).toFixed(1)}${L.hold ? ' HOLD' : ''}${L.commit ? ' COMMIT' : ''}` : '') +
    (L.touched?.length ? ` touched[${L.touched.join(', ')}]` : '') + (L.gone?.length ? ` gone[${L.gone.join(', ')}]` : '') + (L.moving?.length ? ` moving[${L.moving.length}]` : ''));
}
console.log('\nevents:');
for (const e of learn.events) {
  if (['hold', 'unhold'].includes(e.type) && !process.argv.includes('--all')) continue;
  const { type, at, round, ...rest } = e;
  console.log(`${T(at).padStart(6)} r${round ?? '-'} ${type.padEnd(8)} ${JSON.stringify(rest).slice(0, 160)}`);
}
console.log('\nrounds:');
for (const r of learn.results) console.log(`r${r.no} board@${T(r.tBoard)} start@${T(r.startedAt)} n${r.n} sets${r.nSets} appT ${r.appT.toFixed(1)} -> ${r.winner}/${r.how} playerT ${r.playerT} appCalledT ${r.appCalledT} holds ${r.holds} wrong ${r.wrong.length} ${r.reason || ''}`);
