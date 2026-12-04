// Learn-mode controls in the simulator (headless Chromium): 🎓 toggle + persistence, the "App wins" slider,
// 🎤 on/off (and off again when enableMic fails), 📈 -> openProgress, tap on the score -> new game, and
// normal mode (learn off) still calling sets on the simulated table.
//
//   node scripts/learn/sim_ui.mjs
import path from 'node:path';
import { serve, launch, repo } from './sim_browser.mjs';

const { srv, url } = serve(path.join(repo, 'docs'));
// a fake microphone, so the real mic.js can open a stream headless
const browser = await launch(['--use-fake-ui-for-media-stream', '--use-fake-device-for-media-stream']);
const page = await browser.newPage({ viewport: { width: 390, height: 844 } });
const errors = [], logs = [];
page.on('pageerror', e => errors.push(e.message));
page.on('console', m => { logs.push(m.text()); if (m.type() === 'error' && !/Failed to load resource/.test(m.text())) errors.push(m.text()); });
page.on('dialog', d => d.accept());
const problems = [];
const ok = (c, msg) => { console.log((c ? 'ok    ' : 'FAIL  ') + msg); if (!c) problems.push(msg); };

await page.addInitScript(() => { if (!sessionStorage.getItem('init')) { localStorage.clear(); sessionStorage.setItem('init', '1'); } });
await page.goto(`${url}?sim&seed=4`);
await page.waitForFunction(() => window.__learn && window.__sim);

// normal mode first: sets get called on the simulated table
await page.waitForFunction(() => window.__last?.sets?.length > 0, null, { timeout: 20000 }).catch(() => {});
const normal = await page.evaluate(() => ({ sets: window.__last?.sets?.length || 0, status: document.getElementById('status').textContent, calls: window.__last?.calls, learn: !!window.__last?.learn }));
ok(normal.sets > 0 && /SET!/.test(normal.status) && normal.calls > 0 && !normal.learn, `normal mode calls sets (${normal.sets} sets, "${normal.status}", calls ${normal.calls})`);

// 🎓 on: the set list goes, the learn panel comes, sets are no longer shown
await page.click('#learnBtn');
await page.waitForTimeout(800);
const on = await page.evaluate(() => ({ cls: document.getElementById('app').classList.contains('learn'), ls: localStorage.getItem('set.learn.on'),
  shown: window.__last.sets.length, panel: getComputedStyle(document.getElementById('learnPanel')).display, list: getComputedStyle(document.getElementById('sets')).display, state: window.__learn.state().state }));
ok(on.cls && on.ls === '1' && on.panel !== 'none' && on.list === 'none', `learn mode on, persisted, panel shown (${JSON.stringify(on)})`);
ok(on.shown === 0, 'no sets shown in learn mode');
await page.waitForFunction(() => window.__learn.state().state === 'race', null, { timeout: 20000 });
ok(true, 'a race started on the table that was already there');

// slider -> skill target
await page.$eval('#learnTarget', el => { el.value = 65; el.dispatchEvent(new Event('input')); el.dispatchEvent(new Event('change')); });
const tgt = await page.evaluate(async () => (await import('./js/skill.js')).getTarget());
ok(Math.abs(tgt - 0.65) < 1e-9 && (await page.textContent('#targetVal')).includes('65'), `slider sets the target (${tgt})`);

// 🎤 on, then off (calibration skipped beforehand so mic.js doesn't ask)
await page.evaluate(() => localStorage.setItem('set.voice.calibSkipped.v1', '1'));
await page.click('#micBtn');
await page.waitForFunction(() => document.getElementById('micBtn').classList.contains('on'), null, { timeout: 30000 }).catch(() => {});
ok(await page.evaluate(() => document.getElementById('micBtn').classList.contains('on') && localStorage.getItem('set.learn.mic') === '1'), 'mic on and persisted');
await page.click('#micBtn'); await page.waitForTimeout(300);
ok(await page.evaluate(() => !document.getElementById('micBtn').classList.contains('on') && localStorage.getItem('set.learn.mic') === '0'), 'mic off');

// 📈 -> openProgress (stub logs 'progress')
await page.click('#progressBtn'); await page.waitForTimeout(600);
ok(logs.some(l => l.startsWith('progress')) || await page.evaluate(() => !!document.querySelector('#progress.open, [id*=progress i]:not(#progressBtn)')), 'progress screen opened');
await page.evaluate(async () => (await import('./js/progress.js')).closeProgress()); await page.waitForTimeout(300);

// a played round updates the score; tap on the score -> confirm -> new game
await page.evaluate(() => { const r = window.__learn.state().round; window.__sim.pick(r.sets[0]); });
await page.waitForFunction(() => window.__learn.log().results.length >= 1, null, { timeout: 15000 });
const score1 = await page.evaluate(() => [document.getElementById('scoreYou').textContent, document.getElementById('scoreApp').textContent, window.__learn.log().results[0].winner]);
ok((score1[2] === 'player' && score1[0] === '1' && score1[1] === '0') || (score1[2] === 'app' && score1[0] === '0' && score1[1] === '1'), `score after the first round (${score1[2]} won): ${score1[0]} – ${score1[1]}`);
await page.click('#score'); await page.waitForTimeout(300);
const score2 = await page.evaluate(() => [document.getElementById('scoreYou').textContent, document.getElementById('scoreApp').textContent]);
ok(score2.join() === '0,0', `new game resets the score (${score2.join(' – ')})`);

// reload: learn mode comes back on
await page.reload(); await page.waitForFunction(() => window.__learn && window.__sim);
await page.waitForTimeout(500);
ok(await page.evaluate(() => window.__learn.state().on && document.getElementById('app').classList.contains('learn')), 'learn mode restored after reload');

// 🎓 off: normal calling resumes
await page.click('#learnBtn');
await page.waitForFunction(() => window.__last?.sets?.length > 0, null, { timeout: 20000 }).catch(() => {});
const off = await page.evaluate(() => ({ sets: window.__last.sets.length, learn: window.__learn.state().state, ls: localStorage.getItem('set.learn.on'), cls: document.getElementById('app').classList.contains('learn') }));
ok(off.sets > 0 && off.learn === 'off' && off.ls === '0' && !off.cls, `learn off: normal mode again (${JSON.stringify(off)})`);
ok(await page.evaluate(() => window.__learn.log().results.every(r => r.how !== 'abandoned' || r.reason)), 'abandoned rounds carry a reason');

// a failing enableMic (permission denied) leaves the toggle off
{
  const p2 = await browser.newPage({ viewport: { width: 390, height: 844 } });
  p2.on('pageerror', e => errors.push(e.message));
  await p2.route('**/js/mic.js', r => r.fulfill({ contentType: 'text/javascript', body:
    'export async function enableMic(){ return { ok: false, calibrated: false, error: "permission denied" }; }\n' +
    'export function disableMic(){}\nexport const micEnabled = () => false;\nexport function onVoice(){ return () => {}; }\nexport function fakeShout(){}\n' +
    'export async function recalibrate(){ return { ok: false }; }\nexport const micLevel = () => 0;' }));
  await p2.addInitScript(() => localStorage.setItem('set.learn.on', '1'));
  await p2.goto(`${url}?sim&seed=4`);
  await p2.waitForFunction(() => window.__learn && window.__sim);
  await p2.click('#micBtn'); await p2.waitForTimeout(400);
  ok(await p2.evaluate(() => !document.getElementById('micBtn').classList.contains('on') && localStorage.getItem('set.learn.mic') === '0'), 'mic stays off when enableMic fails');
  await p2.close();
}

// review items: mic off with learn mode (preference kept), first tap on 🎓, set-learn-changed, Sound = off, layout
{
  const ctx = await browser.newContext({ viewport: { width: 360, height: 640 }, hasTouch: true, isMobile: true, permissions: ['microphone'] });
  const p3 = await ctx.newPage();
  p3.on('pageerror', e => errors.push(e.message));
  p3.on('dialog', d => d.accept());
  await p3.addInitScript(() => { if (!sessionStorage.getItem('i')) { localStorage.clear(); localStorage.setItem('set.voice.calibSkipped.v1', '1'); sessionStorage.setItem('i', '1'); } });
  await p3.goto(`${url}?sim&seed=4`);
  await p3.waitForFunction(() => window.__learn && window.__sim);
  const stageOff = await p3.evaluate(() => document.getElementById('stage').getBoundingClientRect().height);
  await p3.click('#learnBtn'); await p3.waitForTimeout(800);
  const stageOn = await p3.evaluate(() => document.getElementById('stage').getBoundingClientRect().height);
  ok(stageOn >= 240, `360x640 portrait: camera stage ${Math.round(stageOn)} px in learn mode (${Math.round(stageOff)} px normal)`);
  await p3.click('#micBtn');
  await p3.waitForFunction(() => document.getElementById('micBtn').classList.contains('on'), null, { timeout: 30000 }).catch(() => {});
  const micState = () => p3.evaluate(async () => ({ enabled: (await import('./js/mic.js')).micEnabled(), btn: document.getElementById('micBtn').classList.contains('on'), pref: localStorage.getItem('set.learn.mic') }));
  ok((await micState()).enabled, 'mic on');
  await p3.click('#learnBtn'); await p3.waitForTimeout(500);
  let m = await micState();
  ok(!m.enabled && m.pref === '1', `learn off: mic off, preference kept (${JSON.stringify(m)})`);
  await p3.click('#learnBtn');
  await p3.waitForFunction(() => document.getElementById('micBtn').classList.contains('on'), null, { timeout: 30000 }).catch(() => {});
  m = await micState();
  ok(m.enabled && m.btn, `learn on again: mic back on (${JSON.stringify(m)})`);
  // mic.js turns itself off (the track ended): the button follows
  await p3.evaluate(async () => (await import('./js/mic.js')).disableMic()); await p3.waitForTimeout(800);
  ok(!(await micState()).btn, 'mic button goes off when mic.js stops by itself');
  // tab hidden during a race: the race is abandoned (and its time never counted)
  await p3.waitForFunction(() => window.__learn.state().state === 'race', null, { timeout: 30000 }).catch(() => {});
  const hid = await p3.evaluate(async () => {
    const no = window.__learn.state().round?.no;
    Object.defineProperty(document, 'hidden', { configurable: true, get: () => true }); document.dispatchEvent(new Event('visibilitychange'));
    Object.defineProperty(document, 'hidden', { configurable: true, get: () => false }); document.dispatchEvent(new Event('visibilitychange'));
    const res = window.__learn.log().results.find(r => r.no === no);
    return { no, how: res?.how, reason: res?.reason, censorT: res?.censorT };
  });
  ok(hid.how === 'abandoned' && hid.reason === 'hidden' && hid.censorT == null, `tab hidden mid-race: abandoned (${JSON.stringify(hid)})`);
  // reload with learn + mic on: the first tap is on 🎓 (turns learn off) -> the mic stays off
  await p3.reload(); await p3.waitForFunction(() => window.__learn && window.__sim);
  await p3.tap('#learnBtn'); await p3.waitForTimeout(1500);
  m = await micState();
  ok(!m.enabled && !(await p3.evaluate(() => window.__learn.state().on)), `first tap turning learn off leaves the mic off (${JSON.stringify(m)})`);
  // learn on again (the 🎓 tap turns the mic on from the preference), then set-learn-changed refreshes the score
  await p3.tap('#learnBtn'); await p3.waitForTimeout(500);
  const sc = await p3.evaluate(async () => {
    const skill = await import('./js/skill.js');
    skill.newGame();
    document.getElementById('scoreYou').textContent = '9';
    window.dispatchEvent(new Event('set-learn-changed'));
    return document.getElementById('scoreYou').textContent;
  });
  ok(sc === '0', `set-learn-changed refreshes the score (${sc})`);
  // Sound = off: nothing is spoken (a forced hint). Mic off first: Chromium's fake audio device beeps, which
  // mic.js may take for "SET!" (a claim holds the race and no hint comes)
  if (await p3.evaluate(() => document.getElementById('micBtn').classList.contains('on'))) { await p3.click('#micBtn'); await p3.waitForTimeout(300); }
  const spoken = {};
  await p3.evaluate(async () => {
    let n = 0; const orig = speechSynthesis.speak.bind(speechSynthesis); speechSynthesis.speak = u => { if (u.text.trim()) n++; return orig(u); };
    const sel = document.getElementById('soundMode'); sel.value = 'off'; sel.dispatchEvent(new Event('change'));
    window.__learn.test.planHook = p => ({ ...p, app: { t: 60, setIndex: p.sets.length ? 0 : -1 }, hints: p.sets.length ? [{ t: 0.1, level: 1, setIndex: 0, text: 'hint', say: 'Hint.', cards: [] }] : [] });
    window.__sim.table.newDeck(performance.now());
    window.__spoken = () => n;
  });
  await p3.waitForFunction(() => window.__learn.state().round?.hintsShown.length >= 1, null, { timeout: 30000 }).catch(() => {});
  await p3.waitForTimeout(500);
  Object.assign(spoken, await p3.evaluate(() => ({ n: window.__spoken(), hints: window.__learn.state().round?.hintsShown.length ?? -1 })));
  ok(spoken.n === 0 && spoken.hints >= 1, `Sound = off: hint shown but not spoken (${JSON.stringify(spoken)})`);
  await ctx.close();
}

console.log(errors.length ? 'PAGE ERRORS:\n  ' + errors.join('\n  ') : 'no page errors');
console.log(problems.length || errors.length ? `${problems.length} FAILED` : 'all OK');
await browser.close(); srv.close();
process.exit(problems.length || errors.length ? 1 : 0);
