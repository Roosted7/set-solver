"""
Evaluate an exported voice model (the ONNX file the browser loads) on the held-out packs.

    python -I scripts/voice/eval.py [--onnx docs/models/voice_set.onnx] [--split test] [--clips OUTDIR]

Two conditions, both with the onset placed anywhere between the /s/ and the vowel +- 60 ms:
  clean  light background noise (SNR 10-30 dB), random gain
  noisy  training-style augmentation (reverb, EQ, babble / table sounds / noise at -5..30 dB, clipping)
Reports recall per positive source, false-accept rate per negative category / word, a threshold sweep,
and the one-shot calibration simulation (enroll one "SET!" of a held-out speaker, test the others).
--clips writes a few clips + reference outputs for scripts/voice/browser_check.mjs.
"""

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

sys.path.insert(0, str(Path(__file__).parent))
from augment import Augmenter, load_pack  # noqa: E402
from common import REPO, RUNS  # noqa: E402

HARD = ('conf_piper', 'conf_espeak', 'conf_mswc', 'conf_gsc')


def score(sess, x, bs=256):
    ps, es = [], []
    for s in range(0, len(x), bs):
        p, e = sess.run(None, {'audio': x[s:s + bs]})
        ps.append(p); es.append(e)
    return np.concatenate(ps), np.concatenate(es)


def make_inputs(aug, pack, cond, seed):
    audio, meta = pack
    rng = np.random.default_rng(seed)
    xs = []
    for s in range(0, len(meta), 512):
        idx = np.arange(s, min(len(meta), s + 512))
        lab = np.array([meta[i]['label'] for i in idx], np.float32)
        kind = np.zeros(len(idx), int)
        if cond == 'clean':
            x = aug.make(idx, lab, kind, rng, train=False, pack=pack)
        else:
            rows = aug.gather(idx, kind, rng, audio=audio)
            x = aug.make(idx, lab, kind, rng, train=True, rows=rows, pack=pack, fill=0.35)
        xs.append(x.cpu().numpy())
    return np.concatenate(xs).astype(np.float32)


def rule(p, sim, T):
    return (p >= T['p']) | ((sim >= T['sim']) & (p >= T['pCalibrated']))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--onnx', default=str(REPO / 'docs' / 'models' / 'voice_set.onnx'))
    ap.add_argument('--split', default='test')
    ap.add_argument('--out', default=str(RUNS / 'eval'))
    ap.add_argument('--clips', default=None)
    ap.add_argument('--thr', default='0.5,0.3,0.7', help='p,pCalibrated,sim used for the combined-rule numbers')
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    train = load_pack('train', mmap=True)
    pack = load_pack(a.split, mmap=True)
    keep = np.array([i for i, m in enumerate(pack[1]) if not m['bad']])     # broken TTS renders (augment.BAD_VOICES)
    pack = (np.asarray(pack[0][keep]), [pack[1][i] for i in keep])
    so = ort.SessionOptions(); so.intra_op_num_threads = 8
    sess = ort.InferenceSession(a.onnx, so, providers=['CPUExecutionProvider'])
    md = sess.get_modelmeta().custom_metadata_map
    clip, onset = int(md['clip_samples']), int(md['onset_offset'])
    aug = Augmenter(train, dev, clip=clip, onset=onset)
    meta = pack[1]
    lab = np.array([m['label'] for m in meta])
    cat = np.array([m['cat'] for m in meta])
    src = np.array([m['src'] for m in meta])
    word = np.array([m['word'].strip().lower() for m in meta])
    spk = np.array([m['spk'] for m in meta])
    T = dict(zip(('p', 'pCalibrated', 'sim'), map(float, a.thr.split(','))))
    report = {'onnx': a.onnx, 'split': a.split, 'n': len(meta), 'clip': clip, 'onset': onset}
    res = {}
    for cond, seed in (('clean', 1), ('noisy', 2)):
        x = make_inputs(aug, pack, cond, seed)
        p, e = score(sess, x)
        res[cond] = (x, p, e)
        r = {}
        # positives by source
        for s_ in sorted(set(src[lab == 1])):
            m = (lab == 1) & (src == s_)
            r[f'recall {s_} (n={m.sum()})'] = {t: float((p[m] >= t).mean()) for t in (0.3, 0.5, 0.7, 0.9)}
        m = (lab == 1) & (cat == 'pos_mswc')
        r['recall REAL mswc all'] = {t: float((p[m] >= t).mean()) for t in (0.3, 0.5, 0.7, 0.9)}
        m = lab == 1
        r['recall ALL'] = {t: float((p[m] >= t).mean()) for t in (0.3, 0.5, 0.7, 0.9)}
        # negatives by category
        for c in sorted(set(cat[lab == 0])):
            m = (lab == 0) & (cat == c)
            r[f'FA {c} (n={m.sum()})'] = {t: float((p[m] >= t).mean()) for t in (0.3, 0.5, 0.7, 0.9)}
        m = (lab == 0) & np.isin(cat, HARD)
        r['FA hard confusables'] = {t: float((p[m] >= t).mean()) for t in (0.3, 0.5, 0.7, 0.9)}
        m = (lab == 0) & ~np.isin(cat, HARD)
        r['FA other negatives'] = {t: float((p[m] >= t).mean()) for t in (0.3, 0.5, 0.7, 0.9)}
        # per word (confusables), FA at 0.5
        per = defaultdict(list)
        for i in np.where((lab == 0) & np.isin(cat, HARD + ('proc', 'esc', 'gsc')))[0]:
            key = f'{cat[i].split("_")[-1]}:{word[i]}'
            per[key].append(p[i])
        r['FA per word @0.5 (worst 40)'] = dict(sorted(((k, round(float(np.mean(np.array(v) >= 0.5)), 3))
                                                         for k, v in per.items() if len(v) >= 5), key=lambda kv: -kv[1])[:40])
        # threshold sweep
        sweep = []
        for t in np.linspace(0.1, 0.95, 18):
            sweep.append({'thr': round(float(t), 3), 'recall_real': float((p[(lab == 1) & (cat == 'pos_mswc')] >= t).mean()),
                          'recall_all': float((p[lab == 1] >= t).mean()),
                          'FA_hard': float((p[(lab == 0) & np.isin(cat, HARD)] >= t).mean()),
                          'FA_other': float((p[(lab == 0) & ~np.isin(cat, HARD)] >= t).mean())})
        r['sweep'] = sweep
        report[cond] = r

    # ---- one-shot calibration simulation ------------------------------------------------------------
    # enrollment clip = clean condition, test clips = noisy condition (a shout during the game is messier)
    xc, pc, ec = res['clean']
    xn, pn, en = res['noisy']
    cal = {}
    groups = defaultdict(list)
    for i in np.where(lab == 1)[0]:
        groups[spk[i]].append(i)
    negs_by_spk = defaultdict(list)
    for i in np.where(lab == 0)[0]:
        negs_by_spk[spk[i]].append(i)
    all_neg = np.where(lab == 0)[0]
    rng = np.random.default_rng(5)
    for name, sel in (('REAL mswc held-out speakers', lambda s: s.startswith('mswc:')),
                      ('TTS held-out voices/speakers', lambda s: not s.startswith('mswc:'))):
        same, same_neg, other_pos, other_neg = [], [], [], []
        dec = defaultdict(list)
        spks = [s for s, g in groups.items() if sel(s) and len(g) >= 2]
        for s in spks:
            g = groups[s]
            enr = g[0]
            ce = ec[enr]
            for j in g[1:]:
                same.append(float(ce @ en[j])); dec['set same speaker'].append(rule(pn[j], ce @ en[j], T))
            for j in negs_by_spk.get(s, []):
                same_neg.append(float(ce @ en[j])); dec['same speaker other words'].append(rule(pn[j], ce @ en[j], T))
            others = [g2[0] for s2, g2 in groups.items() if s2 != s]
            for j in rng.choice(others, min(20, len(others)), replace=False):
                other_pos.append(float(ce @ en[j])); dec['set other speakers'].append(rule(pn[j], ce @ en[j], T))
            for j in rng.choice(all_neg, 200, replace=False):
                other_neg.append(float(ce @ en[j])); dec['all negatives'].append(rule(pn[j], ce @ en[j], T))
        q = lambda v: {k: round(float(np.quantile(v, k)), 3) for k in (0.05, 0.25, 0.5, 0.75, 0.95)} if len(v) else {}
        cal[name] = {
            'speakers': len(spks),
            'sim set same speaker': q(same), 'sim same speaker other words': q(same_neg),
            'sim set other speakers': q(other_pos), 'sim all negatives': q(other_neg),
            f'accept rate with rule {T}': {k: round(float(np.mean(v)), 4) for k, v in dec.items()},
            'accept rate p-only': {
                'set same speaker': round(float(np.mean([pn[j] >= T['p'] for s in spks for j in groups[s][1:]])), 4)},
        }
    report['calibration'] = cal

    # ---- threshold grid for the calibrated rule (real held-out speakers + TTS held-out speakers) ----------
    # pairs: (enroll clip, test clip, is-target). Targets: the same speaker's other "set" clips.
    # Non-targets: the same speaker's other words, other speakers' "set", 300 random negatives per speaker.
    E, X, Y, KIND = [], [], [], []
    for s, g in groups.items():
        if len(g) < 2:
            continue
        for j in g[1:]:
            E.append(g[0]); X.append(j); Y.append(1); KIND.append('same_set')
        for j in negs_by_spk.get(s, []):
            E.append(g[0]); X.append(j); Y.append(0); KIND.append('same_spk_word')
        for j in rng.choice(all_neg, 300, replace=False):
            E.append(g[0]); X.append(j); Y.append(0); KIND.append('neg')
    E, X, Y, KIND = map(np.array, (E, X, Y, KIND))
    if len(E):
        S = np.einsum('ij,ij->i', ec[E], en[X]); P = pn[X]
        grid = []
        for tp in (0.5, 0.6, 0.7):
            base = {k: float((P[KIND == k] >= tp).mean()) for k in ('same_set', 'same_spk_word', 'neg')}
            for pcal in (0.1, 0.2, 0.3, 0.4):
                for ts in (0.3, 0.4, 0.5, 0.6, 0.7, 0.8):
                    acc = (P >= tp) | ((S >= ts) & (P >= pcal))
                    grid.append({'p': tp, 'pCalibrated': pcal, 'sim': ts,
                                 **{f'{k} (p-only {base[k]:.3f})': round(float(acc[KIND == k].mean()), 4)
                                    for k in ('same_set', 'same_spk_word', 'neg')}})
        report['calibration_grid'] = grid
        report['calibration_grid_n'] = {k: int((KIND == k).sum()) for k in ('same_set', 'same_spk_word', 'neg')}
    (out / f'report_{a.split}.json').write_text(json.dumps(report, indent=1))
    np.savez_compressed(out / f'scores_{a.split}.npz', p_clean=pc, p_noisy=pn, emb_clean=ec, emb_noisy=en, lab=lab, cat=cat,
                        src=src, word=word, spk=spk)
    print(json.dumps({k: v for k, v in report.items() if k in ('clean', 'noisy')}, indent=1)[:20000])
    print(json.dumps(cal, indent=1))

    if a.clips:   # a handful of clips for the browser parity / timing check
        d = Path(a.clips); d.mkdir(parents=True, exist_ok=True)
        pick = []
        real = [s for s, g in groups.items() if s.startswith('mswc:') and len(g) >= 2]
        if real:
            g = groups[real[0]]
            pick += [('calib_real_set', g[0], 'clean'), ('same_spk_set', g[1], 'noisy')]
        for nm, c in (('mswc_set', 'pos_mswc'), ('tts_set', 'pos_piper'), ('mswc_conf', 'conf_mswc'), ('tts_conf', 'conf_piper'),
                      ('gsc_word', 'conf_gsc'), ('esc', 'esc'), ('proc', 'proc')):
            ii = np.where(cat == c)[0]
            for k in ii[:2]:
                pick.append((f'{nm}_{word[k][:10]}', k, 'clean'))
        X, refs = [], []
        for nm, k, cond in pick:
            xx = (res[cond][0])[k]
            X.append(xx)
            pp, ee = sess.run(None, {'audio': xx[None]})
            refs.append({'name': nm, 'p': float(pp[0]), 'emb': ee[0].tolist()})
        np.stack(X).astype(np.float32).tofile(d / 'clips.f32')
        (d / 'clips.json').write_text(json.dumps(refs))
        print('wrote', len(X), 'clips to', d)


if __name__ == '__main__':
    main()
