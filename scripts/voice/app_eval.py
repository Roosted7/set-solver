"""
End-to-end check with the app's own onset detector: test items are placed in a 3 s stream of room noise,
run through mic.js's OnsetDetector (Node, scripts/voice/mic_clips.mjs), cut with det.clip() at the moment
mic.js decides (so the end of the clip is room tone exactly as in the app), and scored with the ONNX model.

    python -I scripts/voice/app_eval.py [--onnx docs/models/voice_set.onnx] [--mic path/to/mic.js] [--n-neg 4000]

Also reports where mic.js puts the onset relative to our training alignment (prep_clips.onset_main `lo`).
"""

import argparse
import json
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import onnxruntime as ort

sys.path.insert(0, str(Path(__file__).parent))
from augment import load_pack  # noqa: E402
from common import DATA, OFS, REPO, RUNS, SR, STORE  # noqa: E402

HARD = ('conf_piper', 'conf_espeak', 'conf_mswc', 'conf_gsc')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--onnx', default=str(REPO / 'docs' / 'models' / 'voice_set.onnx'))
    ap.add_argument('--mic', default=str(REPO / 'docs' / 'js' / 'mic.js'))
    ap.add_argument('--split', default='test')
    ap.add_argument('--n-neg', type=int, default=4000)
    ap.add_argument('--snr', default='15,35', help='room-noise SNR range (dB, vs. the loud part of the item)')
    ap.add_argument('--out', default=str(RUNS / 'app_eval'))
    ap.add_argument('--decide-ms', default='', help='override mic.js MIC_PARAMS.decideMs (default: as in mic.js)')
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    so = ort.SessionOptions(); so.intra_op_num_threads = 8
    sess = ort.InferenceSession(a.onnx, so, providers=['CPUExecutionProvider'])
    md = sess.get_modelmeta().custom_metadata_map
    clip, onset = int(md['clip_samples']), int(md['onset_offset'])
    audio, meta = load_pack(a.split, mmap=True)
    noise = np.load(DATA / 'packs' / 'noise.npy', mmap_mode='r')
    lab = np.array([m['label'] for m in meta]); cat = np.array([m['cat'] for m in meta])
    rng = np.random.default_rng(7)
    pos = np.where(lab == 1)[0]
    neg = np.where(lab == 0)[0]
    neg = rng.choice(neg, min(a.n_neg, len(neg)), replace=False)
    idx = np.concatenate([pos, neg])
    L, start = 3 * SR, SR                       # item row starts at 1.0 s -> its onset at 1.0 s + OFS
    lo_snr, hi_snr = map(float, a.snr.split(','))
    streams = np.zeros((len(idx), L), np.float32)
    for j, i in enumerate(idx):
        row = audio[i].astype(np.float32) / 32768
        row = row / (np.abs(row).max() + 1e-9) * 10 ** (rng.uniform(-15, -2) / 20)
        nz = np.concatenate([noise[rng.integers(len(noise))] for _ in range(3)])[:L].astype(np.float32) / 32768
        fr = row[:STORE // 320 * 320].reshape(-1, 320)
        lev = np.sqrt(np.sort((fr ** 2).mean(1))[-max(1, len(fr) // 4):].mean() + 1e-12)
        nz *= lev / (np.sqrt((nz ** 2).mean()) + 1e-9) / 10 ** (rng.uniform(lo_snr, hi_snr) / 20)
        streams[j] = nz
        streams[j, start:start + STORE] += row
    sf_, sj = out / 'streams.f32', out / 'streams.json'
    streams.tofile(sf_)
    sj.write_text(json.dumps({'len': L, 'items': [{'name': str(i), 'at': start + OFS} for i in idx]}))
    of, oj = out / 'clips.f32', out / 'clips.json'
    subprocess.run(['node', str(Path(__file__).parent / 'mic_clips.mjs'), a.mic, str(sf_), str(sj), str(of), str(oj),
                    str(clip), str(onset)] + ([a.decide_ms] if a.decide_ms else []), check=True)
    info = json.loads(oj.read_text())
    X = np.fromfile(of, np.float32).reshape(len(idx), clip)
    found = np.array([r['found'] for r in info])
    p = np.zeros(len(idx), np.float32)
    for s in range(0, len(idx), 256):
        p[s:s + 256] = sess.run(None, {'audio': X[s:s + 256]})[0]
    p[~found] = 0
    c = cat[idx]; y = lab[idx]
    rep = {'onnx': a.onnx, 'clip': clip, 'onset': onset, 'snr': a.snr, 'decideMs': a.decide_ms or 'mic.js default'}
    n0 = np.array([r['n0rel'] if r['found'] else np.nan for r in info], float)
    rep['onset found (positives)'] = float(found[y == 1].mean())
    rep['mic.js onset - training onset, positives, ms (5/25/50/75/95 %)'] = \
        [round(float(v) / 16, 1) for v in np.nanpercentile(n0[y == 1], [5, 25, 50, 75, 95])]
    rep['decide age ms (positives, 5/50/95 %)'] = \
        [round(float(v), 0) for v in np.nanpercentile([r['ageMs'] if r['found'] else np.nan for r, yy in zip(info, y) if yy == 1], [5, 50, 95])]
    for t in (0.3, 0.5, 0.7):
        r = {}
        for s_ in sorted(set(c[y == 1])):
            m = (y == 1) & (c == s_)
            r[f'recall {s_} (n={m.sum()})'] = round(float((p[m] >= t).mean()), 4)
        r['recall REAL (mswc)'] = round(float((p[(y == 1) & (c == 'pos_mswc')] >= t).mean()), 4)
        for s_ in sorted(set(c[y == 0])):
            m = (y == 0) & (c == s_)
            r[f'FA {s_} (n={m.sum()})'] = round(float((p[m] >= t).mean()), 4)
        r['FA hard'] = round(float((p[(y == 0) & np.isin(c, HARD)] >= t).mean()), 4)
        r['FA other'] = round(float((p[(y == 0) & ~np.isin(c, HARD)] >= t).mean()), 4)
        rep[f'@{t}'] = r
    words = np.array([meta[i]['word'].strip().lower() for i in idx])
    per = defaultdict(list)
    for j in np.where((y == 0) & np.isin(c, HARD))[0]:
        per[f'{c[j].split("_")[-1]}:{words[j]}'].append(p[j] >= 0.5)
    rep['FA per word @0.5 (worst 25, n>=5)'] = dict(sorted(((k, round(float(np.mean(v)), 3)) for k, v in per.items() if len(v) >= 5),
                                                         key=lambda kv: -kv[1])[:25])
    (out / f'report_{a.split}.json').write_text(json.dumps(rep, indent=1))
    np.savez_compressed(out / f'scores_{a.split}.npz', p=p, idx=idx, found=found, n0=n0)
    print(json.dumps(rep, indent=1))


if __name__ == '__main__':
    main()
