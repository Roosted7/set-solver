"""
Turn the raw downloads + TTS renders into fixed-size training packs.

    python -I scripts/voice/prep_clips.py

Every item becomes one int16 row of STORE (1.5 s) samples with its sound onset at OFS (0.5 s), plus
metadata: label (1 = "set"), category, speaker, word, dv (samples from the first audible part to where it
gets loud, i.e. /s/ -> vowel; training aligns the onset anywhere in between, like an imprecise detector).
Packs: data/voice/packs/{train,val,test}.npy + .json, and noise.npy (background noise pool).

Splits: MSWC train / dev / test as published (speaker-disjoint); 60 MSWC-train speakers with >= 2 "set"
clips are moved to test (with all their other words) for the calibration test; GSC train/validation/test;
ESC-50 folds 1-3 / 4 / 5; TTS by held-out speakers and voices (gen_tts.py); procedural sounds by seed.
"""

import csv
import hashlib
import io
import json
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

sys.path.insert(0, str(Path(__file__).parent))
from common import DATA, OFS, SR, STORE, onset_main, onsets_forward, place  # noqa: E402
import sounds  # noqa: E402

PACKS = DATA / 'packs'
CONF_EN = set('''sets settle settled settles settling setting settings setup upset reset seven seventh seventy sit sits
    sat said sad seat seats sex six sixty yes less bet bets get gets net nets step steps stop stops ten test let lets
    met wet pet sell sells self sent sense shed shell check chess jet debt says saint seth best rest west nest guess
    mess yet head bed red dead fed led them then stem sweat sect second sec cell cells'''.split())
CONF_NL = set('zet zetten zette zat zit zitten zes zestig zeven ze zei zeg zegt zelf zeker nee ja net met het wat dat '
              'weet stop stap sets gezet bezet opzet echt'.split())
CONF_GSC = {'yes', 'seven', 'six', 'stop', 'bed', 'cat', 'left', 'sheila'}
MSWC_CAP = {'train': 1200, 'dev': 250, 'test': 300}     # clips per word (except "set": all)
ESC_AMBIENT = set('''rain sea_waves crackling_fire crickets chirping_birds wind pouring_water toilet_flush thunderstorm
    washing_machine vacuum_cleaner clock_tick helicopter engine train airplane keyboard_typing brushing_teeth
    insects water_drops chainsaw hand_saw'''.split())


def load16k(src):
    x, sr = sf.read(src, dtype='float32', always_2d=True)
    x = x.mean(1)
    if sr != SR:
        g = np.gcd(sr, SR)
        x = resample_poly(x, SR // g, sr // g).astype(np.float32)
    return x


def fade(x, ms=10):
    n = min(len(x) // 4, SR * ms // 1000)
    if n > 1:
        r = np.linspace(0, 1, n, dtype=np.float32)
        x = x.copy(); x[:n] *= r; x[-n:] *= r[::-1]
    return x


def norm(x):
    m = np.abs(x).max()
    return x / m * 0.7 if m > 1e-5 else x


def speech_item(args):
    """(path, meta) -> (row, meta) with onset alignment, or None."""
    path, meta, edge_fade = args
    try:
        x = load16k(path) if not isinstance(path, bytes) else load16k(io.BytesIO(path))
    except Exception:  # noqa: BLE001
        return None
    if edge_fade:
        x = fade(x)
    on = onset_main(x)
    if on is None:
        return None
    lo, hi = on
    meta = dict(meta, dv=int(hi - lo))
    return place(norm(x), lo), meta


def collect_mswc():
    items = []
    calib_spk = set()
    for lang in ('en', 'nl'):
        have = {p.stem.split('_common_voice_')[1] for p in (DATA / 'mswc' / lang).glob('*/*/*.wav')}
        spk_of = {}
        for split in ('train', 'dev', 'test'):
            f = DATA / 'mswc' / lang / 'splits' / f'{split}.csv'
            with open(f) as fh:
                for r in csv.DictReader(fh):
                    cid = Path(r['LINK']).stem
                    if cid.split('common_voice_')[1] in have:
                        spk_of[cid] = (r['SPEAKER'][:16], r['GENDER'])
        if lang == 'en':   # held-out real speakers with >= 2 "set" clips -> calibration test
            cnt = Counter(spk_of[p.stem.split('_', 1)[1]][0] for p in (DATA / 'mswc/en/train/set').glob('*.wav')
                          if p.stem.split('_', 1)[1] in spk_of)
            multi = sorted(s for s, c in cnt.items() if c >= 2)
            calib_spk = set(sorted(multi, key=lambda s: hashlib.md5(s.encode()).hexdigest())[:60])
        for split in ('train', 'dev', 'test'):
            for wdir in sorted((DATA / 'mswc' / lang / split).glob('*/')):
                word = wdir.name
                files = sorted(wdir.glob('*.wav'))
                cap = MSWC_CAP[split] if word != 'set' else 10 ** 9
                if len(files) > cap:   # e.g. 19k "said": keep a deterministic subset
                    files = sorted(files, key=lambda q: hashlib.md5(q.name.encode()).hexdigest())[:cap]
                for p in files:
                    cid = p.stem[len(word) + 1:]
                    spk, gender = spk_of.get(cid, ('?', '?'))
                    sp = {'train': 'train', 'dev': 'val', 'test': 'test'}[split]
                    if lang == 'nl' and word == 'set':
                        sp = 'test'          # the only real Dutch "set" clips: test only
                    if spk in calib_spk:
                        sp = 'test'
                    label = int(word == 'set')
                    cat = 'pos_mswc' if label else ('conf_mswc' if word in (CONF_EN if lang == 'en' else CONF_NL) else 'word_mswc')
                    items.append((str(p), dict(split=sp, label=label, cat=cat, src=f'mswc_{lang}', spk=f'mswc:{spk}',
                                               word=word, gender=gender, calib=int(spk in calib_spk)), True))
    return items


def collect_tts():
    items = []
    with open(DATA / 'tts' / 'manifest.csv') as fh:
        for r in csv.DictReader(fh):
            label = int(r['label'])
            eng = r['engine']
            cat = ('pos_' if label else ('conf_' if r['kind'] == 'conf' else 'phrase_')) + eng
            items.append((str(DATA / r['path']), dict(split=r['split'], label=label, cat=cat, src=f'{eng}:{r["voice"]}',
                                                       spk=r['speaker'], word=r['text'], gender='?', calib=0), False))
    return items


def collect_gsc():
    import pyarrow.parquet as pq
    items = []
    rng = np.random.default_rng(0)
    for split, sp in (('train', 'train'), ('validation', 'val'), ('test', 'test')):
        t = pq.read_table(DATA / 'gsc_opus' / f'{split}.parquet').to_pylist()
        keep = 0.45 if sp == 'train' else 1.0
        for r in t:
            path = r['path']
            word = path.split('/')[-2] if '/' in path else str(r['label'])
            if word.startswith('_'):
                continue
            if sp == 'train' and word not in CONF_GSC and rng.random() > keep:
                continue
            spk = Path(path).stem.split('_')[0]
            items.append((r['opus']['bytes'], dict(split=sp, label=0, cat='conf_gsc' if word in CONF_GSC else 'gsc',
                                                   src='gsc', spk=f'gsc:{spk}', word=word, gender='?', calib=0), False))
    return items


def esc_rows():
    """ESC-50: windows at detected event onsets (negatives) + ambient windows for the noise pool."""
    rows, metas, noise = [], [], []
    with open(DATA / 'esc50' / 'esc50.csv') as fh:
        recs = list(csv.DictReader(fh))
    rng = np.random.default_rng(1)
    for r in recs:
        x = load16k(DATA / 'esc50' / 'audio' / r['filename'])
        if np.abs(x).max() < 1e-4:
            continue
        x = norm(x)
        fold = int(r['fold'])
        sp = 'train' if fold <= 3 else ('val' if fold == 4 else 'test')
        cat = r['category']
        ons = onsets_forward(x)[:3]
        if not ons:
            ons = [int(rng.integers(0, max(1, len(x) - SR)))]
        for o in ons:
            rows.append(place(x, o))
            metas.append(dict(split=sp, label=0, cat='esc', src='esc50', spk=f'esc:{r["filename"]}', word=cat,
                              gender='?', calib=0, dv=0))
        if cat in ESC_AMBIENT and sp == 'train':
            for _ in range(2):
                o = int(rng.integers(0, max(1, len(x) - STORE)))
                seg = x[o:o + STORE]
                if len(seg) == STORE and np.abs(seg).max() > 1e-3:
                    noise.append(np.clip(seg / np.abs(seg).max() * 0.7 * 32767, -32768, 32767).astype(np.int16))
    return rows, metas, noise


def proc_rows():
    rows, metas, noise = [], [], []
    for sp, n, seed in (('train', 9000, 10), ('val', 1500, 11), ('test', 1500, 12)):
        rng = np.random.default_rng(seed)
        for _ in range(n):
            name, x, on = sounds.make(rng, STORE + OFS)
            rows.append(place(x, on))
            metas.append(dict(split=sp, label=0, cat='proc', src='proc', spk=f'proc:{name}', word=name, gender='?',
                              calib=0, dv=0))
        if sp == 'train':
            for _ in range(800):
                x = sounds.colored_noise(rng, STORE)
                noise.append(np.clip(x * 0.7 * 32767, -32768, 32767).astype(np.int16))
    return rows, metas, noise


def durations(split):
    """Active duration (s) after the onset of TTS words (frames within 30 dB of the peak), used by
    augment.load_pack to drop broken renders (some Piper voices babble for seconds on one word)."""
    a = np.load(PACKS / f'{split}.npy', mmap_mode='r')
    meta = json.loads((PACKS / f'{split}.json').read_text())
    dur = np.zeros(len(meta))
    for i, m in enumerate(meta):
        if m['cat'] in ('pos_piper', 'pos_espeak', 'conf_piper', 'conf_espeak'):
            fr = a[i].astype(np.float32)[:STORE // 160 * 160].reshape(-1, 160)
            e = 10 * np.log10((fr ** 2).mean(1) + 1e-3)
            act = np.where(e > e.max() - 30)[0]
            dur[i] = (act[-1] - OFS // 160 + 1) * 0.01 if len(act) else 0
    np.save(PACKS / f'{split}_dur.npy', dur)


def main():
    if '--durations' in sys.argv:
        for sp in ('train', 'val', 'test'):
            durations(sp)
        return
    PACKS.mkdir(parents=True, exist_ok=True)
    items = collect_tts() + collect_mswc()
    print('tts+mswc items', len(items), flush=True)
    try:
        items += collect_gsc()
    except FileNotFoundError as e:
        print('no gsc', e)
    print('all speech items', len(items), flush=True)
    out = defaultdict(lambda: ([], []))
    dropped = Counter()
    with ProcessPoolExecutor(12) as ex:
        for i, res in enumerate(ex.map(speech_item, items, chunksize=256)):
            if res is None:
                dropped[items[i][1]['cat']] += 1
                continue
            row, meta = res
            out[meta['split']][0].append(row); out[meta['split']][1].append(meta)
    print('dropped (no onset)', dict(dropped))
    noise = []
    for fn in (esc_rows, proc_rows):
        rows, metas, nz = fn()
        for row, meta in zip(rows, metas):
            out[meta['split']][0].append(row); out[meta['split']][1].append(meta)
        noise += nz
    for sp, (rows, metas) in out.items():
        np.save(PACKS / f'{sp}.npy', np.stack(rows))
        (PACKS / f'{sp}.json').write_text(json.dumps(metas))
        print(sp, len(rows), Counter(m['cat'] for m in metas))
    np.save(PACKS / 'noise.npy', np.stack(noise))
    print('noise', len(noise))
    for sp in out:
        durations(sp)


if __name__ == '__main__':
    main()
