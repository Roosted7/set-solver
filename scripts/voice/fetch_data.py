"""
Download the raw audio used to train the "SET!" keyword model (see README.md for licenses).

    python -I scripts/voice/fetch_data.py mswc   # Multilingual Spoken Words: selected en/nl shards, streamed, filtered
    python -I scripts/voice/fetch_data.py gsc    # Google Speech Commands v2 (full)
    python -I scripts/voice/fetch_data.py esc50  # ESC-50 environmental sounds
    python -I scripts/voice/fetch_data.py piper  # Piper TTS voice models
    python -I scripts/voice/fetch_data.py all

Everything lands in data/voice/ of the main checkout (gitignored). Archives are streamed and only the
clips we keep are written, so the multi-GB MSWC shards never hit the disk.
"""

import json
import random
import sys
import tarfile
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if '.claude' in ROOT.parts:                      # running from a git worktree: data lives in the main checkout
    ROOT = Path(*ROOT.parts[:ROOT.parts.index('.claude')])
DATA = ROOT / 'data' / 'voice'

HF = 'https://huggingface.co/datasets/MLCommons/ml_spoken_words/resolve/main/data/wav'
# MSWC shards are sorted alphabetically by keyword; these hold the words we care about (found by listing
# the first member of every shard): en train 60-63 = said..skid, 66 = stampede..streaming (step, stop),
# 29 get, 41 less, 48 net, 9 bet, 69 ten, 86 yes; dev/test 7-8 = planning..that, 11 = world..
MSWC_SHARDS = {
    ('en', 'train'): [60, 61, 62, 63, 66, 29, 41, 48, 9, 69, 86],
    ('en', 'dev'): [7, 8, 11, 4],
    ('en', 'test'): [7, 8, 11, 4, 5],
    ('nl', 'train'): [0, 1, 2, 3],
    ('nl', 'dev'): [0],
    ('nl', 'test'): [0],
}
# kept completely (targets + confusables); other words are subsampled (generic real-speech negatives)
KEEP = {
    'en': set('''set sets settle settled settles settling setting settings setup upset reset seven seventh seventy
        sit sits sat said sad seat seats sex six sixty yes less bet bets get gets net nets step steps stop stops
        ten test let lets met wet pet sell sells self sent sense shed shell check chess jet debt says saint seth
        best rest west nest guess mess yet head bed red dead fed led them then stem sweat sect second sec
        sell seldom selfish cell cells center central session sector secret seventeen several severe sexy
        excess access success essay estate state stay stated set's sets'''.split()),
    'nl': set('''set sets zet zetten zette zat zit zitten zes zestig zeven zeventig ze zei zeg zegt zelf zeker zee
        nee ja net met het wat dat weet stop stap stoppen sec seks zetel zeep zegen zend zending zesde
        echt recht slecht gezet bezet opzet'''.split()),
}
OTHER_FRAC = 0.06
MAX_OTHER_PER_WORD = 40


def fetch_mswc_shard(lang, split, n):
    out = DATA / 'mswc' / lang / split
    done = out / f'.done_{n}'
    if done.exists():
        return f'{lang}/{split}/{n}: cached'
    rng = random.Random(f'{lang}{split}{n}')
    url = f'{HF}/{lang}/{split}/audio/{n}.tar.gz'
    kept = seen = 0
    per_word = {}
    with urllib.request.urlopen(url, timeout=120) as r, tarfile.open(fileobj=r, mode='r|gz') as tf:
        for m in tf:
            if not m.isfile() or not m.name.endswith('.wav'):
                continue
            seen += 1
            name = Path(m.name).name                      # e.g. set_common_voice_en_123.wav
            word = name.split('_common_voice_')[0]
            if word not in KEEP[lang]:
                c = per_word.get(word, 0)
                if c >= MAX_OTHER_PER_WORD or rng.random() > OTHER_FRAC:
                    continue
                per_word[word] = c + 1
            dst = out / word / name
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(tf.extractfile(m).read())
            kept += 1
    done.write_text(f'{seen} {kept}\n')
    return f'{lang}/{split}/{n}: kept {kept}/{seen}'


def mswc():
    for lang in ('en', 'nl'):                            # speaker / gender metadata
        d = DATA / 'mswc' / lang
        d.mkdir(parents=True, exist_ok=True)
        if not (d / 'splits' / 'train.csv').exists():
            url = f'https://huggingface.co/datasets/MLCommons/ml_spoken_words/resolve/main/data/splits/{lang}/splits.tar.gz'
            with urllib.request.urlopen(url, timeout=120) as r, tarfile.open(fileobj=r, mode='r|gz') as tf:
                for m in tf:
                    if m.isfile() and m.name.endswith('.csv'):   # LINK,WORD,VALID,SPEAKER,GENDER
                        (d / 'splits').mkdir(exist_ok=True)
                        (d / 'splits' / Path(m.name).name).write_bytes(tf.extractfile(m).read())
    jobs = [(l, s, n) for (l, s), ns in MSWC_SHARDS.items() for n in ns]
    with ThreadPoolExecutor(4) as ex:
        for msg in ex.map(lambda j: fetch_mswc_shard(*j), jobs):
            print(msg, flush=True)


def gsc():
    out = DATA / 'gsc'
    if (out / '.done').exists():
        return print('gsc cached')
    out.mkdir(parents=True, exist_ok=True)
    url = 'http://download.tensorflow.org/data/speech_commands_v0.02.tar.gz'
    with urllib.request.urlopen(url, timeout=120) as r, tarfile.open(fileobj=r, mode='r|gz') as tf:
        for m in tf:
            if m.isfile() and '..' not in m.name and not m.name.startswith('/'):
                dst = out / m.name.lstrip('./')
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.write_bytes(tf.extractfile(m).read())
    (out / '.done').write_text('ok\n')
    print('gsc done')


def esc50():
    out = DATA / 'esc50'
    if (out / '.done').exists():
        return print('esc50 cached')
    out.mkdir(parents=True, exist_ok=True)
    url = 'https://github.com/karoldvl/ESC-50/archive/master.zip'
    zp = DATA / 'dl' / 'esc50.zip'
    zp.parent.mkdir(parents=True, exist_ok=True)
    import subprocess   # curl: resumable, GitHub archive downloads tend to break off
    for _ in range(10):
        if subprocess.run(['curl', '-sSL', '--retry', '5', '-C', '-', '-o', str(zp), url]).returncode == 0:
            break
    with zipfile.ZipFile(zp) as z:
        for n in z.namelist():
            if (n.endswith('.wav') or n.endswith('esc50.csv') or n.endswith('LICENSE')) and '..' not in n:
                dst = out / Path(n).name if not n.endswith('.wav') else out / 'audio' / Path(n).name
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.write_bytes(z.read(n))
    (out / '.done').write_text('ok\n')
    print('esc50 done')


PIPER_VOICES = '''en_US-libritts_r-medium en_GB-vctk-medium en_US-l2arctic-medium en_US-arctic-medium en_GB-aru-medium
    en_GB-semaine-medium nl_NL-mls-medium de_DE-mls-medium de_DE-thorsten_emotional-medium
    en_US-amy-medium en_US-ryan-medium en_US-lessac-medium en_US-joe-medium en_US-john-medium en_US-kristin-medium
    en_US-kusal-medium en_US-norman-medium en_US-bryce-medium en_US-hfc_female-medium en_US-hfc_male-medium
    en_US-sam-medium en_US-reza_ibrahim-medium en_US-ljspeech-medium en_US-kathleen-low en_US-danny-low
    en_GB-alan-medium en_GB-alba-medium en_GB-cori-medium en_GB-jenny_dioco-medium en_GB-northern_english_male-medium
    en_GB-southern_english_female-low nl_BE-flemishguy-medium nl_BE-nathalie-medium nl_BE-rdh-medium
    nl_NL-alex-medium nl_NL-pim-medium nl_NL-ronnie-medium nl_NL-mls_5809-low nl_NL-mls_7432-low'''.split()


def piper():
    base = 'https://huggingface.co/rhasspy/piper-voices/resolve/main/'
    out = DATA / 'piper_voices'
    out.mkdir(parents=True, exist_ok=True)
    index = json.loads(urllib.request.urlopen(base + 'voices.json', timeout=60).read())

    def one(key):
        for f in index[key]['files']:
            if f.endswith('.onnx') or f.endswith('.onnx.json') or f.endswith('MODEL_CARD'):
                dst = out / (Path(f).name if not f.endswith('MODEL_CARD') else key + '.MODEL_CARD')
                if not dst.exists():
                    dst.write_bytes(urllib.request.urlopen(base + f, timeout=300).read())
        return key
    with ThreadPoolExecutor(4) as ex:
        for k in ex.map(one, PIPER_VOICES):
            print('piper', k, flush=True)


if __name__ == '__main__':
    what = sys.argv[1:] or ['all']
    for w in (['piper', 'esc50', 'gsc', 'mswc'] if 'all' in what else what):
        globals()[w]()
