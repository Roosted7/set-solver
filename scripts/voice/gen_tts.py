"""
Synthesise "SET!" positives and confusable / conversational negatives with Piper (multi-speaker neural TTS)
and espeak-ng. Output: 16 kHz mono wavs + manifest under data/voice/tts/.

    python -I scripts/voice/gen_tts.py [--procs 12]

Speaker hold-out: for multi-speaker Piper models every 7th speaker id goes to 'val'; a few whole voices
(VAL_VOICES, incl. all 24 L2-ARCTIC non-native speakers) are never used for training.
"""

import argparse
import csv
import hashlib
import os
import random
import subprocess
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

ROOT = Path(__file__).resolve().parents[2]
if '.claude' in ROOT.parts:
    ROOT = Path(*ROOT.parts[:ROOT.parts.index('.claude')])
DATA = ROOT / 'data' / 'voice'
VOICES = DATA / 'piper_voices'
OUT = DATA / 'tts'
SR = 16000

VAL_VOICES = {'en_US-l2arctic-medium', 'en_US-ryan-medium', 'en_GB-cori-medium', 'en_US-kristin-medium',
              'nl_NL-pim-medium', 'nl_BE-nathalie-medium', 'nl_BE-flemishguy-medium', 'en_US-hfc_female-medium'}

# ---------------------------------------------------------------- texts
POS = {
    'en': ['Set!', 'Set!', 'Set!', 'SET!', 'Set.', 'set', 'Set!!', '[[ sˈɛt ]]', '[[ sˈɛːt ]]', '[[ sˈɛʔ ]]', '[[ sˈɛtʰ ]]'],
    'nl': ['Set!', 'Set!', 'SET!', 'Set.', 'set', '[[ sˈɛt ]]', '[[ sˈɛːt ]]'],
    'de': ['[[ sˈɛt ]]', '[[ sˈɛt ]]', '[[ sˈɛːt ]]', '[[ sˈɛtʰ ]]'],
}
CONF = {   # single words / short calls that sound like "set" or are typical game words
    'en': '''sit|sat|said|sets|set up|settle|seven|yes|less|bet|get|net|step|stop|set it|Seth|sad|sex|six|seat|ten|test|
        let|met|wet|pet|check|chess|jet|yet|sell|self|sent|cell|nest|best|rest|guess|said it|Sets!|Sit!|Stop!|Yes!|Get!|
        Bet!|Step!|Seven!|Less!|Net!|Sat!|Said!|Sent!|Sec!|Sense|Second|Success|Setting|Upset|Reset|Sunset|Asset|
        Set of cards|Settle down|Sets?|Yeah!|Yep!|Nope|No!|Okay|Wait!|Hey!|What?|Here!|There!|Got it!|Found one!|
        This one!|Oh!|Uh|Hmm|Ha ha ha|Wow!|Nice!|Yay!|Three|Two|One|Red|Green|Purple|Diamond|Oval|Squiggle|Striped|
        Solid|Snap!|Shh|Psst|Scat!|Seat!|Sex!|Six!|Ten!|Test!|Yet!|Jet!|Said so!|Sorry!|See?|So close!|Sad!|Sell!|
        Shed|Shell|Chess!|Head|Bed|Red!|Dead|Fed|Led|Them|Then|Stem|Sweat|Sect|Cent|Scent|Saint|Says|Seth!|Zed|Zest|
        Ssss|Tsss|Sh!|Hiss|Cough|Achoo|Mm-hmm|Uh-huh|Haha|Hehe|[[ sˈɪt ]]|[[ sˈæt ]]|[[ sˈɛts ]]|[[ sˈɛn ]]|
        [[ sˈɛf ]]|[[ sˈɛk ]]|[[ sˈɛp ]]|[[ zˈɛt ]]|[[ sˈʌt ]]|[[ sˈɑːt ]]|[[ ʃˈɛt ]]|[[ tʃˈɛt ]]|[[ fˈɛt ]]|[[ sˈɛtə ]]'''.split('|'),
    'nl': '''zet|zit|zat|zes|zeven|ze|zei|zeg|nee|ja|jaaa|net|met|het|wat|dat|weet|stop|stap|zet hem|geen set|
        ik heb er een|jij bent|wacht even|kijk|hier|daar|drie|twee|een|rood|groen|paars|goed zo|nee hoor|hè|oké|echt|
        slecht|zeker|zelf|Zet!|Ze!|Sets|Zes!|Stop!|Sorry|Snel!|Sst!|Zeg!|Zie je?|Zit!|Gezet|Ik zie het|Volgende|
        Schudden|Nog een keer|Ja!|Nee!|Jawel|Zat!|Zeven!|Pech|Wauw|Hoera|Haha|Hm|Zeker!|Zelf!|Set up|Settelen|
        [[ zˈɛt ]]|[[ sˈɪt ]]|[[ sˈɛts ]]|[[ sˈɛn ]]|[[ zˈɛs ]]|[[ zˈɑt ]]|[[ ʃˈɛt ]]'''.split('|'),
    'de': '''Satz|sitzt|setzt|jetzt|nett|Bett|Zett|sechs|sieben|ja|nein|stopp|fest|Test|es|was|das|weg|Sekt|
        Sex|sehr|See|Fett|Pech|Schatz|Spatz|Set up|Sets|Zettel|[[ zˈɛt ]]|[[ sˈɪt ]]|[[ sˈɛts ]]|[[ zˈɛks ]]'''.split('|'),
}
PHRASES = {
    'en': '''Is that a set?|I think there is no set.|Your turn.|Deal three more cards.|Let me see.|Wait, that's not a set.|
        I set the table.|Where did you put it?|Good game!|That was fast.|No way!|I almost had it.|Hold on.|Are you sure?|
        Look at this one.|Come on!|I'm thinking.|Seven, eight, nine.|So, what now?|Seriously?|Sit down please.|
        Settle down.|Stop it!|Sorry, my bad.|So close!|Same color.|Second one.|Shuffle the cards.|Shall we play again?|
        Set the timer.|Sets are hard today.|She said yes.|Ten points.|Get it?|Let's go!|That's a set, right?|
        Two red ovals and a green one.|Hmm, maybe.|Oh no, not again.|Can I have some water?|What time is it?'''.split('|'),
    'nl': '''Is dat een set?|Ik denk dat er geen set is.|Jouw beurt.|Leg er drie bij.|Even kijken.|Wacht, dat is geen set.|
        Zet hem daar maar neer.|Waar heb je hem gelegd?|Goed gespeeld!|Dat ging snel.|Echt niet!|Ik had hem bijna.|
        Weet je het zeker?|Kijk eens naar deze.|Kom op!|Ik denk na.|Zeven, acht, negen.|Zit stil.|Stop ermee!|
        Sorry, mijn fout.|Zelfde kleur.|Schud de kaarten.|Zullen we nog een keer?|Twee rode ovalen en een groene.|
        Hè, nee toch.|Mag ik wat water?|Hoe laat is het?|Zes punten voor mij.'''.split('|'),
    'de': '''Ist das ein Set?|Du bist dran.|Noch drei Karten.|Warte mal.|Gutes Spiel!|Setz dich hin.|Jetzt aber.'''.split('|'),
}
PHRASES = {k: [s.strip() for s in v] for k, v in PHRASES.items()}
CONF = {k: [s.strip() for s in v] for k, v in CONF.items()}


def lang_of(voice):
    return voice.split('_')[0]


def save(path, x, sr):
    x = np.asarray(x, np.float32)
    if sr != SR:
        g = np.gcd(sr, SR)
        x = resample_poly(x, SR // g, sr // g).astype(np.float32)
    m = np.abs(x).max()
    if m < 1e-4:
        return False
    x = x / m * 0.7
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(path, x, SR, subtype='PCM_16')
    return True


_VOICES = {}


def _voice(name):
    """Load a Piper voice once per worker process, single-threaded (we run many workers)."""
    if name not in _VOICES:
        import json
        import onnxruntime as ort
        from piper_tts import PiperVoice
        from piper_tts.config import PiperConfig
        so = ort.SessionOptions(); so.intra_op_num_threads = 1; so.inter_op_num_threads = 1
        _VOICES[name] = PiperVoice(config=PiperConfig.from_dict(json.loads(Path(f'{VOICES / name}.onnx.json').read_text())),
                                   session=ort.InferenceSession(str(VOICES / f'{name}.onnx'), sess_options=so,
                                                                providers=['CPUExecutionProvider']))
    return _VOICES[name]


def piper_job(args):
    voice, speakers, n_pos, n_conf, n_phr, seed = args
    from piper_tts import SynthesisConfig
    v = _voice(voice)
    lang = lang_of(voice)
    rows = []
    for spk in speakers:
        rng = random.Random(f'{seed}-{voice}-{spk}')
        if voice in VAL_VOICES:
            split = 'val'
        else:
            split = 'val' if (spk is not None and spk % 7 == 3) else 'train'
        items = [('pos', t) for t in rng.choices(POS[lang], k=n_pos)] + \
                [('conf', t) for t in rng.sample(CONF[lang], k=min(n_conf, len(CONF[lang])))] + \
                [('phrase', t) for t in rng.sample(PHRASES[lang], k=min(n_phr, len(PHRASES[lang])))]
        for i, (kind, text) in enumerate(items):
            cfg = SynthesisConfig(speaker_id=spk, length_scale=rng.uniform(0.7, 1.35),
                                  noise_scale=rng.uniform(0.4, 0.9), noise_w_scale=rng.uniform(0.5, 1.1))
            sp = 'x' if spk is None else spk
            name = f'{kind}_{seed}_{i:02d}_{hashlib.md5(text.encode()).hexdigest()[:6]}.wav'
            path = OUT / 'piper' / voice / str(sp) / name
            row = [str(path.relative_to(DATA)), 'piper', voice, f'{voice}/{sp}', split, int(kind == 'pos'), kind, text]
            if path.exists():      # resumable
                rows.append(row)
                continue
            try:
                audio = np.concatenate([c.audio_float_array for c in v.synthesize(text, syn_config=cfg)])
            except Exception as e:  # noqa: BLE001 - unknown phonemes etc.
                print('fail', voice, text, e)
                continue
            if save(path, audio, v.config.sample_rate):
                rows.append(row)
    return rows


def espeak_jobs(rng):
    variants = '''m1 m2 m3 m4 m5 m6 m7 m8 f1 f2 f3 f4 f5 klatt klatt2 klatt3 klatt4 klatt5 klatt6 adam Alex Alicia Andrea
        Andy Annie antonio aunty belinda benjamin boris caleb david Denis ed edward Gene gustave Henrique Hugo ian
        iven iven2 iven3 Jacky john linda marcelo Marco Mario max Michael michel miguel Mike paul pedro quincy Reed
        rob robert steph steph2 steph3 Storm zac anika norbert sandro shelby travis victor grandpa grandma croak'''.split()
    langs = {'en-us': 'en', 'en-gb': 'en', 'en-gb-scotland': 'en', 'en-gb-x-rp': 'en', 'en-029': 'en',
             'en-us-nyc': 'en', 'nl': 'nl', 'af': 'nl', 'de': 'de'}
    jobs = []
    for var in variants:
        split = 'val' if var in ('m4', 'f3', 'klatt4', 'Andy', 'linda', 'steph3', 'grandma', 'Storm') else 'train'
        for _ in range(6):
            lv = rng.choice(list(langs))
            lang = langs[lv]
            p, s = rng.randint(25, 90), rng.randint(110, 230)
            for kind, pool, k in (('pos', POS[lang], 2), ('conf', CONF[lang], 3), ('phrase', PHRASES[lang], 1)):
                for t in rng.sample(pool, k=k):
                    t2 = t.replace('[[ ', '[[').replace(' ]]', ']]')
                    if t2.startswith('[['):   # espeak phoneme mnemonics differ from IPA; use plain spellings
                        continue
                    jobs.append((var, lv, p, s, kind, t, split))
    return jobs


def espeak_job(j):
    var, lv, p, s, kind, text, split = j
    name = f'{kind}_{lv}_{p}_{s}_{hashlib.md5(text.encode()).hexdigest()[:6]}.wav'
    path = OUT / 'espeak' / var / name
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.raw.wav')
    subprocess.run(['espeak-ng', '-v', f'{lv}+{var}', '-p', str(p), '-s', str(s), '-w', str(tmp), text],
                   check=True, capture_output=True)
    x, sr = sf.read(tmp, dtype='float32')
    tmp.unlink()
    if not save(path, x, sr):
        return None
    return [str(path.relative_to(DATA)), 'espeak', 'espeak', f'espeak/{var}', split, int(kind == 'pos'), kind, text]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--procs', type=int, default=12)
    a = ap.parse_args()
    import json
    jobs = []
    for f in sorted(VOICES.glob('*.onnx')):
        voice = f.stem
        cfg = json.loads(Path(str(f) + '.json').read_text())
        nspk = cfg.get('num_speakers', 1)
        if nspk > 1:
            per = {'en_US-libritts_r-medium': (5, 9, 2), 'de_DE-mls-medium': (4, 6, 1)}.get(voice, (10, 18, 3))
            spks = list(range(nspk))
            for i in range(0, nspk, 8):
                jobs.append((voice, spks[i:i + 8], *per, 1))
        else:
            for rep in range(4):   # single-speaker voices: several passes with different random settings
                jobs.append((voice, [None], 12, 30, 6, rep))
    rows = []
    with ProcessPoolExecutor(a.procs) as ex:
        for r in ex.map(piper_job, jobs):
            rows += r
            print(len(rows), r[0][2] if r else '', flush=True)
        for r in ex.map(espeak_job, espeak_jobs(random.Random(0)), chunksize=16):
            if r:
                rows.append(r)
    with open(OUT / 'manifest.csv', 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(['path', 'engine', 'voice', 'speaker', 'split', 'label', 'kind', 'text'])
        w.writerows(rows)
    print('rows', len(rows), 'pos', sum(r[5] for r in rows))


if __name__ == '__main__':
    os.environ.setdefault('OMP_NUM_THREADS', '1')
    main()
