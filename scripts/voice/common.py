"""Shared constants and helpers for the voice scripts (paths, onset detection, clip geometry)."""

from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if '.claude' in ROOT.parts:                     # git worktree: data and runs live in the main checkout
    ROOT = Path(*ROOT.parts[:ROOT.parts.index('.claude')])
DATA = ROOT / 'data' / 'voice'
RUNS = ROOT / 'runs' / 'voice'
REPO = Path(__file__).resolve().parents[2]      # the checkout this script lives in (docs/ is written here)

SR = 16000
ONSET = 2400          # model input: the detected onset 0.15 s into the clip ...
CLIP = ONSET + 5280   # ... and 0.33 s after it (mic.js decides <= 320 ms after the onset, + one 16 ms frame)
STORE = 24000         # stored source clips: 1.5 s ...
OFS = 8000            # ... with their onset at 0.5 s (room for jitter / speed changes)


def envelope_db(x, frame=160, hop=80):
    """Short-time energy in dB, 10 ms frames every 5 ms."""
    if len(x) < frame:
        x = np.pad(x, (0, frame - len(x)))
    n = 1 + (len(x) - frame) // hop
    idx = np.arange(frame)[None] + hop * np.arange(n)[:, None]
    return 10 * np.log10((x[idx] ** 2).mean(1) + 1e-10)


def onset_main(x, max_back=0.35, hop=80):
    """Onset of the loudest event: walk back from the energy peak while the level stays above a floor-
    relative threshold. Returns (lo, hi) in samples: lo = first audible part (the /s/ of "set"),
    hi = where it gets loud (the vowel). None when there is no clear event."""
    d = envelope_db(x, hop=hop)
    floor, peak = np.percentile(d, 10), d.max()
    if peak - floor < 12:
        return None
    thr_lo, thr_hi = max(floor + 10, peak - 40), peak - 12
    ip = int(np.argmax(d))
    i, gap, lim = ip, 0, max(0, ip - int(max_back * SR / hop))
    lo = ip
    while i > lim:
        i -= 1
        if d[i] > thr_lo:
            lo, gap = i, 0
        else:
            gap += 1
            if gap > 3:
                break
    hi = lo + int(np.argmax(d[lo:ip + 1] > thr_hi))
    return lo * hop, hi * hop


def onsets_forward(x, rise=12, min_gap=0.3, hop=80):
    """Event onsets in a longer recording: frames that rise >= `rise` dB above the recent minimum."""
    d = envelope_db(x, hop=hop)
    floor = np.percentile(d, 10)
    out, last = [], -10 ** 9
    w = 10
    for i in range(w, len(d)):
        if d[i] > floor + 15 and d[i] - d[i - w:i].min() > rise and (i - last) * hop > min_gap * SR:
            # step back to where the rise starts
            j = i
            while j > i - w and d[j - 1] > d[i - w:i].min() + 6:
                j -= 1
            out.append(j * hop)
            last = i
    return out


def place(x, onset):
    """Put clip x into a STORE-long int16 row with sample `onset` at OFS."""
    row = np.zeros(STORE, np.float32)
    a = OFS - onset
    s0, s1 = max(0, -a), min(len(x), STORE - a)
    if s1 > s0:
        row[a + s0:a + s1] = x[s0:s1]
    return np.clip(row * 32767, -32768, 32767).astype(np.int16)
