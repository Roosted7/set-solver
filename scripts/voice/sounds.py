"""Procedural non-speech sounds that happen around a SET table: claps, knocks, card shuffles and deals,
beeps / notification tones (incl. the app's own beep), hisses, clicks, thumps, whistles, breaths.
Every generator returns (float32 audio at 16 kHz, onset sample of the first event)."""

import numpy as np
from scipy.signal import butter, sosfilt

SR = 16000


def _bp(x, lo, hi, order=2):
    lo, hi = max(lo, 20), min(hi, SR / 2 - 100)
    if hi <= lo + 50:
        return x
    return sosfilt(butter(order, [lo, hi], 'bandpass', fs=SR, output='sos'), x).astype(np.float32)


def _env(n, attack, decay, rng):
    t = np.arange(n) / SR
    a = np.clip(t / max(attack, 1e-4), 0, 1)
    return (a * np.exp(-t / max(decay, 1e-4))).astype(np.float32)


def _noise(n, rng, color=0.0):
    x = rng.standard_normal(n).astype(np.float32)
    if color:
        f = np.fft.rfft(x)
        f /= np.maximum(np.arange(len(f)), 1) ** (color / 2)
        x = np.fft.irfft(f, n).astype(np.float32)
    return x / (np.abs(x).max() + 1e-9)


def _place(events, total, rng):
    out = np.zeros(total, np.float32)
    for pos, ev, amp in events:
        e = ev[:max(0, total - pos)]
        out[pos:pos + len(e)] += amp * e
    return out


def clap(rng, total):
    k = rng.choice([1, 1, 2, 3, 6])
    evs, pos = [], int(rng.uniform(0.3, 0.5) * SR)
    first = pos
    for _ in range(k):
        n = int(SR * 0.12)
        e = _bp(_noise(n, rng), rng.uniform(500, 1500), rng.uniform(2500, 6000)) * _env(n, 0.001, rng.uniform(0.008, 0.03), rng)
        evs.append((pos, e, rng.uniform(0.6, 1)))
        pos += int(rng.uniform(0.12, 0.45) * SR)
    return _place(evs, total, rng), first


def knock(rng, total):
    k = rng.choice([1, 2, 3, 4])
    evs, pos = [], int(rng.uniform(0.3, 0.5) * SR)
    first = pos
    f0 = rng.uniform(70, 450)
    for _ in range(k):
        n = int(SR * 0.25)
        t = np.arange(n) / SR
        body = sum(np.sin(2 * np.pi * f0 * m * t + rng.uniform(0, 6)) * rng.uniform(0.2, 1) / m for m in (1, 2.3, 3.7))
        e = body * np.exp(-t / rng.uniform(0.015, 0.08))
        click = _bp(_noise(n, rng), 1000, 7000) * _env(n, 0.0002, 0.003, rng)
        evs.append((pos, (e + rng.uniform(0.1, 0.8) * click).astype(np.float32), rng.uniform(0.6, 1)))
        pos += int(rng.uniform(0.1, 0.3) * SR)
    return _place(evs, total, rng), first


def shuffle(rng, total):
    """Riffle shuffle: a dense burst of tiny card clicks, sometimes with the bridge 'whirr'."""
    start = int(rng.uniform(0.3, 0.5) * SR)
    dur = rng.uniform(0.4, 1.4)
    nclick = int(dur * rng.uniform(40, 120))
    times = np.sort(rng.uniform(0, dur, nclick))
    evs = []
    n = int(SR * 0.006)
    for tt in times:
        c = _bp(_noise(n, rng), rng.uniform(800, 2500), rng.uniform(4000, 7900)) * _env(n, 0.0003, rng.uniform(0.0008, 0.003), rng)
        a = np.sin(np.pi * tt / dur) ** 0.5 * rng.uniform(0.4, 1)
        evs.append((start + int(tt * SR), c, a))
    out = _place(evs, total, rng)
    if rng.random() < 0.5:   # bridge: the cards cascading back
        n2 = int(rng.uniform(0.2, 0.5) * SR)
        b = _bp(_noise(n2, rng), 1500, 7000) * np.hanning(n2).astype(np.float32) * rng.uniform(0.2, 0.6)
        p = start + int(dur * SR)
        out[p:p + n2] += b[:max(0, total - p)]
    return out, start


def deal(rng, total):
    """Dealing cards onto the table: short swish (slide) + soft slap, a few times."""
    k = rng.choice([1, 2, 3, 3, 4])
    evs, pos = [], int(rng.uniform(0.3, 0.5) * SR)
    first = pos
    for _ in range(k):
        n = int(rng.uniform(0.05, 0.2) * SR)
        sw = _bp(_noise(n, rng), rng.uniform(800, 2000), rng.uniform(4000, 7900)) * np.hanning(n).astype(np.float32)
        m = int(0.04 * SR)
        slap = _bp(_noise(m, rng), 200, 5000) * _env(m, 0.0005, rng.uniform(0.003, 0.012), rng)
        e = np.concatenate([sw * rng.uniform(0.2, 0.8), slap * rng.uniform(0.4, 1)])
        evs.append((pos, e.astype(np.float32), 1.0))
        pos += int(rng.uniform(0.2, 0.6) * SR)
    return _place(evs, total, rng), first


def tone(rng, total):
    """Beeps / chimes / notification tones. 25 % are the app's own two-tone square beep."""
    start = int(rng.uniform(0.3, 0.5) * SR)
    out = np.zeros(total, np.float32)
    if rng.random() < 0.25:   # sound.js beep(): square 880 Hz then 1320 Hz, 0.18 s each, 0.12 s apart
        for i, f in enumerate((880, 1320)):
            n = int(0.2 * SR)
            t = np.arange(n) / SR
            env = np.minimum(1, t / 0.01) * np.exp(-np.maximum(0, t - 0.01) / 0.05)
            sq = np.sign(np.sin(2 * np.pi * f * t)) * env
            p = start + int(i * 0.12 * SR)
            out[p:p + n] += 0.5 * sq[:max(0, total - p)]
        return out, start
    k = rng.choice([1, 1, 2, 3])
    pos = start
    for _ in range(k):
        n = int(rng.uniform(0.05, 0.5) * SR)
        t = np.arange(n) / SR
        f = rng.uniform(300, 4000)
        kind = rng.integers(4)
        ph = 2 * np.pi * f * t * (1 + rng.uniform(-0.3, 0.3) * t / t[-1] * (rng.random() < 0.3))
        w = [np.sin(ph), np.sign(np.sin(ph)), 2 / np.pi * np.arcsin(np.sin(ph)), np.sin(ph) + 0.5 * np.sin(2 * ph) + 0.3 * np.sin(3 * ph)][kind]
        env = np.minimum(1, t / 0.005) * (np.exp(-t / rng.uniform(0.05, 0.5)) if rng.random() < 0.6 else 1)
        out[pos:pos + n] += (0.5 * w * env)[:max(0, total - pos)].astype(np.float32)
        pos += n + int(rng.uniform(0.02, 0.2) * SR)
        if pos >= total:
            break
    return out, start


def hiss(rng, total):
    """'sss' / 'shh' / 'tsk' like fricative noise without a vowel: a classic false trigger for 'set'."""
    start = int(rng.uniform(0.3, 0.5) * SR)
    n = int(rng.uniform(0.05, 0.5) * SR)
    lo = rng.uniform(1500, 5000)
    e = _bp(_noise(n, rng), lo, rng.uniform(lo + 1500, 7900), order=3) * np.hanning(n).astype(np.float32) ** rng.uniform(0.3, 1)
    out = np.zeros(total, np.float32)
    out[start:start + n] = e[:max(0, total - start)]
    if rng.random() < 0.3:   # followed by a click ('ts', 'tsk')
        m = int(0.01 * SR)
        p = start + n
        out[p:p + m] += (_noise(m, rng) * _env(m, 0.0002, 0.002, rng))[:max(0, total - p)]
    return out, start


def thump(rng, total):
    """Mic handling, table bumps, footsteps, chair moves: low-frequency thumps and scrapes."""
    start = int(rng.uniform(0.3, 0.5) * SR)
    out = np.zeros(total, np.float32)
    if rng.random() < 0.6:
        n = int(0.3 * SR)
        t = np.arange(n) / SR
        e = np.sin(2 * np.pi * rng.uniform(25, 120) * t) * np.exp(-t / rng.uniform(0.02, 0.12))
        e += 0.3 * _bp(_noise(n, rng), 50, 800) * np.exp(-t / 0.02)
        out[start:start + n] = e[:max(0, total - start)]
    else:   # scrape
        n = int(rng.uniform(0.15, 0.6) * SR)
        t = np.arange(n) / SR
        f = rng.uniform(200, 1500) * (1 + 0.3 * np.sin(2 * np.pi * rng.uniform(2, 15) * t))
        e = np.sin(2 * np.pi * np.cumsum(f) / SR) * 0.5 + _bp(_noise(n, rng), 300, 4000)
        out[start:start + n] = (e * np.hanning(n))[:max(0, total - start)]
    return out, start


def whistle(rng, total):
    start = int(rng.uniform(0.3, 0.5) * SR)
    n = int(rng.uniform(0.15, 0.8) * SR)
    t = np.arange(n) / SR
    f = rng.uniform(800, 3000) * (1 + 0.02 * np.sin(2 * np.pi * 5 * t) + rng.uniform(-0.3, 0.3) * t / t[-1])
    e = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.hanning(n) + 0.05 * _noise(n, rng)
    out = np.zeros(total, np.float32)
    out[start:start + n] = e[:max(0, total - start)]
    return out, start


def click(rng, total):
    """Single clicks / pops / taps (pen, phone screen, mouse)."""
    start = int(rng.uniform(0.3, 0.5) * SR)
    out = np.zeros(total, np.float32)
    pos = start
    for _ in range(rng.choice([1, 1, 2, 3])):
        m = int(0.02 * SR)
        c = _bp(_noise(m, rng), rng.uniform(100, 2000), rng.uniform(3000, 7900)) * _env(m, 0.0002, rng.uniform(0.001, 0.006), rng)
        out[pos:pos + m] += c[:max(0, total - pos)]
        pos += int(rng.uniform(0.05, 0.4) * SR)
        if pos >= total:
            break
    return out, start


def breath(rng, total):
    start = int(rng.uniform(0.3, 0.5) * SR)
    n = int(rng.uniform(0.2, 0.8) * SR)
    e = _bp(_noise(n, rng, color=1.0), rng.uniform(100, 500), rng.uniform(1500, 5000)) * np.hanning(n).astype(np.float32)
    out = np.zeros(total, np.float32)
    out[start:start + n] = e[:max(0, total - start)]
    return out, start


GENERATORS = {'clap': clap, 'knock': knock, 'shuffle': shuffle, 'deal': deal, 'tone': tone, 'hiss': hiss,
              'thump': thump, 'whistle': whistle, 'click': click, 'breath': breath}
WEIGHTS = {'clap': 1.5, 'knock': 1.5, 'shuffle': 2, 'deal': 2, 'tone': 1.5, 'hiss': 1.5, 'thump': 1, 'whistle': 0.5,
           'click': 1, 'breath': 0.7}


def make(rng, total=SR * 3 // 2):
    names = list(GENERATORS)
    p = np.array([WEIGHTS[n] for n in names]); p /= p.sum()
    name = names[rng.choice(len(names), p=p)]
    x, on = GENERATORS[name](rng, total)
    x = x / (np.abs(x).max() + 1e-9)
    return name, x.astype(np.float32), on


def colored_noise(rng, n):
    """Stationary background noise: white..brown, optionally band-limited, with slow level wobble."""
    x = _noise(n, rng, color=rng.uniform(0, 2))
    if rng.random() < 0.4:
        lo = rng.uniform(20, 1000)
        x = _bp(x, lo, rng.uniform(lo + 500, 7900))
    wob = 1 + rng.uniform(0, 0.5) * np.sin(2 * np.pi * rng.uniform(0.1, 2) * np.arange(n) / SR + rng.uniform(0, 6))
    x = x * wob
    return (x / (np.abs(x).max() + 1e-9)).astype(np.float32)
