"""On-the-fly augmentation (GPU) for the voice model. See train.py for how it is used."""

import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from common import CLIP, DATA, OFS, ONSET, SR, STORE  # noqa: E402  (defaults; Augmenter takes clip/onset)

PACKS = DATA / 'packs'


# Piper's MLS-based multi-speaker voices (nl_NL-mls, de_DE-mls) babble for 0.6-2.5 s on a single word:
# unusable. Other TTS "set" renders whose active part (within 30 dB of the peak) is > 0.85 s or < 0.12 s
# are dropped too ({split}_dur.npy, written by prep_clips.py).
BAD_VOICES = {'piper:nl_NL-mls-medium', 'piper:de_DE-mls-medium'}


def load_pack(split, mmap=False, drop_bad=True):
    a = np.load(PACKS / f'{split}.npy', mmap_mode='r' if mmap else None)
    meta = json.loads((PACKS / f'{split}.json').read_text())
    dur = PACKS / f'{split}_dur.npy'
    dur = np.load(dur) if dur.exists() else np.full(len(meta), 0.4)
    for m, d in zip(meta, dur):
        tts = m['src'].startswith(('piper', 'espeak'))
        m['bad'] = bool(drop_bad and (m['src'] in BAD_VOICES or (tts and m['label'] == 1 and not 0.12 <= d <= 0.85)))
    return a, meta


def _db(x):
    return 10 ** (x / 20)


class Augmenter:
    def __init__(self, train_pack, dev, clip=CLIP, onset=ONSET):
        self.dev, self.clip, self.onset = dev, clip, onset
        self.audio, self.meta = train_pack
        cats = np.array([m['cat'] for m in self.meta])
        lab = np.array([m['label'] for m in self.meta])
        self.dv = np.array([m.get('dv', 0) for m in self.meta])
        self.speech_bg = np.where((lab == 0) & np.isin(cats, ['word_mswc', 'gsc', 'phrase_piper', 'conf_mswc']))[0]
        self.event_bg = np.where(np.isin(cats, ['esc', 'proc']))[0]
        self.noise = torch.as_tensor(np.load(PACKS / 'noise.npy'), device=dev)       # int16 [M, STORE]
        self.freqs = torch.fft.rfftfreq(self.clip, 1 / SR).to(dev)
        self.n = torch.arange(self.clip, device=dev, dtype=torch.float32)

    # ------------------------------------------------------------------ CPU side
    def gather(self, idx, kind, rng, audio=None):
        """Rows for the batch + background rows (babble / table sounds), all int16 numpy."""
        audio = self.audio if audio is None else audio
        B = len(idx)
        main = np.zeros((B, STORE), np.int16)
        ok = idx >= 0
        main[ok] = audio[idx[ok]]
        bg_type = rng.choice(4, B, p=[0.25, 0.42, 0.15, 0.18])      # none / noise pool / babble / event
        bg_type[kind == 1] = rng.choice([1, 2, 3], (kind == 1).sum(), p=[0.6, 0.2, 0.2])
        bg_type[kind == 2] = 2
        rows, owner = [], []
        for b in np.where(bg_type == 2)[0]:
            for _ in range(rng.integers(2, 5)):
                rows.append(self.speech_bg[rng.integers(len(self.speech_bg))]); owner.append(b)
        for b in np.where(bg_type == 3)[0]:
            rows.append(self.event_bg[rng.integers(len(self.event_bg))]); owner.append(b)
        bg = self.audio[np.array(rows, int)] if rows else np.zeros((0, STORE), np.int16)
        return main, bg, np.array(owner, int), bg_type

    # ------------------------------------------------------------------ GPU side
    def crop(self, rows, s0, f):
        """out[n] = rows[s0 + (n - self.onset) * f] with linear interpolation (speed change around the onset)."""
        pos = s0[:, None] + (self.n[None] - self.onset) * f[:, None]
        i0 = pos.floor()
        fr = pos - i0
        i0 = i0.long()
        valid = (i0 >= 0) & (i0 < STORE - 1)
        i0 = i0.clamp(0, STORE - 2)
        r = rows.float() / 32768
        return (r.gather(1, i0) * (1 - fr) + r.gather(1, i0 + 1) * fr) * valid

    def eq(self, x, rng, p=0.8, phone=0.08):
        B = x.shape[0]
        sel = torch.as_tensor(rng.random(B) < p, device=self.dev)
        f = self.freqs.clamp(min=40)[None]
        lf = torch.log2(f / 1000)
        g = torch.as_tensor(rng.uniform(-5, 5, B), device=self.dev, dtype=torch.float32)[:, None] * lf  # tilt dB/oct
        lp = torch.as_tensor(np.where(rng.random(B) < 0.3, rng.uniform(2500, 7500, B), 1e9), device=self.dev, dtype=torch.float32)[:, None]
        hp = torch.as_tensor(np.where(rng.random(B) < 0.3, rng.uniform(80, 500, B), 1.0), device=self.dev, dtype=torch.float32)[:, None]
        ph = rng.random(B) < phone
        lp = torch.where(torch.as_tensor(ph, device=self.dev)[:, None], torch.full_like(lp, 3400.), lp)
        hp = torch.where(torch.as_tensor(ph, device=self.dev)[:, None], torch.full_like(hp, 300.), hp)
        g = g - 24 * torch.relu(torch.log2(f / lp)) - 18 * torch.relu(torch.log2(hp / f))
        for _ in range(2):   # random bells
            fc = torch.as_tensor(rng.uniform(200, 6000, B), device=self.dev, dtype=torch.float32)[:, None]
            gain = torch.as_tensor(rng.uniform(-8, 8, B), device=self.dev, dtype=torch.float32)[:, None]
            bw = torch.as_tensor(rng.uniform(0.3, 1.5, B), device=self.dev, dtype=torch.float32)[:, None]
            g = g + gain * torch.exp(-0.5 * (torch.log2(f / fc) / bw) ** 2)
        X = torch.fft.rfft(x, n=self.clip)
        y = torch.fft.irfft(X * _db(g), n=self.clip)
        return torch.where(sel[:, None], y, x)

    def reverb(self, x, rng, p=0.35):
        B = x.shape[0]
        sel = np.where(rng.random(B) < p)[0]
        if len(sel) == 0:
            return x
        L = 6000
        t = torch.arange(L, device=self.dev, dtype=torch.float32)[None] / SR
        rt = torch.as_tensor(rng.uniform(0.12, 0.8, len(sel)), device=self.dev, dtype=torch.float32)[:, None]
        h = torch.randn(len(sel), L, device=self.dev) * torch.exp(-6.9 * t / rt)
        pre = torch.as_tensor(rng.integers(16, 160, len(sel)), device=self.dev)       # direct -> first reflections
        h = h * (t >= pre[:, None] / SR)
        h = h / h.norm(dim=1, keepdim=True)
        drr = torch.as_tensor(_db(rng.uniform(-6, 12, len(sel))), device=self.dev, dtype=torch.float32)[:, None]
        h[:, 0] += drr[:, 0]
        n = 1 << math.ceil(math.log2(self.clip + L))
        y = torch.fft.irfft(torch.fft.rfft(x[sel], n=n) * torch.fft.rfft(h, n=n), n=n)[:, :self.clip]
        y = y / (y.abs().amax(1, keepdim=True) + 1e-6) * x[sel].abs().amax(1, keepdim=True)
        x = x.clone()
        x[sel] = y
        return x

    def drive(self, x, rng, sel):
        """Shouting / cheap mic overload: soft saturation."""
        if not sel.any():
            return x
        g = torch.as_tensor(rng.uniform(2, 10, len(x)), device=self.dev, dtype=torch.float32)[:, None]
        xn = x / (x.abs().amax(1, keepdim=True) + 1e-6)
        y = torch.tanh(g * xn) / torch.tanh(g) * x.abs().amax(1, keepdim=True)
        return torch.where(torch.as_tensor(sel, device=self.dev)[:, None], y, x)

    def denoise(self, x, rng, p=0.15):
        """Crude spectral subtraction, like the browser's noise suppression (it can eat the /s/)."""
        sel = np.where(rng.random(len(x)) < p)[0]
        if len(sel) == 0:
            return x
        win = torch.hann_window(512, device=self.dev)
        S = torch.stft(x[sel], 512, 128, window=win, return_complex=True)
        mag = S.abs()
        floor = torch.quantile(mag, 0.2, dim=2, keepdim=True)
        a = torch.as_tensor(rng.uniform(1, 4, len(sel)), device=self.dev, dtype=torch.float32)[:, None, None]
        g = torch.clamp(1 - a * floor / (mag + 1e-8), min=0.05)
        y = torch.istft(S * g, 512, 128, window=win, length=self.clip)
        x = x.clone()
        x[sel] = y
        return x

    @staticmethod
    def level(x):
        """Loudness of the active part: RMS of the loudest quarter of 20 ms frames."""
        fr = x[:, :x.shape[1] // 320 * 320].reshape(len(x), -1, 320).pow(2).mean(2)
        k = max(1, fr.shape[1] // 4)
        return fr.topk(k, dim=1).values.mean(1).clamp(min=1e-10).sqrt()

    def make(self, idx, label, kind, rng, train=True, rows=None, pack=None, fill=0.0):
        dev = self.dev
        B = len(idx)
        if rows is None:
            rows = self.gather(idx, kind, rng, audio=pack[0] if pack is not None else None)
        main, bg, owner, bg_type = rows
        meta = (pack[1] if pack is not None else self.meta)
        dv = np.array([meta[i].get('dv', 0) if i >= 0 else 0 for i in idx])
        cats = [meta[i]['cat'] if i >= 0 else '_noise' for i in idx]
        speech = np.array([c.split('_')[0] in ('pos', 'conf', 'word', 'phrase', 'gsc') or c == 'gsc' for c in cats])
        if not train:
            bg_type = np.where(rng.random(B) < 0.5, 1, 0)
            bg = bg[:0]; owner = owner[:0]
        # alignment. mic.js backtracks the onset to where the sound first rose ~6 dB, i.e. normally the start
        # of the /s/ (our `lo`); sometimes it lands later (masked /s/: up to the vowel, `dv`) or earlier.
        post = self.clip - self.onset
        u = np.where(rng.random(B) < 0.7, rng.uniform(0, 0.25, B), rng.random(B)) * dv
        if train:
            jit = np.where(rng.random(B) < 0.7, rng.uniform(-640, 640, B), rng.uniform(-1600, 1120, B))
        else:
            u = rng.uniform(0, 0.3, B) * dv
            jit = rng.uniform(-640, 640, B)
        rnd = train & (rng.random(B) < 0.12) & speech & (label == 0)      # onset in the middle of a word
        jit = np.where(rnd, rng.uniform(-4000, 8000, B), jit)
        late = kind == 3   # a "set" that is not at the onset (negative): it ended before it / starts at the clip end
        jit = np.where(late, np.where(rng.random(B) < 0.6, dv + rng.uniform(2400, 5600, B), -rng.uniform(0.75, 1.0, B) * post), jit)
        s0 = OFS + u + jit
        f = np.where(speech, rng.uniform(0.8, 1.25, B), rng.uniform(0.9, 1.1, B)) if train else np.ones(B)
        x = self.crop(torch.as_tensor(main, device=dev), torch.as_tensor(s0, device=dev, dtype=torch.float32),
                      torch.as_tensor(f, device=dev, dtype=torch.float32))
        if train:
            x = self.eq(x, rng)
            x = self.drive(x, rng, (rng.random(B) < 0.25) & speech)
            x = self.reverb(x, rng)
        # background
        sig = self.level(x)
        nz = torch.zeros_like(x)
        m = np.where(bg_type == 1)[0]
        if len(m):
            r = self.noise[torch.as_tensor(rng.integers(0, len(self.noise), len(m)), device=dev)]
            off = rng.integers(0, STORE - self.clip, len(m))
            ar = torch.as_tensor(off, device=dev)[:, None] + torch.arange(self.clip, device=dev)[None]
            nz[m] = r.gather(1, ar).float() / 32768
        if len(owner):
            g = torch.as_tensor(bg, device=dev)
            s0b = torch.as_tensor(OFS + rng.uniform(-6000, 6000, len(owner)), device=dev, dtype=torch.float32)
            xb = self.crop(g, s0b, torch.as_tensor(rng.uniform(0.9, 1.1, len(owner)), device=dev, dtype=torch.float32))
            xb = xb * torch.as_tensor(rng.uniform(0.3, 1, len(owner)), device=dev, dtype=torch.float32)[:, None]
            nz.index_add_(0, torch.as_tensor(owner, device=dev), xb)
        has = torch.as_tensor(bg_type > 0, device=dev)
        if train:
            snr = np.where(label == 1, rng.uniform(2, 30, B), rng.uniform(-5, 30, B))
        else:
            snr = rng.uniform(10, 30, B)
        nl = self.level(nz)
        scale = sig / nl / torch.as_tensor(_db(snr), device=dev, dtype=torch.float32)
        silent = sig < 1e-4                                                  # pure-noise items: just the noise
        scale = torch.where(silent, 0.5 / nl.clamp(min=1e-6), scale)
        x = x + nz * (scale * has)[:, None]
        if train:
            x = self.denoise(x, rng)
        # gain, clipping, mic self-noise
        peak = x.abs().amax(1).clamp(min=1e-6)
        tgt = rng.uniform(-30, -1, B)
        if train:
            tgt = np.where(rng.random(B) < 0.12, rng.uniform(0, 12, B), tgt)
        x = x / peak[:, None] * torch.as_tensor(_db(tgt), device=dev, dtype=torch.float32)[:, None]
        x = x + torch.randn_like(x) * torch.as_tensor(_db(rng.uniform(-85, -55, B)), device=dev, dtype=torch.float32)[:, None]
        if fill:
            x = self.room_tone(x, rng, fill)
        return x.clamp(-1, 1)

    def room_tone(self, x, rng, p):
        """What mic.js does when it decides before the clip is full (160..320 ms after the onset): the rest
        of the clip is room tone from before the onset, cross-faded over 80 samples."""
        B, N = x.shape
        sel = torch.as_tensor(rng.random(B) < p, device=self.dev)
        cut = torch.as_tensor(self.onset + rng.uniform(0.16 * SR, N - self.onset, B), device=self.dev, dtype=torch.float32)
        L = self.onset - 80
        j = self.n[None]
        start = cut[:, None] - 80
        idx = torch.remainder(j - start, L).long().clamp(0, L - 1)
        tone = x[:, :L].gather(1, idx)
        w = ((j - start) / 80).clamp(0, 1) * sel[:, None]
        return x * (1 - w) + tone * w

    def spec_aug(self, z):
        """Small frequency / time masks on the normalised log-mel (training only, not exported)."""
        B, _, Fq, T = z.shape
        d = z.device

        def mask(n, p, wmax):
            w = torch.randint(1, wmax, (B, 1), device=d)
            s = (torch.rand(B, 1, device=d) * (n - w)).long()
            r = torch.arange(n, device=d)[None]
            return (r >= s) & (r < s + w) & (torch.rand(B, 1, device=d) < p)
        mf, mt = mask(Fq, 0.4, 6), mask(T, 0.25, 6)
        m = mf[:, None, :, None] | mt[:, None, None, :]
        return torch.where(m, torch.full_like(z, -1.0), z)
