"""The "SET!" keyword model: raw 16 kHz waveform -> log-mel (inside the network, so the ONNX graph takes
raw audio) -> small CNN (2-D stem + 1-D dilated residual blocks) -> P("set") + embedding.

Exported graph: input `audio` [B, CLIP] float32 in -1..1  ->  outputs `p` [B] and `emb` [B, EMB] (L2-normalised).
Only Gather / MatMul / Conv / elementwise / Reduce* ops, all supported by onnxruntime-web's WebGPU and WASM EPs.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SR, N_FFT, HOP, N_MELS = 16000, 256, 160, 32   # 16 ms windows every 10 ms, 32 mel bands
FMIN, FMAX = 80.0, 7800.0
DB_RANGE = 13.8          # ln(1e6): 60 dB of dynamic range below the clip's loudest mel bin


def mel_filters(n_mels=N_MELS, n_fft=N_FFT, sr=SR, fmin=FMIN, fmax=FMAX):
    """Slaney-normalised triangular mel filters [n_mels, n_fft//2+1] (HTK mel scale)."""
    m = lambda f: 2595 * np.log10(1 + f / 700)
    im = lambda x: 700 * (10 ** (x / 2595) - 1)
    pts = im(np.linspace(m(fmin), m(fmax), n_mels + 2))
    freqs = np.linspace(0, sr / 2, n_fft // 2 + 1)
    fb = np.zeros((n_mels, len(freqs)), np.float32)
    for i in range(n_mels):
        l, c, r = pts[i], pts[i + 1], pts[i + 2]
        fb[i] = np.maximum(0, np.minimum((freqs - l) / (c - l), (r - freqs) / (r - c)))
        fb[i] *= 2 / (r - l)
    return fb


class LogMel(nn.Module):
    """STFT as framing (Gather with constant indices) + MatMul with a Hann-windowed DFT basis, power,
    mel (MatMul), log, and per-clip level normalisation (subtract the max, clamp to 60 dB) so the result does
    not depend on input gain. Gather+MatMul instead of a strided Conv1d: onnxruntime-web's WASM GEMM is
    several times faster than its Conv1d with a 400-tap kernel."""

    def __init__(self, clip=7680):
        super().__init__()
        n = np.arange(N_FFT)
        win = 0.5 - 0.5 * np.cos(2 * np.pi * n / N_FFT)
        k = np.arange(N_FFT // 2 + 1)[None, :]
        ang = 2 * np.pi * n[:, None] * k / N_FFT
        basis = np.concatenate([np.cos(ang) * win[:, None], -np.sin(ang) * win[:, None]], 1).astype(np.float32)
        self.register_buffer('basis', torch.from_numpy(basis))                       # [400, 2*201]
        self.register_buffer('mel', torch.from_numpy(mel_filters().T.copy()))        # [201, 40]
        T = 1 + (clip - N_FFT) // HOP
        self.register_buffer("idx", torch.arange(T)[:, None] * HOP + torch.arange(N_FFT)[None])   # [T, N_FFT]
        self.nb = N_FFT // 2 + 1

    def forward(self, x):                      # x [B, L]
        s = x[:, self.idx] @ self.basis                                     # [B, T, 402]
        re, im = s[..., :self.nb], s[..., self.nb:]
        pw = re * re + im * im
        m = (pw @ self.mel).transpose(1, 2)                                 # [B, 40, T]
        lm = torch.log(m + 1e-6)
        mx = lm.amax(dim=(1, 2), keepdim=True)
        z = torch.clamp(lm - mx, min=-DB_RANGE)
        return (z + DB_RANGE / 2) / (DB_RANGE / 2)                         # -1 .. 1


class Res1d(nn.Module):
    """Residual block of two dilated temporal convolutions (mel/frequency features are channels)."""

    def __init__(self, c, k=5, dil=1, drop=0.1):
        super().__init__()
        pad = dil * (k // 2)
        self.body = nn.Sequential(nn.Conv1d(c, c, k, padding=pad, dilation=dil, bias=False), nn.BatchNorm1d(c), nn.ReLU(),
                                  nn.Conv1d(c, c, k, padding=pad, dilation=dil, bias=False), nn.BatchNorm1d(c), nn.Dropout(drop))

    def forward(self, x):
        return F.relu(x + self.body(x))


class SetNet(nn.Module):
    """2-D conv stem over (mel, time) for some shift tolerance in frequency (pitch / vocal tract length), then
    frequency folded into channels and 1-D dilated residual convs over time (20 ms steps), mean+max pooling.
    Dense convs only: each layer is one GEMM, which is what onnxruntime-web's single-threaded WASM does well
    (depthwise convs were several times slower there per multiply-add)."""

    def __init__(self, c=64, emb=48, drop=0.1, dils=(1, 2, 4), stem=(16, 24, 32), clip=7680):
        super().__init__()
        self.front = LogMel(clip)
        s1, s2, s3 = stem
        self.stem = nn.Sequential(
            nn.Conv2d(1, s1, 3, stride=(2, 2), padding=1, bias=False), nn.BatchNorm2d(s1), nn.ReLU(),   # 32x79 -> 16x40
            nn.Conv2d(s1, s2, 3, stride=(2, 1), padding=1, bias=False), nn.BatchNorm2d(s2), nn.ReLU(),  # -> 8x40
            nn.Conv2d(s2, s3, 3, stride=(2, 1), padding=1, bias=False), nn.BatchNorm2d(s3), nn.ReLU())  # -> 4x40
        fdim = s3 * -(-N_MELS // 8)
        self.inp = nn.Sequential(nn.Conv1d(fdim, c, 1, bias=False), nn.BatchNorm1d(c), nn.ReLU())
        self.blocks = nn.Sequential(*[Res1d(c, 5, d, drop) for d in dils])
        self.fc = nn.Sequential(nn.Linear(2 * c, 64), nn.ReLU(), nn.Dropout(drop))
        self.cls = nn.Linear(64, 1)
        self.proj = nn.Linear(2 * c, emb)

    def features(self, x, spec_aug=None):
        z = self.front(x)[:, None]                 # [B, 1, mels, T]
        if spec_aug is not None:
            z = spec_aug(z)
        z = self.stem(z).flatten(1, 2)             # [B, s3 * mels/8, T/2]
        z = self.blocks(self.inp(z))               # [B, c, T/2]
        return torch.cat([z.mean(2), z.amax(2)], 1)

    def forward(self, x, spec_aug=None):
        f = self.features(x, spec_aug)
        logit = self.cls(self.fc(f))[:, 0]
        emb = F.normalize(self.proj(f), dim=1)
        return logit, emb


class Export(nn.Module):
    """What goes into the ONNX file: probabilities instead of logits."""

    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, audio):
        logit, emb = self.net(audio)
        return torch.sigmoid(logit), emb


def count_params(m):
    return sum(p.numel() for p in m.parameters())
