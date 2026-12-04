"""
Train the "SET!" keyword model on the packs from prep_clips.py, with heavy on-the-fly augmentation on the GPU.

    python -I scripts/voice/train.py --name v1 [--steps 30000] [--c 32]

Each batch: P speakers x K "set" clips (for the embedding loss) + negatives from the same speakers (so the
embedding has to encode the word, not only the voice) + negatives drawn by category weight.
Augmentation (augment.py): onset jitter / imprecise alignment, speed (pitch+tempo), EQ / band-limit / phone,
reverb, shouting (drive + clipping), background noise / babble / table sounds at random SNR, gain, mic noise.
Loss: BCE on P("set") + 0.2 * supervised-contrastive loss on the embedding (same speaker's "set" = positive pair).
Runs: runs/voice/<name>/ (best.pt by validation recall at 2 % false accepts on separable confusables).
"""

import argparse
import json
import sys
import threading
import time
from collections import defaultdict
from pathlib import Path
from queue import Queue

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).parent))
from augment import Augmenter, load_pack  # noqa: E402
from common import CLIP, ONSET, RUNS  # noqa: E402
from model import SetNet, count_params  # noqa: E402

NEG_W = {   # category weights for the "other negatives" part of a batch
    'conf_piper': 0.15, 'conf_espeak': 0.03, 'phrase_piper': 0.05, 'phrase_espeak': 0.01,
    'conf_mswc': 0.17, 'word_mswc': 0.10, 'conf_gsc': 0.08, 'gsc': 0.07, 'esc': 0.12, 'proc': 0.15,
    '_noise': 0.03, '_babble': 0.02, '_trunc': 0.02,
}
POS_W = {'pos_mswc': 0.4, 'pos_piper': 0.5, 'pos_espeak': 0.1}

# Negatives that only differ from "set" after its vowel. With a short window (mic.js decides <= 320 ms after
# the onset) "sets", "settle", "set up" ... are literally "set" + something the model never sees, and
# "sec", "sex", "sent" ... differ only in a final consonant that often falls outside the clip: down-weight
# them (--w-prefix / --w-final) instead of teaching the model to doubt every real "SET!".
SET_PREFIX = {'sets', 'settle', 'settled', 'settles', 'settling', 'setting', 'settings', 'setup', 'set up', 'set it',
              'set of cards', 'settle down', 'settelen', '[[ sˈɛts ]]', '[[ sˈɛtə ]]'}
FINAL_ONLY = {'sec', 'sect', 'sekt', 'seth', 'cent', 'scent', 'sent', 'sense', 'sell', 'sells', 'self', 'says', 'sex',
              'second', '[[ sˈɛp ]]', '[[ sˈɛk ]]', '[[ sˈɛf ]]', '[[ sˈɛn ]]'}


def neg_weights(meta, w_prefix, w_final):
    w = np.ones(len(meta), np.float32)
    for i, m in enumerate(meta):
        if m['label'] == 0:
            t = m['word'].strip().lower().rstrip('!?.')
            w[i] = w_prefix if t in SET_PREFIX else w_final if t in FINAL_ONLY else 1.0
    return w


class Sampler:
    def __init__(self, meta, rng):
        self.rng = rng
        self.by_cat = defaultdict(list)
        for i, m in enumerate(meta):
            if not m.get('bad'):
                self.by_cat[m['cat']].append(i)
        self.by_cat = {k: np.array(v) for k, v in self.by_cat.items()}
        self.pos_spk = defaultdict(lambda: defaultdict(list))      # cat -> spk -> [idx]
        self.neg_spk = defaultdict(list)                           # spk -> [neg idx]
        for i, m in enumerate(meta):
            if m.get('bad'):
                continue
            if m['label'] == 1:
                self.pos_spk[m['cat']][m['spk']].append(i)
            elif m['cat'] in ('conf_piper', 'phrase_piper', 'conf_espeak', 'conf_mswc', 'word_mswc'):
                self.neg_spk[m['spk']].append(i)
        self.spk_lists = {c: list(d) for c, d in self.pos_spk.items()}
        self.speech_neg = np.concatenate([self.by_cat[c] for c in ('conf_piper', 'conf_mswc', 'word_mswc', 'gsc', 'conf_gsc') if c in self.by_cat])
        self.pos_all = np.concatenate([self.by_cat[c] for c in POS_W if c in self.by_cat])

    def batch(self, P=24, K=3, n_neg=160):
        rng = self.rng
        cats = [c for c in POS_W if c in self.spk_lists]
        pw = np.array([POS_W[c] for c in cats]); pw /= pw.sum()
        pos, spk_ids, same_neg = [], [], []
        for s in range(P):
            c = cats[rng.choice(len(cats), p=pw)]
            spk = self.spk_lists[c][rng.integers(len(self.spk_lists[c]))]
            idx = self.pos_spk[c][spk]
            pos += list(rng.choice(idx, K, replace=len(idx) < K))
            spk_ids += [s] * K
            negs = self.neg_spk.get(spk)
            if negs:
                same_neg += list(rng.choice(negs, min(2, len(negs)), replace=False))
        n_other = n_neg - len(same_neg)
        cats = [c for c in NEG_W if c.startswith('_') or c in self.by_cat]
        w = np.array([NEG_W[c] for c in cats]); w /= w.sum()
        draw = rng.choice(len(cats), n_other, p=w)
        neg, kinds = [], []
        for d in draw:
            c = cats[d]
            if c == '_noise':
                neg.append(-1); kinds.append(1)
            elif c == '_babble':
                neg.append(self.speech_neg[rng.integers(len(self.speech_neg))]); kinds.append(2)
            elif c == '_trunc':      # a "set" whose onset was detected far too late / too early: only part of it
                neg.append(self.pos_all[rng.integers(len(self.pos_all))]); kinds.append(3)
            else:
                neg.append(self.by_cat[c][rng.integers(len(self.by_cat[c]))]); kinds.append(0)
        idx = np.array(pos + same_neg + neg)
        label = np.array([1] * len(pos) + [0] * (len(same_neg) + len(neg)), np.float32)
        kind = np.array([0] * (len(pos) + len(same_neg)) + kinds)
        spk = np.array(spk_ids + [-1] * (len(same_neg) + len(neg)))
        return idx, label, kind, spk


def supcon(emb, spk, tau=0.1):
    """Supervised contrastive loss; anchors = "set" clips (spk >= 0), positives = same speaker,
    everything else in the batch (other speakers, all negatives) in the denominator."""
    sim = emb @ emb.t() / tau
    n = len(spk)
    eye = torch.eye(n, device=emb.device, dtype=torch.bool)
    sim = sim.masked_fill(eye, -1e9)
    spk = torch.as_tensor(spk, device=emb.device)
    anchor = spk >= 0
    posm = (spk[:, None] == spk[None]) & anchor[:, None] & ~eye
    logp = sim - torch.logsumexp(sim, 1, keepdim=True)
    npos = posm.sum(1)
    ok = anchor & (npos > 0)
    return -((logp * posm).sum(1)[ok] / npos[ok]).mean()


def evaluate(net, aug, val, dev, rng_seed=123):
    """Validation on fixed (seeded) augmented crops: AUC-ish numbers per category at a few thresholds."""
    net.eval()
    audio, meta = val
    rng = np.random.default_rng(rng_seed)
    ps = np.zeros(len(meta), np.float32)
    with torch.no_grad():
        for s in range(0, len(meta), 512):
            idx = np.arange(s, min(len(meta), s + 512))
            x = aug.make(idx, np.array([m['label'] for m in (meta[i] for i in idx)], np.float32),
                         np.zeros(len(idx), int), rng, train=False, pack=val)
            logit, _ = net(x)
            ps[idx] = torch.sigmoid(logit).float().cpu().numpy()
    net.train()
    lab = np.array([m['label'] for m in meta])
    cat = np.array([m['cat'] for m in meta])
    cat[np.array([bool(m.get('bad')) for m in meta])] = 'bad'
    word = np.array([m['word'].strip().lower().rstrip('!?.') for m in meta])
    # selection metric: recall (real and TTS "set" weighted equally) at 2 % false accepts on the confusable
    # words that a 0.33 s clip can tell apart (not "sets"/"settle"/..., not "sec"/"sex"/...)
    hard = (lab == 0) & np.isin(cat, ['conf_piper', 'conf_mswc', 'conf_gsc', 'conf_espeak']) & \
        ~np.isin(word, list(SET_PREFIX | FINAL_ONLY))
    thr = np.quantile(ps[hard], 0.98) if hard.any() else 0.5
    out = {'thr@FA2%hard': float(thr)}
    for c in sorted(set(cat) - {'bad'}):
        m = cat == c
        if lab[m].mean() > 0.5:
            out[f'R {c}@0.5'] = float((ps[m] > 0.5).mean())
            out[f'R {c}@FA2'] = float((ps[m] > thr).mean())
        else:
            out[f'FA {c}@0.5'] = float((ps[m] > 0.5).mean())
    real, tts = (cat == 'pos_mswc'), (lab == 1) & (cat != 'pos_mswc') & (cat != 'bad')
    out['score'] = 0.5 * float((ps[real] > thr).mean()) + 0.5 * float((ps[tts] > thr).mean())
    return out, ps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--name', default='v1')
    ap.add_argument('--steps', type=int, default=30000)
    ap.add_argument('--c', type=int, default=64)
    ap.add_argument('--lr', type=float, default=3e-3)
    ap.add_argument('--lam', type=float, default=0.2)
    ap.add_argument('--eval-every', type=int, default=1500)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--onset', type=int, default=ONSET, help='samples before the onset')
    ap.add_argument('--post', type=int, default=CLIP - ONSET, help='samples after the onset')
    ap.add_argument('--fill', type=float, default=0.35, help='P(mic.js-style room-tone fill)')
    ap.add_argument('--w-prefix', type=float, default=1.0, help='loss weight of "sets", "settle", ... negatives')
    ap.add_argument('--w-final', type=float, default=1.0, help='loss weight of "sec", "sex", "sent", ... negatives')
    a = ap.parse_args()
    out = RUNS / a.name
    out.mkdir(parents=True, exist_ok=True)
    dev = torch.device('cuda')
    torch.manual_seed(a.seed)
    train = load_pack('train', mmap=True)
    val = load_pack('val')
    print('train', train[0].shape, 'val', val[0].shape, flush=True)
    clip = a.onset + a.post
    aug = Augmenter(train, dev, clip=clip, onset=a.onset)
    sampler = Sampler(train[1], np.random.default_rng(a.seed))
    wneg = neg_weights(train[1], a.w_prefix, a.w_final)
    net = SetNet(c=a.c, clip=clip).to(dev)
    cfg = {'c': a.c, 'clip': clip, 'onset': a.onset}
    print('params', count_params(net), flush=True)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.steps, pct_start=0.05)

    q = Queue(maxsize=6)

    def producer(seed):
        rng = np.random.default_rng(seed)
        while True:
            idx, label, kind, spk = sampler.batch()
            q.put((aug.gather(idx, kind, rng), idx, label, kind, spk, rng.integers(1 << 31)))
    for s in range(3):
        threading.Thread(target=producer, args=(a.seed * 100 + s,), daemon=True).start()

    best, log = -1, []
    t0 = time.time()
    for step in range(1, a.steps + 1):
        rows, idx, label, kind, spk, seed = q.get()
        rng = np.random.default_rng(seed)
        x = aug.make(idx, label, kind, rng, train=True, rows=rows, fill=a.fill)
        y = torch.as_tensor(label, device=dev)
        logit, emb = net(x, spec_aug=aug.spec_aug)
        w = torch.as_tensor(np.where((idx >= 0) & (kind != 3), wneg[np.maximum(idx, 0)], 1.0), device=dev, dtype=torch.float32)
        l_bce = (F.binary_cross_entropy_with_logits(logit, y * 0.98 + 0.01, reduction='none') * w).sum() / w.sum()
        l_con = supcon(emb, spk)
        loss = l_bce + a.lam * l_con
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
        opt.step(); sched.step()
        if step % 100 == 0:
            print(f'{step} bce {l_bce.item():.4f} con {l_con.item():.3f} lr {sched.get_last_lr()[0]:.2e} '
                  f'{(time.time() - t0) / step * 1000:.0f} ms/step', flush=True)
        if step % a.eval_every == 0 or step == a.steps:
            res, _ = evaluate(net, aug, val, dev)
            res['step'] = step
            log.append(res)
            print(json.dumps({k: round(v, 4) for k, v in res.items()}), flush=True)
            torch.save({'net': net.state_dict(), **cfg, 'step': step}, out / 'last.pt')
            if res['score'] > best:
                best = res['score']
                torch.save({'net': net.state_dict(), **cfg, 'step': step}, out / 'best.pt')
            (out / 'log.json').write_text(json.dumps(log, indent=1))
    print('best', best)


if __name__ == '__main__':
    main()
