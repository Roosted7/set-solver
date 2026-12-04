"""Export the front-end alone and an untrained full model, for backend probing with ep_probe.mjs.

    python scripts/voice/export_parts.py <outdir> [--c 24]
"""

import argparse
import sys
from pathlib import Path

import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).parent))
from common import CLIP  # noqa: E402
from model import Export, LogMel, SetNet  # noqa: E402


class Front(nn.Module):
    def __init__(self):
        super().__init__()
        self.f = LogMel(CLIP)

    def forward(self, x):
        return self.f(x)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('out')
    ap.add_argument('--c', type=int, default=64)
    a = ap.parse_args()
    Path(a.out).mkdir(parents=True, exist_ok=True)
    x = torch.randn(1, CLIP)
    for name, m in (('front', Front()), ('full', Export(SetNet(c=a.c, clip=CLIP)))):
        torch.onnx.export(m.eval(), (x,), f'{a.out}/{name}.onnx', input_names=['audio'], opset_version=17, dynamo=False)
    print('ok')
