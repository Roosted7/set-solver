"""Single-thread onnxruntime CPU time per clip for model widths (a rough proxy for the browser's WASM backend).

    python scripts/voice/bench_cpu.py
"""

import sys
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

sys.path.insert(0, str(Path(__file__).parent))
from common import CLIP, RUNS  # noqa: E402
from model import Export, SetNet, count_params  # noqa: E402


def bench(path, n=60):
    so = ort.SessionOptions(); so.intra_op_num_threads = 1
    s = ort.InferenceSession(str(path), so, providers=['CPUExecutionProvider'])
    x = (np.random.randn(1, CLIP) * 0.1).astype(np.float32)
    for _ in range(10):
        s.run(None, {'audio': x})
    ts = []
    for _ in range(n):
        t = time.thread_time(); s.run(None, {"audio": x}); ts.append(time.thread_time() - t)
    return np.median(ts) * 1000


if __name__ == '__main__':
    tmp = RUNS / 'scratch' / 'bench.onnx'
    tmp.parent.mkdir(parents=True, exist_ok=True)
    for c in (32, 64, 96, 128):
        net = SetNet(c=c, clip=CLIP).eval()
        torch.onnx.export(Export(net), (torch.randn(1, CLIP),), str(tmp), input_names=['audio'], output_names=['p', 'emb'],
                          opset_version=17, dynamo=False)
        print(f'c={c}: {count_params(net)} params, {tmp.stat().st_size / 1e6:.2f} MB, median {bench(tmp):.2f} ms CPU time / clip',
              flush=True)
