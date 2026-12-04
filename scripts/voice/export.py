"""
Export a trained voice model to ONNX for the web app and check it against PyTorch with onnxruntime.

    python -I scripts/voice/export.py --ckpt runs/voice/v1/best.pt [--out docs/models/voice_set.onnx]

Graph: input `audio` float32 [batch, 12800] (16 kHz, -1..1, onset 0.2 s in) -> `p` [batch], `emb` [batch, 48].
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import onnx
import torch

sys.path.insert(0, str(Path(__file__).parent))
from common import CLIP, ONSET, REPO, ROOT  # noqa: E402
from model import Export, SetNet  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--out', default=str(REPO / 'docs' / 'models' / 'voice_set.onnx'))
    a = ap.parse_args()
    ck = torch.load(ROOT / a.ckpt if not Path(a.ckpt).is_absolute() else a.ckpt, map_location='cpu')
    clip, onset = ck.get('clip', CLIP), ck.get('onset', ONSET)
    net = SetNet(c=ck['c'], clip=clip)
    net.load_state_dict(ck['net'])
    net.eval()
    m = Export(net).eval()
    x = torch.randn(2, clip) * 0.1
    torch.onnx.export(m, (x,), a.out, input_names=['audio'], output_names=['p', 'emb'],
                      dynamic_axes={'audio': {0: 'batch'}, 'p': {0: 'batch'}, 'emb': {0: 'batch'}},
                      opset_version=17, do_constant_folding=True, dynamo=False)
    model = onnx.load(a.out)
    for k, v in (('clip_samples', clip), ('onset_offset', onset), ('sample_rate', 16000), ('step', ck.get('step', 0))):
        model.metadata_props.add(key=k, value=str(v))
    model.doc_string = 'SET! keyword model: audio [batch, clip_samples] 16 kHz -> p [batch], emb [batch, 48]'
    onnx.save(model, a.out)
    onnx.checker.check_model(model)
    ops = sorted({n.op_type for n in model.graph.node})
    print('ops:', ops, 'nodes:', len(model.graph.node))
    import onnxruntime as ort
    s = ort.InferenceSession(a.out, providers=['CPUExecutionProvider'])
    rng = np.random.default_rng(0)
    for scale in (1e-4, 0.01, 0.3):
        x = (rng.standard_normal((3, clip)) * scale).astype(np.float32)
        p, e = s.run(None, {'audio': x})
        with torch.no_grad():
            pt, et = m(torch.from_numpy(x))
        print(f'scale {scale}: max |dp| {np.abs(p - pt.numpy()).max():.2e}  max |demb| {np.abs(e - et.numpy()).max():.2e}')
    print('size', Path(a.out).stat().st_size / 1e6, 'MB ->', a.out)


if __name__ == '__main__':
    main()
