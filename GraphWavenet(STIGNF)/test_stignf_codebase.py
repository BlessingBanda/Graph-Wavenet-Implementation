"""
test_stignf_codebase.py  (new)
==============================
Checks that the STIGNF additions work and that Graph WaveNet's behaviour did not change.
Run it from inside GraphWavenet(STIGNF) after putting the data in data/:

    python test_stignf_codebase.py --se data/sensor_graph/SE_METR-LA.txt

It needs: data/metr-la.h5, data/sensor_graph/adj_mx.pkl, an SE file, and the sibling
folder ../GraphWavenet(DGCRN) (the original code it is compared against).
Runs on CPU in about a minute. Exit code 0 means every check passed.
"""
import argparse
import importlib.util
import os
import subprocess
import sys
import tempfile

import numpy as np
import pandas as pd
import torch

parser = argparse.ArgumentParser()
parser.add_argument('--repo', default='.', help='the GraphWavenet(STIGNF) folder')
parser.add_argument('--orig', default='../GraphWavenet(DGCRN)', help='the original folder to compare against')
parser.add_argument('--h5', default='data/metr-la.h5')
parser.add_argument('--adj', default='data/sensor_graph/adj_mx.pkl')
parser.add_argument('--se', required=True, help='node2vec SE file for METR-LA')
args = parser.parse_args()

REPO = os.path.abspath(args.repo)
sys.path.insert(0, REPO)
import model as new_model                      # noqa: E402
import model_stignf as ms                      # noqa: E402
import util                                    # noqa: E402
from generate_training_data import generate_graph_seq2seq_io_data  # noqa: E402
import generate_matched_shift_data as gms      # noqa: E402

spec = importlib.util.spec_from_file_location('orig_model', os.path.join(args.orig, 'model.py'))
orig_model = importlib.util.module_from_spec(spec)
spec.loader.exec_module(orig_model)

results = []


def check(name, cond, detail=''):
    results.append(bool(cond))
    print(('PASS ' if cond else 'FAIL ') + name + (f'  [{detail}]' if detail else ''))


# 1. Data scripts --------------------------------------------------------------------------
df = pd.read_hdf(args.h5).iloc[:3000]
x_std, y_std = generate_graph_seq2seq_io_data(df, np.arange(-11, 1), np.arange(1, 13),
                                              add_time_in_day=True, add_day_in_week=True)
data = gms.build_features(df, True)
sel = np.array([0, 1, 500, 2976])
check('matched-shift windows equal generate_training_data.py windows (x)',
      np.allclose(x_std[sel], data[sel[:, None] + np.arange(12)], atol=1e-5))
check('matched-shift windows equal generate_training_data.py windows (y)',
      np.allclose(y_std[sel], data[sel[:, None] + 12 + np.arange(12)], atol=1e-5))
check('sample count = rows - 23', x_std.shape[0] == len(df) - 23, str(x_std.shape[0]))

with tempfile.TemporaryDirectory() as tmp:
    h5 = os.path.join(tmp, 'small.h5')
    df.to_hdf(h5, key='df')
    subprocess.run([sys.executable, os.path.join(REPO, 'generate_matched_shift_data.py'),
                    '--traffic_df_filename', h5, '--output_dir', os.path.join(tmp, 'out'),
                    '--dow', '--write_standard'], check=True, capture_output=True)
    n = x_std.shape[0]
    n_test, n_train = round(n * 0.2), round(n * 0.7)
    ref = {'train': slice(0, n_train), 'val': slice(n_train, n - n_test), 'test': slice(n - n_test, n)}
    same = True
    for split, s in ref.items():
        d = np.load(os.path.join(tmp, 'out', 'standard', split + '.npz'))
        same &= np.allclose(d['x'], x_std[s], atol=1e-5) and np.allclose(d['y'], y_std[s], atol=1e-5)
    check('--write_standard split equals generate_training_data.py (train, val, test)', same)

# 2. Graph WaveNet regression --------------------------------------------------------------
_, _, adj = util.load_adj(args.adj, 'doubletransition')
sup = [torch.tensor(a) for a in adj]
N = sup[0].shape[0]
x = torch.randn(4, 2, N, 13)
configs = {
    'distance only': dict(supports=sup, gcn_bool=True, addaptadj=False, aptinit=None),
    'adaptive only (random init)': dict(supports=None, gcn_bool=True, addaptadj=True, aptinit=None),
    'distance + adaptive (SVD init)': dict(supports=sup, gcn_bool=True, addaptadj=True, aptinit=sup[0]),
    'dynamic hypernetwork': dict(supports=sup, gcn_bool=False, addaptadj=False, aptinit=None, dynamicadj=True),
}
for name, cfg in configs.items():
    torch.manual_seed(0)
    m_old = orig_model.gwnet('cpu', N, **cfg).eval()
    torch.manual_seed(0)
    m_new = new_model.gwnet('cpu', N, **cfg).eval()
    with torch.no_grad():
        same = torch.allclose(m_old(x), m_new(x), atol=1e-6)
    n_new = sum(p.numel() for p in m_new.parameters())
    check(f'gwnet unchanged: {name}', same and n_new == sum(p.numel() for p in m_old.parameters()),
          f'params {n_new}')

# 3. Graph WaveNet with the non-linear adaptive graph --------------------------------------
torch.manual_seed(0)
m_nl = new_model.gwnet('cpu', N, supports=None, gcn_bool=True, addaptadj=True, aptinit=None, adptype='nonlinear')
out = m_nl(x)
out.sum().backward()
check('gwnet nonlinear: output shape (B, 12, N, 1)', tuple(out.shape) == (4, 12, N, 1))
check('gwnet nonlinear: adaptive rows sum to 1', torch.allclose(m_nl.adaptive_adj().sum(1), torch.ones(N), atol=1e-5))
check('gwnet nonlinear: V1, V2, A1, A2 receive gradients',
      all(p.grad is not None and p.grad.abs().sum() > 0 for p in m_nl.adp_graph.parameters()))
m_lin = new_model.gwnet('cpu', N, supports=None, gcn_bool=True, addaptadj=True, aptinit=None)
extra = sum(p.numel() for p in m_nl.parameters()) - sum(p.numel() for p in m_lin.parameters())
check('gwnet nonlinear adds exactly 2 x 10 x 10 parameters', extra == 200, f'extra {extra}')
m_svd = new_model.gwnet('cpu', N, supports=sup, gcn_bool=True, addaptadj=True, aptinit=sup[0], adptype='nonlinear')
check('gwnet nonlinear with SVD init runs', tuple(m_svd(x).shape) == (4, 12, N, 1))

# 4. STIGNF modules ------------------------------------------------------------------------
B, T, D = 3, 12, 64
h = torch.randn(B, T, N, D)
for ks in [(3, 2), (2, 3), (5, 3), (2, 2)]:
    check(f'TCNN keeps length T for kernels {ks}', tuple(ms.TCNN(D, ks, 0.0)(h).shape) == (B, T, N, D))
Ad = ms.DynamicGraph(N, D, T)(h)
check('DynamicGraph: (B, N, N) and rows sum to 1',
      tuple(Ad.shape) == (B, N, N) and torch.allclose(Ad.sum(-1), torch.ones(B, N), atol=1e-5))
check('DynamicGraph differs between samples', not torch.allclose(Ad[0], Ad[1]))
Aa = ms.NonLinearAdaptiveGraph(N, D)()
check('NonLinearAdaptiveGraph: (N, N) and rows sum to 1',
      tuple(Aa.shape) == (N, N) and torch.allclose(Aa.sum(1), torch.ones(N), atol=1e-5))
check('TransformAttention output (B, Q, N, D)',
      tuple(ms.TransformAttention(D, 8)(h, h, torch.randn(B, 12, N, D)).shape) == (B, 12, N, D))

se = util.load_se(args.se, N)
check('load_se reads N x 64', se.shape == (N, 64), str(se.shape))
model = ms.STIGNF(N, se, dropout=0.0)
xin = torch.zeros(B, 3, N, 12)
xin[:, 0] = torch.randn(B, N, 12)
xin[:, 1] = (torch.arange(12) + 100) / 288.0
xin[:, 2] = 4.0
ycov = torch.zeros(B, 2, N, 12)
ycov[:, 0] = (torch.arange(12) + 112) / 288.0
ycov[:, 1] = 4.0
out = model(xin, ycov)
check('STIGNF output shape (B, Q, N, 1)', tuple(out.shape) == (B, 12, N, 1))
out.pow(2).mean().backward()
missing = [n for n, p in model.named_parameters() if p.grad is None or p.grad.abs().sum() == 0]
check('STIGNF: every parameter receives a gradient', not missing, ', '.join(missing[:5]))
check('STIGNF: output is finite', torch.isfinite(out).all())
n_params = sum(p.numel() for p in model.parameters())
print('STIGNF parameters:', n_params)

model.eval()
y_full = torch.cat([torch.randn(B, 1, N, 12), ycov], dim=1)
y_other = y_full.clone()
y_other[:, 0] = torch.randn(B, N, 12) * 50
with torch.no_grad():
    p1 = model(xin, y_full[:, 1:])
    check('STIGNF: future speeds cannot leak into the prediction', torch.equal(p1, model(xin, y_other[:, 1:])))
    xin2 = xin.clone()
    xin2[:, 0] += 1.0
    ycov2 = ycov.clone()
    ycov2[:, 1] = 5.0
    check('STIGNF: prediction depends on the input history', not torch.allclose(model(xin2, ycov), p1))
    check('STIGNF: prediction depends on the future day of week', not torch.allclose(model(xin, ycov2), p1))
tod_idx, dow_idx = model._time_indices(xin[:, 1:])
check('time-of-day indices decoded', tod_idx[0, 0].item() == 100 and tod_idx[0, -1].item() == 111)
check('day-of-week indices decoded', dow_idx.unique().tolist() == [4])
model_nodow = ms.STIGNF(N, se, use_dow=False)
check('STIGNF use_dow=False runs on 2-channel input',
      tuple(model_nodow(xin[:, :2], ycov[:, :1]).shape) == (B, 12, N, 1))
check('use_dow=False removes exactly 7 x 64 weights',
      n_params - sum(p.numel() for p in model_nodow.parameters()) == 7 * 64)

print('\n{} of {} checks passed'.format(sum(results), len(results)))
sys.exit(0 if all(results) else 1)
