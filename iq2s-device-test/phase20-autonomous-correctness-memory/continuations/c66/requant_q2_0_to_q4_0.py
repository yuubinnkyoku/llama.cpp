import sys
sys.path.insert(0, r'D:/ghq/github.com/yuubinnkyoku/llama.cpp-c61/gguf-py')
import numpy as np
import gguf
from gguf import GGUFReader, GGUFWriter, GGMLQuantizationType as QT

SRC = r'D:/models/inkling2/gsq/Q2_K_XL.gguf'
DST = r'D:/models/inkling2/gsq/Q2_K_XL_q4down.gguf'
TARGETS = set(f'blk.{i}.ffn_down_exps.weight' for i in range(24))

def dequant_q2_0(data):
    raw = np.ascontiguousarray(data).view(np.uint8).reshape(-1, 18)
    d = raw[:, :2].copy().view('<f2').astype(np.float32).reshape(-1, 1)
    qs = raw[:, 2:]
    codes = np.empty((raw.shape[0], 64), np.uint8)
    for k in range(4):
        codes[:, k::4] = (qs >> np.uint8(2 * k)) & np.uint8(3)
    vals = (codes.astype(np.int8) - 1).astype(np.float32) * d
    return vals.reshape(-1)

def quant_q4_0(vals):
    nb32 = vals.size // 32
    v = vals.reshape(nb32, 32)
    absv = np.abs(v)
    idx = absv.argmax(axis=1)
    maxv = v[np.arange(nb32), idx]
    d = maxv / -8.0
    id = np.where(d != 0, 1.0 / d, 0.0)
    q = (v * id[:, None] + 8.5).astype(np.int8).astype(np.int16)
    np.clip(q, 0, 15, out=q)
    qs = (q[:, :16] | (q[:, 16:] << 4)).astype(np.uint8)
    out = np.empty((nb32, 18), np.uint8)
    out[:, :2] = d.astype('<f2').view(np.uint8).reshape(-1, 2)
    out[:, 2:] = qs
    return out.reshape(-1)

def to_py(v):
    if isinstance(v, np.generic):
        return v.item()
    if isinstance(v, (list, tuple)):
        return [to_py(x) for x in v]
    return v

r = GGUFReader(SRC)
w = GGUFWriter(DST, arch=None)
for name, f in r.fields.items():
    if name in ('GGUF.version', 'GGUF.tensor_count', 'GGUF.kv_count'):
        continue
    w.add_key_value(name, to_py(f.contents()), f.types[0], f.types[1] if len(f.types) > 1 else None)
print('KV copied', len(r.fields), flush=True)
n_changed = 0
for t in r.tensors:
    qt = gguf.GGMLQuantizationType(t.tensor_type)
    if t.name in TARGETS and qt == QT.Q2_0:
        vals = dequant_q2_0(t.data)
        q4 = quant_q4_0(vals)
        bpr = (t.shape[0] // 32) * 18
        w.add_tensor(t.name, q4.reshape((t.shape[2], t.shape[1], bpr)), raw_dtype=QT.Q4_0)
        n_changed += 1
        print('requant', t.name, t.shape, flush=True)
    else:
        w.add_tensor(t.name, np.asarray(t.data), raw_dtype=qt)
print('tensors added', len(r.tensors), 'changed', n_changed, flush=True)
w.write_header_to_file()
w.write_kv_data_to_file()
w.write_tensors_to_file()
w.close()
print('written', DST, flush=True)