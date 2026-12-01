import sys
sys.path.insert(0, r'D:/ghq/github.com/yuubinnkyoku/llama.cpp-c61/gguf-py')
import gguf
from collections import Counter

PATH = r'D:/models/inkling2/ora/Ora-2.6bpw.gguf'
HTP_ID = {'IQ4_NL','Q4_0','Q4_1','Q8_0','MXFP4','Q4_K','Q5_K','Q6_K','Q3_K','Q2_K'}
FORK_CPU = {'IQ1_S','IQ1_M','Q2_0','IQ2_XXS','IQ2_XS','IQ2_S','IQ3_XXS','IQ3_S','IQ4_XS','Q4_K','Q5_K','Q6_K','Q3_K','Q2_K','Q8_0','Q4_0','Q4_1','IQ4_NL','MXFP4','F32','F16','BF16','Q5_0','Q5_1','Q8_1','TQ1_0','TQ2_0'}

r = gguf.GGUFReader(PATH)
print('tensors', len(r.tensors))
counts = Counter(gguf.GGMLQuantizationType(t.tensor_type).name for t in r.tensors)
print('type counts:', dict(sorted(counts.items())))

down = {}
gate_up = {}
for t in r.tensors:
    qt = gguf.GGMLQuantizationType(t.tensor_type).name
    if t.name.endswith('ffn_down_exps.weight'):
        down[t.name] = qt
    if t.name.endswith('ffn_gate_up_exps.weight'):
        gate_up[t.name] = qt
print()
print('down layers:', len(down), 'types:', dict(sorted(Counter(down.values()).items())))
on_htp = [n for n, q in down.items() if q in HTP_ID]
print('down in HTP ID type set:', len(on_htp), '/', len(down))
print('  layers:', sorted(int(n.split('.')[1]) for n in on_htp))
print()
print('gate_up layers:', len(gate_up), 'types:', dict(sorted(Counter(gate_up.values()).items())))
bad = {n: q for n, q in gate_up.items() if q not in FORK_CPU}
print('gate_up types not in known CPU list:', bad)
bad_d = {n: q for n, q in down.items() if q not in FORK_CPU}
print('down types not in known CPU list:', bad_d)
print()
for i in range(24):
    n = f'blk.{i}.ffn_down_exps.weight'
    g = f'blk.{i}.ffn_gate_up_exps.weight'
    print(f'  blk.{i}: down={down.get(n,"-")} gate_up={gate_up.get(g,"-")}')