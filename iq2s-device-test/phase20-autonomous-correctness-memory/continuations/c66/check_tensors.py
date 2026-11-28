import sys
sys.path.insert(0, r'D:/ghq/github.com/yuubinnkyoku/llama.cpp-c61/gguf-py')
import gguf
from collections import Counter

r = gguf.GGUFReader(r'D:/models/inkling2/gsq/Q2_K_XL.gguf')
items = []
for t in r.tensors:
    qt = gguf.GGMLQuantizationType(t.tensor_type).name
    items.append((t.name, qt))
alloc = {}
for line in open(r'D:/models/inkling2/gsq/alloc.txt', encoding='utf-8'):
    line = line.strip()
    if not line or line.startswith('#'):
        continue
    name, typ = line.split(': ', 1)
    alloc[name] = typ
d = dict(items)
missing = [n for n in alloc if n not in d]
extra = [n for n in d if n not in alloc]
mism = [(n, d[n], alloc[n]) for n in d if n in alloc and d[n] != alloc[n]]
print('gguf tensors', len(items), 'alloc tensors', len(alloc))
print('missing in gguf:', missing[:8])
print('extra in gguf:', extra[:8])
print('type mismatches:', len(mism), mism[:8])
print('gguf type counts:', dict(Counter(t for _, t in items)))
print('alloc type counts:', dict(Counter(alloc.values())))