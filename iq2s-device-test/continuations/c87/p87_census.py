#!/usr/bin/env python3
"""Phase 87 census: per-type tensor bytes, the Hadamard tensors and the prism metadata."""
import sys
from collections import defaultdict

sys.path.insert(0, "gguf-py")

import gguf
from gguf.constants import GGML_QUANT_SIZES

path = sys.argv[1] if len(sys.argv) > 1 else "D:/models/loyal-6gb/loyal-6gb.gguf"
reader = gguf.GGUFReader(path)

print("=== metadata (prism / hadamard / arch) ===")
for key, field in reader.fields.items():
    low = key.lower()
    if "prism" in low or "hadamard" in low or low in ("general.architecture", "general.name"):
        val = field.contents()
        text = repr(val)
        if len(text) > 300:
            if isinstance(val, (list, tuple)):
                text = "%s (len %d)" % (repr(val[:12]), len(val))
            else:
                text = text[:300] + "..."
        print("%-52s = %s" % (key, text))

print()
print("=== tensors per type ===")
per_type = defaultdict(lambda: [0, 0])
total = 0
for t in reader.tensors:
    nbytes = t.n_bytes
    per_type[t.tensor_type.name][0] += 1
    per_type[t.tensor_type.name][1] += nbytes
    total += nbytes
for name, (cnt, nbytes) in sorted(per_type.items(), key=lambda kv: -kv[1][1]):
    print("%-10s %5d tensors %14d B  %7.3f GiB" % (name, cnt, nbytes, nbytes / 2**30))
print("%-10s %5d tensors %14d B  %7.3f GiB" % ("TOTAL", len(reader.tensors), total, total / 2**30))

print()
print("=== tensors whose name contains rot / hadamard ===")
for t in reader.tensors:
    if "rot" in t.name or "hadamard" in t.name:
        print("%-60s %-8s ne=%s n_bytes=%d" % (t.name, t.tensor_type.name, list(t.shape), t.n_bytes))

print()
print("=== per-type first and last tensor names (sanity) ===")
first = {}
last = {}
for t in reader.tensors:
    first.setdefault(t.tensor_type.name, t.name)
    last[t.tensor_type.name] = t.name
for name in sorted(first):
    print("%-10s first=%-45s last=%s" % (name, first[name], last[name]))

print()
print("=== blk sizes used ===")
for name in sorted(per_type):
    t = next(x for x in reader.tensors if x.tensor_type.name == name)
    blck, size = GGML_QUANT_SIZES[t.tensor_type]
    print("%-10s blck=%4d type_size=%4d ne0=%d" % (name, blck, size, t.shape[0]))
