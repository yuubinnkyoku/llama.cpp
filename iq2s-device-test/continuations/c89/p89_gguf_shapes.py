import struct, sys, collections

path = r"D:/models/loyal-6gb/loyal-6gb.gguf"

def rd(f, n):
    b = f.read(n)
    if len(b) != n:
        raise EOFError
    return b

def u32(f): return struct.unpack("<I", rd(f, 4))[0]
def u64(f): return struct.unpack("<Q", rd(f, 8))[0]
def i32(f): return struct.unpack("<i", rd(f, 4))[0]

def sk(f):
    n = u64(f)
    return rd(f, n)

# value types
T = {0:("B",1),1:("b",1),2:("H",2),3:("h",2),4:("I",4),5:("i",4),6:("f",4),7:("?",1),
     10:("Q",8),11:("q",8),12:("d",8)}

def rv(f, t):
    if t in T:
        fmt, n = T[t]
        return struct.unpack("<" + fmt, rd(f, n))[0]
    if t == 8:  # string
        return sk(f)
    if t == 9:  # array
        at = u32(f)
        n = u64(f)
        return [rv(f, at) for _ in range(n)]
    raise ValueError("type %d" % t)

with open(path, "rb") as f:
    assert rd(f, 4) == b"GGUF"
    ver = u32(f)
    nt = u64(f)
    nkv = u64(f)
    kv = {}
    for _ in range(nkv):
        k = sk(f).decode("utf-8", "replace")
        t = u32(f)
        kv[k] = rv(f, t)
    tensors = []
    for _ in range(nt):
        name = sk(f).decode("utf-8", "replace")
        nd = u32(f)
        dims = [u64(f) for _ in range(nd)]
        ttype = u32(f)
        off = u64(f)
        tensors.append((name, dims, ttype, off))

# ggml type table (name, block elems, block bytes)
GG = {0:("f32",1,4),1:("f16",1,2),2:("q4_0",32,18),3:("q4_1",32,20),6:("q5_0",32,22),7:("q5_1",32,24),
      8:("q8_0",32,34),9:("q8_1",32,36),10:("q2_k",256,84),11:("q3_k",256,110),12:("q4_k",256,144),
      13:("q5_k",256,176),14:("q6_k",256,210),15:("q8_k",256,292),34:("tq1_0",256,54),35:("tq2_0",256,66),
      30:("iq4_xs",256,136),21:("iq3_s",256,110),22:("iq2_s",256,82),19:("iq2_xxs",256,66)}

def nb(t, ne):
    if t not in GG:
        return None
    _, bee, bpb = GG[t]
    n = 1
    for d in ne:
        n *= d
    return (n // bee) * bpb

hist = collections.Counter()
total = 0
tq = []
for name, dims, ttype, off in tensors:
    hist[GG.get(ttype, (str(ttype),))[0] if ttype in GG else str(ttype)] += 1
    b = nb(ttype, dims)
    if b: total += b
    if ttype == 34:
        tq.append((name, dims))

print("n_kv", nkv, "n_tensors", nt, "tensor_bytes", total, "= %.3f GiB" % (total/2**30))
print("types", dict(hist))
print("tq1_0 tensors", len(tq))
bad = [x for x in tq if x[1][0] % 256 != 0]
print("tq1_0 ne0 not multiple of 256:", len(bad))
for x in bad[:10]:
    print("  BAD", x[0], x[1])
shapes = collections.Counter((d[0], d[1] if len(d) > 1 else 1) for _, d in tq)
print("tq1_0 shapes:", dict(shapes))
print("ndims histogram:", dict(collections.Counter(len(d) for _, d, _, _ in tensors)))

# tiled footprint: 66 B per 32 rows per 256 columns, rounded up to 32 rows
tiled_tq = 0
for name, dims, ttype, off in tensors:
    if ttype != 34:
        continue
    ne = list(dims) + [1] * (4 - len(dims))
    ne1 = (ne[1] + 31) // 32 * 32
    tiled_tq += (ne[0] // 256) * ne1 * ne[2] * ne[3] * 66
raw_tq = 0
for name, dims, ttype, off in tensors:
    if ttype == 34:
        raw_tq += nb(ttype, dims)
rest = total - raw_tq
print("raw tq1_0 %.4f GiB, tiled tq1_0 %.4f GiB (+%.2f%%)" %
      (raw_tq / 2**30, tiled_tq / 2**30, 100.0 * (tiled_tq - raw_tq) / raw_tq))
print("model raw %.4f GiB, model tiled %.4f GiB (+%.4f GiB)" %
      (total / 2**30, (rest + tiled_tq) / 2**30, (tiled_tq - raw_tq) / 2**30))

print("block_count", kv.get("qwen35.block_count") or kv.get("loyal.block_count"), "arch", kv.get("general.architecture"))
for k in ("general.architecture", "general.name", "qwen35.context_length", "qwen35.embedding_length", "qwen35.feed_forward_length", "qwen35.block_count"):
    if k in kv:
        v = kv[k]
        if isinstance(v, bytes):
            v = v.decode("utf-8", "replace")
        print("kv", k, v)
