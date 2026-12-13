#!/usr/bin/env python3
"""Phase 85: byte census of a GGUF by tensor type.

Reads only the metadata and the tensor info table, so a header-only copy of the
file is enough. Tensor sizes come from the next tensor offset; the last one is
taken from the full file size, which the caller passes in.

  p85_census.py <header-copy> <full-file-size>
"""
import struct
import sys

GGUF_MAGIC = b"GGUF"

# scalar sizes of the metadata value types
SCALAR = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}

TYPE_NAMES = {
    0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 6: "Q5_0", 7: "Q5_1", 8: "Q8_0",
    9: "Q8_1", 10: "Q2_K", 11: "Q3_K", 12: "Q4_K", 13: "Q5_K", 14: "Q6_K",
    15: "Q8_K", 16: "IQ2_XXS", 17: "IQ2_XS", 18: "IQ3_XXS", 19: "IQ1_S",
    20: "IQ4_NL", 21: "IQ3_S", 22: "IQ2_S", 23: "IQ4_XS", 24: "I8", 25: "I16",
    26: "I32", 27: "I64", 28: "F64", 29: "IQ1_M", 30: "BF16", 34: "TQ1_0",
    35: "TQ2_0", 39: "MXFP4", 40: "NVFP4", 41: "Q1_0", 42: "Q2_0", 43: "F8_E4M3",
}


class Reader:
    def __init__(self, data):
        self.d = data
        self.p = 0

    def take(self, n):
        b = self.d[self.p:self.p + n]
        if len(b) != n:
            raise EOFError("header copy too short at %d" % self.p)
        self.p += n
        return b

    def u32(self):
        return struct.unpack("<I", self.take(4))[0]

    def u64(self):
        return struct.unpack("<Q", self.take(8))[0]

    def string(self):
        n = self.u64()
        return self.take(n).decode("utf-8", "replace")

    def value(self, vtype):
        if vtype in SCALAR:
            return self.take(SCALAR[vtype])
        if vtype == 8:
            return self.string()
        if vtype == 9:
            etype = self.u32()
            count = self.u64()
            if etype == 8:
                for _ in range(count):
                    self.string()
            elif etype in SCALAR:
                self.take(SCALAR[etype] * count)
            else:
                raise ValueError("array elem type %d" % etype)
            return None
        raise ValueError("metadata type %d" % vtype)


def main():
    path, full_size = sys.argv[1], int(sys.argv[2])
    with open(path, "rb") as f:
        data = f.read()
    r = Reader(data)

    if r.take(4) != GGUF_MAGIC:
        sys.exit("not a GGUF file")
    version = r.u32()
    n_tensors = r.u64()
    n_kv = r.u64()
    print("version %d tensors %d kv %d" % (version, n_tensors, n_kv))

    align = 32
    for _ in range(n_kv):
        key = r.string()
        vtype = r.u32()
        val = r.value(vtype)
        if key == "general.alignment" and vtype == 4:
            align = struct.unpack("<I", val)[0]
    print("alignment %d" % align)

    tensors = []
    for _ in range(n_tensors):
        name = r.string()
        n_dims = r.u32()
        dims = [r.u64() for _ in range(n_dims)]
        ttype = r.u32()
        off = r.u64()
        tensors.append((off, name, ttype, dims))

    data_start = (r.p + align - 1) // align * align
    print("info bytes %d data start %d" % (r.p, data_start))

    tensors.sort()
    per_type_bytes = {}
    per_type_count = {}
    for i, (off, name, ttype, dims) in enumerate(tensors):
        if i + 1 < len(tensors):
            size = tensors[i + 1][0] - off
        else:
            size = (full_size - data_start) - off
        tname = TYPE_NAMES.get(ttype, "type%d" % ttype)
        per_type_bytes[tname] = per_type_bytes.get(tname, 0) + size
        per_type_count[tname] = per_type_count.get(tname, 0) + 1

    total = sum(per_type_bytes.values())
    print("data bytes %d" % total)
    for tname in sorted(per_type_bytes, key=lambda k: -per_type_bytes[k]):
        b = per_type_bytes[tname]
        print("TYPE %-9s %4d tensors %14d B  %6.2f %%" %
              (tname, per_type_count[tname], b, 100.0 * b / total))


if __name__ == "__main__":
    main()
