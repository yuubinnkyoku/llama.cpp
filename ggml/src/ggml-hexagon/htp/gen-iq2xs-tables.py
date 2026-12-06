#!/usr/bin/env python3
"""Generate the HVX lookup table for IQ2_XS from the ggml grid tables.

The 2.0 hexagon kernels keep one 16-bit code word per grid entry: 8 elements
at 2 bits each, element 0 in the low bits. Values 0x08, 0x19, 0x2b map to
codes 0, 1, 2. The 16-entry nibble table expands one nibble (2 elements) into
the 2 byte values; each entry occupies 4 bytes with only the low halfword used.

Run with --check to compare the IQ2_XXS table generated here against the
checked-in iq2xxs-tables.h.
"""
import re
import sys

GRID_VALUE_TO_CODE = {0x08: 0, 0x19: 1, 0x2b: 2}


def parse_grid(path, name):
    text = open(path, encoding="utf-8", errors="replace").read()
    m = re.search(r"GGML_TABLE_BEGIN\(uint64_t, %s, (\d+)\)(.*?)GGML_TABLE_END" % name,
                  text, re.S)
    if not m:
        raise SystemExit("table %s not found" % name)
    count = int(m.group(1))
    values = [int(v, 16) for v in re.findall(r"0x[0-9a-fA-F]+", m.group(2))]
    if len(values) != count:
        raise SystemExit("table %s: got %d values, want %d" % (name, len(values), count))
    return values


def code_word(grid):
    code = 0
    for j in range(8):
        b = (grid >> (8 * j)) & 0xFF
        code |= GRID_VALUE_TO_CODE[b] << (2 * j)
    return code


def nibble_table():
    # nibble = c0 | c1 << 2, low byte = value(c0), high byte = value(c1)
    value = {0: 0x08, 1: 0x19, 2: 0x2b, 3: 0x2b}
    data = bytearray()
    for n in range(16):
        c0, c1 = n & 3, (n >> 2) & 3
        data += (value[c0] | (value[c1] << 8)).to_bytes(2, "little")
        data += b"\x00\x00"
    data += bytes(64)  # pad the 64 B table to the 128 B nibble region
    return bytes(data)


def emit_bytes(data):
    out = []
    for i in range(0, len(data), 16):
        out.append("    " + ", ".join("0x%02x" % b for b in data[i:i + 16]) + ",")
    return "\n".join(out)


def main():
    common = "ggml/src/ggml-common.h"
    if "--check" in sys.argv:
        grids = parse_grid(common, "iq2xxs_grid")
        codes = b"".join(code_word(g).to_bytes(2, "little") for g in grids)
        nib = nibble_table()
        header = open("ggml/src/ggml-hexagon/htp/iq2xxs-tables.h", encoding="utf-8").read()
        body = re.search(r"htp_iq2xxs_lut\[HTP_IQ2XXS_TABLE_BYTES\] = \{(.*?)\};", header, re.S).group(1)
        raw = bytes(int(v, 16) for v in re.findall(r"0x[0-9a-fA-F]{2}", body))
        assert len(raw) == 128 + 512, len(raw)
        assert raw[:128] == nib, "nibble table mismatch"
        assert raw[128:] == codes, "grid code mismatch"
        print("iq2xxs table reproduced: nibble 128 B + grid %d B" % len(codes))
        return

    grids = parse_grid(common, "iq2xs_grid")
    codes = b"".join(code_word(g).to_bytes(2, "little") for g in grids)
    body = nibble_table() + codes
    assert len(body) == 128 + 1024, len(body)
    text = """#ifndef HTP_IQ2XS_TABLES_H
#define HTP_IQ2XS_TABLES_H

// IQ2_XS lookup tables, copied to VTCM per op (see ggml-common.h: iq2xs_grid)
// nibble table: 16 entries of 4 B (low halfword used by vlut16), 2 grid magnitudes (2-bit codes -> 8, 25, 43) per 4-bit index, then
// 512 halfword grid codes (2 bits per element, element 0 in the low bits)

#include <stdint.h>
#include "htp-tensor.h"

static const uint8_t __attribute__((aligned(128))) htp_iq2xs_lut[HTP_IQ2XS_TABLE_BYTES] = {
%s
};

#endif // HTP_IQ2XS_TABLES_H
""" % emit_bytes(body)
    open("ggml/src/ggml-hexagon/htp/iq2xs-tables.h", "w", encoding="utf-8", newline="\n").write(text)
    print("wrote iq2xs-tables.h: nibble 128 B + grid %d B" % len(codes))


if __name__ == "__main__":
    main()
