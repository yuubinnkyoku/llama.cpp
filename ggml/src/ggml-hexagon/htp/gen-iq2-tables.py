#!/usr/bin/env python3
"""Generate the HVX lookup tables for IQ2_XS and IQ2_S from the ggml grid tables.

The 2.0 hexagon kernels keep one 16-bit code word per grid entry: 8 elements
at 2 bits each, element 0 in the low bits. Values 0x08, 0x19, 0x2b map to
codes 0, 1, 2. The 16-entry nibble table expands one nibble (2 elements) into
the 2 byte values; each entry occupies 4 bytes with only the low halfword used.

Run with --check to compare the tables generated here against the checked-in
headers and against iq2xxs-tables.h.
"""
import re
import sys

GRID_VALUE_TO_CODE = {0x08: 0, 0x19: 1, 0x2b: 2}

# type name, ggml grid table, header, C table name, tile header, entries
TABLES = [
    ("iq2xs", "IQ2_XS", "iq2xs_grid", "iq2xs-tables.h", "htp_iq2xs_lut", "HTP_IQ2XS_TABLE_BYTES", 512),
    ("iq2s",  "IQ2_S",  "iq2s_grid",  "iq2s-tables.h",  "htp_iq2s_lut",  "HTP_IQ2S_TABLE_BYTES",  1024),
]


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


def build(common, grid_name, entries):
    grids = parse_grid(common, grid_name)
    if len(grids) != entries:
        raise SystemExit("table %s: got %d entries, want %d" % (grid_name, len(grids), entries))
    codes = b"".join(code_word(g).to_bytes(2, "little") for g in grids)
    return nibble_table() + codes


def header_text(name, display, cname, size_macro, body):
    return """#ifndef HTP_%s_TABLES_H
#define HTP_%s_TABLES_H

// %s lookup tables, copied to VTCM per op (see ggml-common.h: %s_grid)
// nibble table: 16 entries of 4 B (low halfword used by vlut16), 2 grid magnitudes (2-bit codes -> 8, 25, 43) per 4-bit index, then
// %d halfword grid codes (2 bits per element, element 0 in the low bits)

#include <stdint.h>
#include "htp-tensor.h"

static const uint8_t __attribute__((aligned(128))) %s[%s] = {
%s
};

#endif // HTP_%s_TABLES_H
""" % (name.upper(), name.upper(), display, name, len(body) // 2 - 64, cname, size_macro,
       emit_bytes(body), name.upper())


def main():
    common = "ggml/src/ggml-common.h"
    root = "ggml/src/ggml-hexagon/htp/"
    check = "--check" in sys.argv
    for name, display, grid, header, cname, size_macro, entries in TABLES:
        body = build(common, grid, entries)
        if check:
            text = open(root + header, encoding="utf-8").read()
            m = re.search(r"%s\[%s\] = \{(.*?)\};" % (cname, size_macro), text, re.S)
            if not m:
                raise SystemExit("%s: table %s not found" % (header, cname))
            raw = bytes(int(v, 16) for v in re.findall(r"0x[0-9a-fA-F]{2}", m.group(1)))
            if raw != body:
                raise SystemExit("%s: table mismatch (%d vs %d B)" % (header, len(raw), len(body)))
            print("%s table reproduced: nibble 128 B + grid %d B" % (name, len(body) - 128))
        else:
            open(root + header, "w", encoding="utf-8", newline="\n").write(
                header_text(name, display, cname, size_macro, body))
            print("wrote %s: nibble 128 B + grid %d B" % (header, len(body) - 128))

    if check:
        # the nibble table must stay in sync with the checked-in IQ2_XXS table
        header = open(root + "iq2xxs-tables.h", encoding="utf-8").read()
        m = re.search(r"htp_iq2xxs_lut\[HTP_IQ2XXS_TABLE_BYTES\] = \{(.*?)\};", header, re.S)
        raw = bytes(int(v, 16) for v in re.findall(r"0x[0-9a-fA-F]{2}", m.group(1)))
        if raw[:128] != nibble_table():
            raise SystemExit("iq2xxs nibble table mismatch")
        print("iq2xxs nibble table matches")


if __name__ == "__main__":
    main()
