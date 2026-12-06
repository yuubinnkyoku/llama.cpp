#!/usr/bin/env python3
"""Generate the HVX grid tables for IQ3_XXS and IQ3_S from the ggml grid tables.

The 2.0 hexagon kernels read the 4 magnitude bytes of a grid entry with one word
gather, so the VTCM table holds the raw iq3xxs_grid / iq3s_grid bytes.

Run with --check to compare the tables generated here against the checked-in
headers.
"""
import re
import sys

# type name, ggml grid table, element type, header, C table name, tile header
TABLES = [
    ("iq3xxs", "IQ3_XXS", "iq3xxs_grid", "uint32_t", "iq3xxs-tables.h", "htp_iq3xxs_grid", "HTP_IQ3XXS_GRID_BYTES"),
    ("iq3s",   "IQ3_S",   "iq3s_grid",   "uint32_t", "iq3s-tables.h",   "htp_iq3s_grid",   "HTP_IQ3S_GRID_BYTES"),
]


def parse_grid(path, name, elem):
    text = open(path, encoding="utf-8", errors="replace").read()
    m = re.search(r"GGML_TABLE_BEGIN\(%s, %s, (\d+)\)(.*?)GGML_TABLE_END" % (elem, name), text, re.S)
    if not m:
        raise SystemExit("table %s not found" % name)
    count = int(m.group(1))
    values = [int(v, 16) for v in re.findall(r"0x[0-9a-fA-F]+", m.group(2))]
    if len(values) != count:
        raise SystemExit("table %s: got %d values, want %d" % (name, len(values), count))
    return values


def emit_bytes(data):
    out = []
    for i in range(0, len(data), 16):
        out.append("    " + ", ".join("0x%02x" % b for b in data[i:i + 16]) + ",")
    return "\n".join(out)


def build(common, grid, elem):
    values = parse_grid(common, grid, elem)
    return b"".join(v.to_bytes(4, "little") for v in values)


def header_text(name, display, grid, cname, size_macro, body):
    return """#ifndef HTP_%s_TABLES_H
#define HTP_%s_TABLES_H

// %s grid, copied to VTCM per op (see ggml-common.h: %s). One entry is the 4
// magnitude bytes of a grid point, read by a word gather.

#include <stdint.h>
#include "htp-tensor.h"

static const uint8_t __attribute__((aligned(128))) %s[%s] = {
%s
};

#endif // HTP_%s_TABLES_H
""" % (name.upper(), name.upper(), display, grid, cname, size_macro, emit_bytes(body), name.upper())


def main():
    common = "ggml/src/ggml-common.h"
    root = "ggml/src/ggml-hexagon/htp/"
    check = "--check" in sys.argv
    for name, display, grid, elem, header, cname, size_macro in TABLES:
        body = build(common, grid, elem)
        if check:
            text = open(root + header, encoding="utf-8").read()
            m = re.search(r"%s\[%s\] = \{(.*?)\};" % (cname, size_macro), text, re.S)
            if not m:
                raise SystemExit("%s: table %s not found" % (header, cname))
            raw = bytes(int(v, 16) for v in re.findall(r"0x[0-9a-fA-F]{2}", m.group(1)))
            if raw != body:
                raise SystemExit("%s: table mismatch (%d vs %d B)" % (header, len(raw), len(body)))
            print("%s grid reproduced: %d entries, %d B" % (name, len(body) // 4, len(body)))
        else:
            open(root + header, "w", encoding="utf-8", newline="\n").write(
                header_text(name, display, grid, cname, size_macro, body))
            print("wrote %s: %d entries, %d B" % (header, len(body) // 4, len(body)))


if __name__ == "__main__":
    main()
