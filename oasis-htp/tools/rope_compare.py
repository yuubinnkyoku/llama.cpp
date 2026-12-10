#!/usr/bin/env python3
"""Compare two directories of raw float32 dumps element by element.

The derived constant tables are filled with libm trig, so the device and the host differ
in the last bits. This prints max abs and max rel per file and applies a tolerance.
"""

import sys
from pathlib import Path

import numpy as np

TOL = 1e-5


def main() -> int:
    if len(sys.argv) != 3:
        print("usage: rope_compare.py <ref dir> <test dir>", file=sys.stderr)
        return 2
    ref_dir, test_dir = Path(sys.argv[1]), Path(sys.argv[2])
    bad = 0
    print(f"{'file':<20} {'elems':>8} {'max abs':>12} {'max rel':>12} {'verdict'}")
    for ref in sorted(ref_dir.glob("*.bin")):
        test = test_dir / ref.name
        if not test.exists():
            print(f"{ref.name:<20} missing")
            bad += 1
            continue
        a = np.fromfile(ref, dtype=np.float32)
        b = np.fromfile(test, dtype=np.float32)
        if a.size != b.size:
            print(f"{ref.name:<20} size {a.size} vs {b.size}")
            bad += 1
            continue
        d = np.abs(a - b)
        denom = np.maximum(np.abs(a), 1e-12)
        rel = float((d / denom).max()) if a.size else 0.0
        ok = float(d.max()) <= TOL or rel <= TOL
        bad += 0 if ok else 1
        print(f"{ref.name:<20} {a.size:>8} {d.max():>12.3e} {rel:>12.3e} {'ok' if ok else 'FAIL'}")
    print("PASS" if bad == 0 else f"FAIL: {bad} files")
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
