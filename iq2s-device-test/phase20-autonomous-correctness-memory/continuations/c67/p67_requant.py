#!/usr/bin/env python3
"""Phase 67 - requantize selected IQ1_M tensors to a type the HTP can hold.

Why this exists: two tensors, blk.31.ffn_gate.weight and blk.33.ffn_gate.weight,
are IQ1_M. The fork's HTP repack list has no IQ1_M, so at ngl 44 they fall back
to the CPU and each forces a CPU to HTP round trip on every pass.

Design choices:
  - only the named tensors are re-encoded. Every other tensor is copied as raw
    bytes with its original dtype, and the tool verifies that afterwards by
    re-reading the output and comparing each untouched tensor byte for byte.
  - the target type is Q4_0, not the IQ2_XS the brief suggested first. gguf-py
    ships dequantizers but no encoders, so an IQ2_XS encoder would have to be
    written from its grid, which is a large and easy place to be subtly wrong.
    Q4_0 is 32-element blocks of one fp16 scale plus nibbles, it is in the fork's
    repack list, and its encoder can be checked against gguf-py's own reference
    decoder. Q4_0 is 4.5 bpw against IQ1_M's 1.75, so quality moves up, not down.
  - the source model is never written. Output is a separate file.

Usage: p67_requant.py <src.gguf> <dst.gguf> [tensor ...]
"""
import sys
import numpy as np
import gguf
from gguf import GGUFReader, GGUFWriter, GGMLQuantizationType


def quantize_q4_0(x: np.ndarray) -> bytes:
    """Port of ggml's quantize_row_q4_0_ref so the bytes match the reference."""
    x = np.asarray(x, dtype=np.float32).reshape(-1, 32)
    n = x.shape[0]

    amax = np.zeros(n, dtype=np.float32)
    vmax = np.zeros(n, dtype=np.float32)
    for j in range(32):
        ax = np.abs(x[:, j])
        upd = ax > amax
        amax = np.where(upd, ax, amax)
        vmax = np.where(upd, x[:, j], vmax)

    d = vmax / -8.0
    id_ = np.where(d != 0, 1.0 / np.where(d != 0, d, 1.0), 0.0).astype(np.float32)

    # +8.5 then truncate toward zero, which is round to nearest for the 0..15 range
    xi = (x * id_[:, None] + 8.5).astype(np.int32)
    xi = np.clip(xi, 0, 15).astype(np.uint8)

    qs = (xi[:, :16] | (xi[:, 16:] << 4)).astype(np.uint8)
    d16 = d.astype(np.float16)
    out = np.empty(n * 18, dtype=np.uint8)
    out.view(np.float16)[0::9] = d16  # 2-byte scale at the front of each 18-byte block
    blocks = out.reshape(n, 18)
    blocks[:, 2:] = qs
    return blocks.tobytes()


def dequantize_q4_0(raw: bytes) -> np.ndarray:
    """Reference decode via gguf-py, used to prove the encoder is sane."""
    return gguf.quants.dequantize(np.frombuffer(raw, dtype=np.uint8), GGMLQuantizationType.Q4_0)


def main() -> int:
    if len(sys.argv) < 3:
        print(__doc__)
        return 2
    src, dst = sys.argv[1], sys.argv[2]
    targets = sys.argv[3:] or ["blk.31.ffn_gate.weight", "blk.33.ffn_gate.weight"]

    reader = GGUFReader(src)
    arch = reader.get_field("general.architecture")
    arch = arch.contents() if arch is not None else None
    writer = GGUFWriter(dst, arch=arch, use_temp_file=True)

    for key, field in reader.fields.items():
        if key == "general.architecture" or key.startswith("GGUF."):
            continue
        try:
            sub = getattr(field.types[-1], "name", None)
            writer.add_key_value(key, field.contents(), field.types[0],
                                 gguf.GGUFValueType[sub] if sub else None)
        except Exception as exc:  # noqa: BLE001 - metadata copy is best effort, reported
            print(f"WARN kv {key}: {exc}")

    converted = {}
    for t in reader.tensors:
        name = t.name
        data = np.asarray(t.data)
        is_quant = gguf.GGML_QUANT_SIZES[t.tensor_type][0] > 1 if t.tensor_type in gguf.GGML_QUANT_SIZES else False
        quant_types = gguf.GGML_QUANT_SIZES
        is_quant = t.tensor_type in quant_types and quant_types[t.tensor_type][0] > 1

        if name in targets and t.tensor_type == GGMLQuantizationType.IQ1_M:
            f32 = np.asarray(gguf.quants.dequantize(data, GGMLQuantizationType.IQ1_M),
                             dtype=np.float32).reshape(-1)
            enc = quantize_q4_0(f32)
            back = dequantize_q4_0(enc)
            scale = float(np.abs(f32).max()) if f32.size else 1.0
            converted[name] = (int(data.nbytes), len(enc), float(np.abs(back - f32).max()), scale)
            ne0 = int(t.shape[0])
            rows = int(np.prod(t.shape[1:])) if len(t.shape) > 1 else 1
            writer.add_tensor(name, np.frombuffer(enc, dtype=np.uint8),
                              raw_shape=[rows, (ne0 // 32) * 18], raw_dtype=GGMLQuantizationType.Q4_0)
            continue

        if name in targets:
            print(f"SKIP {name}: type {t.tensor_type.name}, not IQ1_M")

        if is_quant:
            # quantized data arrives as uint8 with one byte per stored byte; the
            # writer wants the byte shape in that case
            writer.add_tensor(name, data, raw_shape=list(data.shape), raw_dtype=t.tensor_type)
        else:
            # typed data keeps its own shape; passing uint8 here would make the
            # writer treat the shape as bytes and record a wrong logical shape
            writer.add_tensor(name, data, raw_dtype=t.tensor_type)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    print(f"WROTE {dst}")
    for name, (o, n, emax, scale) in converted.items():
        print(f"CONVERTED {name}: {o} -> {n} bytes, max abs err {emax:.6g} (max |x| {scale:.4g})")

    # prove every untouched tensor survived byte for byte
    out_reader = GGUFReader(dst)
    src_map = {t.name: t for t in reader.tensors}
    bad = 0
    for t in out_reader.tensors:
        if t.name in targets:
            continue
        orig = np.asarray(src_map[t.name].data).tobytes()
        now = np.asarray(t.data).tobytes()
        if orig != now or src_map[t.name].tensor_type != t.tensor_type:
            print(f"MISMATCH {t.name}")
            bad += 1
    print(f"BYTE_IDENTICAL_CHECK untouched={len(out_reader.tensors) - len(targets)} mismatches={bad}")
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
