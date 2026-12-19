#!/usr/bin/env python3
"""Write a stable metadata and tensor inventory for a GGUF file."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT / "gguf-py"))

import gguf  # noqa: E402


PREVIEW_COUNT = 8


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _json_scalar(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, bytes):
        return {"bytes": len(value), "sha256": hashlib.sha256(value).hexdigest()}
    return value


def _summarize(value: Any) -> Any:
    value = _json_scalar(value)
    if isinstance(value, np.ndarray):
        flat = value.reshape(-1)
        if flat.size <= 32:
            return [_json_scalar(item) for item in flat.tolist()]
        return {
            "kind": "array",
            "length": int(flat.size),
            "sha256": hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest(),
            "preview": [_json_scalar(item) for item in flat[:PREVIEW_COUNT].tolist()],
        }
    if isinstance(value, (list, tuple)):
        if len(value) <= 32:
            return [_json_scalar(item) for item in value]
        rendered = json.dumps(value, ensure_ascii=False, separators=(",", ":"), default=str).encode()
        return {
            "kind": "array",
            "length": len(value),
            "sha256": hashlib.sha256(rendered).hexdigest(),
            "preview": value[:PREVIEW_COUNT],
        }
    return value


def _type_name(t: Any) -> str:
    return getattr(t, "name", str(t))


def describe(path: Path) -> dict[str, Any]:
    reader = gguf.GGUFReader(str(path), "r")

    metadata: dict[str, Any] = {}
    for name in sorted(reader.fields):
        field = reader.fields[name]
        contents = field.contents()
        metadata[name] = {
            "types": [_type_name(t) for t in field.types],
            "count": len(contents) if isinstance(contents, (list, np.ndarray)) else 1,
            "value": _summarize(contents),
        }

    tensors: list[dict[str, Any]] = []
    tensor_types: dict[str, int] = {}
    for tensor in sorted(reader.tensors, key=lambda t: t.name):
        dtype = _type_name(tensor.tensor_type)
        tensor_types[dtype] = tensor_types.get(dtype, 0) + 1
        tensors.append({
            "name": tensor.name,
            "shape": [int(x) for x in tensor.shape],
            "type": dtype,
            "n_elements": int(tensor.n_elements),
            "n_bytes": int(tensor.n_bytes),
            "data_offset": int(tensor.data_offset),
        })

    return {
        "path": str(path.resolve()),
        "size": path.stat().st_size,
        "sha256": _sha256_file(path),
        "gguf_version": int(reader.fields["GGUF.version"].contents()),
        "tensor_count": len(tensors),
        "metadata_count": len(metadata),
        "tensor_types": dict(sorted(tensor_types.items())),
        "metadata": metadata,
        "tensors": tensors,
    }


def write_markdown(info: dict[str, Any], out_path: Path) -> None:
    lines = [
        f"# GGUF arch facts: {Path(info['path']).name}",
        "",
        f"- path: `{info['path']}`",
        f"- size: {info['size']} bytes",
        f"- sha256: `{info['sha256']}`",
        f"- gguf_version: {info['gguf_version']}",
        f"- tensors: {info['tensor_count']} ({', '.join(f'{k}={v}' for k, v in info['tensor_types'].items())})",
        f"- metadata keys: {info['metadata_count']}",
        "",
        "## Metadata",
        "",
        "| key | type | count | value |",
        "| --- | --- | ---: | --- |",
    ]
    for name, entry in info["metadata"].items():
        value = json.dumps(entry["value"], ensure_ascii=False, separators=(",", ":"))
        value = value.replace("|", "\\|").replace("\n", "\\n")
        if len(value) > 300:
            value = value[:297] + "..."
        lines.append(
            f"| {name.replace('|', '\\\\|')} | {'/'.join(entry['types'])} | {entry['count']} | `{value}` |"
        )
    lines += [
        "",
        "## Tensors",
        "",
        "| name | type | shape | elements | bytes |",
        "| --- | --- | --- | ---: | ---: |",
    ]
    for tensor in info["tensors"]:
        lines.append(
            f"| {tensor['name']} | {tensor['type']} | {tensor['shape']} | {tensor['n_elements']} | {tensor['n_bytes']} |"
        )
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("gguf", type=Path)
    parser.add_argument("--json", type=Path, required=True)
    parser.add_argument("--markdown", type=Path)
    parser.add_argument("--sha256", help="use an already computed file hash")
    args = parser.parse_args()

    info = describe(args.gguf)
    if args.sha256 is not None:
        info["sha256"] = args.sha256.lower()
    args.json.parent.mkdir(parents=True, exist_ok=True)
    args.json.write_text(json.dumps(info, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if args.markdown is not None:
        args.markdown.parent.mkdir(parents=True, exist_ok=True)
        write_markdown(info, args.markdown)
    print(
        f"{args.gguf.name}: {info['tensor_count']} tensors, "
        f"{info['metadata_count']} metadata keys, sha256={info['sha256']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
