"""Push the c111 device build (build/c111-device) to /data/local/tmp/c111/bin and verify hashes."""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from pathlib import Path

HERE = Path.cwd()
C96 = Path(r"D:\ghq\github.com\yuubinnkyoku\llama.cpp-c96")
sys.path.insert(0, str(C96 / "iq2s-device-test" / "continuations" / "c109" / "scripts"))
import c109_run as m

BUILD = Path(r"D:\ghq\github.com\yuubinnkyoku\llama.cpp-c111\build\c111-device")
BIN = "/data/local/tmp/c111/bin"
m.LOGS = HERE / "logs"
m.RESULT = m.LOGS / "deploy.json"


def sha_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def main():
    assert os.environ.get("NPU_ADB_SERIAL") == m.ADB_TARGET == "324753221196"
    files = sorted([p for p in (BUILD / "bin").iterdir() if p.is_file()], key=lambda p: p.name)
    files.append(BUILD / "ggml" / "src" / "ggml-hexagon" / "libggml-htp-v81.so")
    rc, out = m.adb(["shell", "mkdir -p " + BIN])
    assert rc == 0
    recs = []
    for f in files:
        rc, out = m.adb(["push", str(f), BIN + "/" + f.name], timeout=600)
        if rc != 0:
            print(out.decode("utf-8", "replace"), flush=True)
            raise SystemExit("push failed: " + f.name)
        recs.append({"name": f.name, "size": f.stat().st_size, "local_sha": sha_file(f)})
    m.sh("chmod 755 " + BIN + "/llama-cli")
    rc, out = m.sh("cd " + BIN + " && sha256sum " + " ".join(r["name"] for r in recs))
    got = {}
    for line in out.splitlines():
        p = line.split()
        if len(p) >= 2:
            got[p[1].lstrip("*")] = p[0]
    for r in recs:
        r["device_sha"] = got.get(r["name"])
        r["match"] = r["device_sha"] == r["local_sha"]
    state = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "bin": BIN, "files": recs,
             "all_match": all(r["match"] for r in recs)}
    m.LOGS.mkdir(exist_ok=True)
    (m.LOGS / "deploy.json").write_text(json.dumps(state, indent=2), encoding="utf-8")
    print("DEPLOY", state["all_match"], len(recs), flush=True)
    if not state["all_match"]:
        raise SystemExit("hash mismatch")
    return 0


if __name__ == "__main__":
    sys.exit(main())
