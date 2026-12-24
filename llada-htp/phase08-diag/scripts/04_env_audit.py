#!/usr/bin/env python3
"""W8 Task A2: environment list audit for W4.1-W7 runs and the W8 accepted run."""
from __future__ import annotations

import json
import re
from pathlib import Path

WT = Path(r"D:\ghq\github.com\yuubinnkyoku\llama.cpp-w0")
ROOT = WT / "llada-htp" / "phase08-diag"
OUT = ROOT / "evidence" / "w8-20261224-env-audit.json"
PRESET = WT / "llada-htp/phase03-termination/07-production-preset.md"
BACKEND_DOC = WT / "docs/backend/snapdragon/README.md"
BACKEND = WT / "ggml/src/ggml-hexagon/ggml-hexagon.cpp"
ENVFILE = Path(r"D:\llada-w0\device\w8-diag-20261223\w8_20261224_diag_math_1s2_probe_env.txt")


def main():
    preset = PRESET.read_text(encoding="utf-8")
    docs = BACKEND_DOC.read_text(encoding="utf-8")
    src = BACKEND.read_text(encoding="utf-8")
    envlines = ENVFILE.read_text(encoding="utf-8").splitlines()
    envdict = {}
    for line in envlines:
        if "=" in line:
            k, v = line.split("=", 1)
            envdict[k] = v
    relevant = {k: envdict[k] for k in ["MODEL_PATH", "CTX", "LD_LIBRARY_PATH", "LLADA_PROBE_OUT"] if k in envdict}
    gh_keys = sorted(k for k in envdict if k.startswith("GGML_HEXAGON"))
    mm_keys = sorted(k for k in envdict if "MM_SELECT" in k)

    # Source defaults are read from the named declarations in ggml-hexagon.cpp.
    defaults = {}
    for name in ["opt_mm_select", "opt_mm_fwht", "opt_fa_select", "opt_fa_split", "opt_opbatch",
                 "opt_oppoll", "opt_opfusion", "opt_oplower", "opt_rt_repack", "opt_verbose",
                 "opt_nhvx", "opt_nhmx", "opt_vmvt", "opt_power_mode"]:
        m = re.search(rf"\b{name}\s*=\s*([^;]+);", src)
        defaults[name] = m.group(1).strip() if m else None

    script_hits = {}
    for d in ["phase03-termination", "phase04-speed", "phase05-stageb-box", "phase06-chat-ui", "phase07-prefix-cache"]:
        for p in sorted((WT / "llada-htp" / d / "scripts").glob("*")):
            if not p.is_file() or p.suffix not in (".sh", ".py", ".ps1"):
                continue
            txt = p.read_text(encoding="utf-8", errors="replace")
            gh = len(re.findall(r"GGML_HEXAGON|MM_SELECT|GGML_SCHED_DEBUG", txt))
            if gh:
                script_hits[str(p.relative_to(WT))] = gh
    # include the Box W6 runner, which is not under llada-htp.
    box = Path(r"D:\ghq\github.com\yuubinnkyoku\Box\Android\src\app\src\main\java\com\box\gallery\llada\LladaRunner.kt")
    bt = box.read_text(encoding="utf-8", errors="replace") if box.exists() else ""
    box_env = dict(re.findall(r'env\["([^"]+)"\]\s*=\s*(.+)', bt))

    out = {
        "preset": {
            "path": str(PRESET.relative_to(WT)),
            "bytes": PRESET.stat().st_size,
            "lines": len(preset.splitlines()),
            "preset_has_env_list": bool(re.search(r"env.*一覧|環境変数", preset, re.I)),
            "MM_SELECT_count": preset.count("MM_SELECT"),
            "GGML_HEXAGON_count": preset.count("GGML_HEXAGON"),
            "LD_LIBRARY_PATH_line_numbers": [i for i, l in enumerate(preset.splitlines(), 1) if "LD_LIBRARY_PATH" in l],
            "observation": "07-production-preset.md has no MM_SELECT/env list. It contains only the LD_LIBRARY_PATH prefix in the W4.1 command example (line 98). This contradicts the W8 brief's premise.",
        },
        "backend_docs": {
            "path": "docs/backend/snapdragon/README.md",
            "default_statement": "docs say default is W8A8 integer HMX (--hex-mm-select 3)",
            "MM_SELECT_default_3_lines": [i for i, l in enumerate(docs.splitlines(), 1) if "default" in l.lower() and ("W8A8" in l or "MMSEL" in l or "MM_SELECT" in l)][:20],
        },
        "source_defaults": defaults,
        "source_default_MM_SELECT": {
            "opt_mm_select": defaults.get("opt_mm_select"),
            "value": 3,
            "comment": "3 = W8A8 INT HMX -> FP16 HMX -> HVX -> CPU (default); 2 = FP16 HMX -> HVX -> CPU",
            "note": "The W8 brief says default 2; the actual current source is 3.",
        },
        "actual_w8_probe_env": {
            "path": str(ENVFILE),
            "relevant_values": relevant,
            "GGML_HEXAGON_keys": gh_keys,
            "MM_SELECT_keys": mm_keys,
            "all_env_names": sorted(envdict),
        },
        "w41_to_w7_script_env_hits": script_hits,
        "w6_box_runner_env": box_env,
        "comparison": {
            "w41_w51_w7_probe_runs": "The same phase01 run-probe-device.sh was used: it exports LD_LIBRARY_PATH and LLADA_PROBE_OUT. The callers set MODEL_PATH and CTX. No GGML_HEXAGON_* or MM_SELECT assignments appear in the W4.1-W7 scripts.",
            "w6_box": "LladaRunner.kt sets LLADA_PROBE_OUT, LD_LIBRARY_PATH, ADSP_LIBRARY_PATH, GGML_HEXAGON_LIBHTP_DIR, and LD_PRELOAD; it does not set MM_SELECT or other tuning vars.",
            "w8_actual": "The accepted run's /proc/<pid>/environ contains MODEL_PATH, CTX, LD_LIBRARY_PATH and LLADA_PROBE_OUT and no GGML_HEXAGON_* or MM_SELECT key. Thus MM_SELECT uses the compiled default 3 (W8A8 HMX), not 2.",
        },
        "checks": {
            "preset_has_MM_SELECT": preset.count("MM_SELECT") > 0,
            "preset_has_GGML_HEXAGON": preset.count("GGML_HEXAGON") > 0,
            "actual_env_has_GGML_HEXAGON": bool(gh_keys),
            "actual_env_has_MM_SELECT": bool(mm_keys),
            "actual_env_has_LD_LIBRARY_PATH": "LD_LIBRARY_PATH" in relevant,
            "actual_env_has_LLADA_PROBE_OUT": "LLADA_PROBE_OUT" in relevant,
            "source_default_is_3": defaults.get("opt_mm_select") == "3",
        },
    }
    OUT.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "preset": out["preset"]["observation"],
        "defaults": defaults,
        "actual": out["actual_w8_probe_env"]["relevant_values"],
        "GGML_KEYS": gh_keys, "MM_KEYS": mm_keys,
        "script_hits": script_hits, "w6_env": box_env,
        "checks": out["checks"],
    }, indent=2))


if __name__ == "__main__":
    main()
