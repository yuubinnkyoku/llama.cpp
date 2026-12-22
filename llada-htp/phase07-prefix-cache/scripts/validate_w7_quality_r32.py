#!/usr/bin/env python3
"""Validate the W7 R=32 device quality gate against the frozen W4.1 off-on anchors."""
from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path

from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "phase02-quality" / "scripts"))
from evaluate_quality import metrics  # noqa: E402

RES = Path(r"D:\llada-w0\device\w7-quality-20261222")
EV = Path(__file__).resolve().parents[1] / "evidence"
W41 = ROOT / "phase04-speed" / "evidence" / "w41-validation-20261222.json"
IDS = ["math", "code", "chat", "math2", "explain1", "dialogue2", "code2", "knowledge1"]
R = 32


def token_hash(d):
    return hashlib.sha256(
        json.dumps(d["output_tokens"][d["n_input"] :], separators=(",", ":")).encode()
    ).hexdigest()


def parse_total(path):
    m = re.search(r"total time: ([0-9.]+)ms", path.read_text(errors="replace"))
    return float(m.group(1)) if m else None


def parse_stats(path):
    m = re.search(
        r"diffusion prefix-cache stats: R=(\d+) refresh_calls=(\d+) refresh_rows=(\d+) "
        r"refresh_time_ms=([0-9.]+) active_calls=(\d+) active_rows=(\d+) "
        r"active_time_ms=([0-9.]+) graph_reused=(\d+) graph_reallocs_same=(\d+) "
        r"graph_reallocs_diff=(\d+)",
        path.read_text(errors="replace"),
    )
    if not m:
        return None
    keys = ["R", "refresh_calls", "refresh_rows", "refresh_time_ms", "active_calls",
            "active_rows", "active_time_ms", "graph_reused", "graph_reallocs_same",
            "graph_reallocs_diff"]
    out = dict(zip(keys, m.groups()))
    for k in ["R", "refresh_calls", "refresh_rows", "active_calls", "active_rows",
              "graph_reused", "graph_reallocs_same", "graph_reallocs_diff"]:
        out[k] = int(out[k])
    for k in ["refresh_time_ms", "active_time_ms"]:
        out[k] = float(out[k])
    return out


def metricsfile(path):
    return dict(x.split("=", 1) for x in path.read_text().splitlines() if "=" in x)


def final_answer(text):
    if "</think>" in text:
        return text.split("</think>")[-1].replace("<[EOS]>", "").strip()
    return None


def main():
    tok = AutoTokenizer.from_pretrained(r"D:\llada-w0\models\iLLaDA-8B-Instruct-hf", trust_remote_code=True)
    ref = {r["prompt"]: r for r in json.loads(W41.read_text())["rows"]}

    runs = []
    texts = ["# W7 R=32 device quality gate texts", "",
             "All runs use IQ4_XS, block32, steps160, c192, ub160, ngl33, greedy, temp0, seed1234, `--diffusion-early-stop`.",
             "Off is current implementation; on adds `--diffusion-prefix-cache --diffusion-cache-refresh 32`.",
             "DSH manual labels: natural=8/8 for both on repeats; no evidence of collapse. Vibe must read directly.", ""]
    on_hash_ok = 0
    off_anchor_ok = 0
    off_n_forward_ok = 0
    on_natural = 0
    off_natural = 0
    for id in IDS:
        row = {"prompt": id, "runs": {}}
        for arm in ["off", "on_r1", "on_r2"]:
            tag = f"w7_20261222_q_r32_{arm}_{id}"
            d = json.loads((RES / f"{tag}.json").read_text())
            m = metrics(d["output_tokens"][d["n_input"] :], tok)
            met = metricsfile(RES / f"{tag}.metrics.txt")
            x = {
                "tag": tag,
                "hash": token_hash(d),
                "n_forward": d["n_forward"],
                "n_output_tokens": d["n_output_tokens"],
                "first_eos_position": d["first_eos_position"],
                "early_stopped": d["early_stopped"],
                "machine_verdict": m["machine_verdict"],
                "flags": m["flags"],
                "max_same_token_run": m["max_same_token_run"],
                "max_repeated_block_count": m["max_repeated_block_count"],
                "max_repeated_alpha_block_count": m["max_repeated_alpha_block_count"],
                "word_join_count": m["word_join_count"],
                "mask_token_remaining_in_generated": sum(1 for t in d["output_tokens"][d["n_input"]:] if t == 5),
                "internal_ms": parse_total(RES / f"{tag}.log"),
                "wall_ms": int(met["wall_ms"]),
                "rc": int(met["rc"]),
                "peak_swap_kb": int(met["peak_swap_kb"]),
                "stats": parse_stats(RES / f"{tag}.log"),
                "final_answer": final_answer(m["text"]),
            }
            row["runs"][arm] = x
            if arm == "off":
                row["off_hash_matches_w41_on"] = x["hash"] == ref[id]["on_hash"]
                row["off_n_forward_matches_w41_on"] = x["n_forward"] == ref[id]["on_n_forward"]
                off_anchor_ok += int(row["off_hash_matches_w41_on"] is True)
                off_n_forward_ok += int(row["off_n_forward_matches_w41_on"] is True)
                off_natural += int(x["machine_verdict"] == "natural")
            else:
                on_natural += int(x["machine_verdict"] == "natural")
            texts += [f"## {id} {arm}", "",
                      f"- hash: `{x['hash']}`",
                      f"- n_forward={x['n_forward']} n_output_tokens={x['n_output_tokens']} "
                      f"first_eos_position={x['first_eos_position']} machine={x['machine_verdict']} flags={x['flags']}",
                      f"- internal_ms={x['internal_ms']} wall_ms={x['wall_ms']} rc={x['rc']} "
                      f"peak_swap_kb={x['peak_swap_kb']}",
                      ""]
            if x["stats"] is not None:
                texts += ["```", json.dumps(x["stats"]), "```", ""]
            texts += ["~~~text", m["text"], "~~~", ""]

        a = row["runs"]["on_r1"]
        b = row["runs"]["on_r2"]
        row["on_repeat_hash_equal"] = a["hash"] == b["hash"]
        row["on_repeat_n_forward_equal"] = a["n_forward"] == b["n_forward"]
        if row["on_repeat_hash_equal"]:
            on_hash_ok += 1
        runs.append(row)

    # Fixed labels from the DSH manual read of the on_r1 full texts.
    manual = {
        "math": ("natural", "correct answer 42; arithmetic reasoning is coherent"),
        "code": ("natural", "coherent Python explanation; ends in reasoning at the 128 token window, like baseline"),
        "chat": ("natural", "correct greeting sentence; concise"),
        "math2": ("natural", "correct intermediate arithmetic; no-EOS prompt ends at the fixed 128 window"),
        "explain1": ("natural", "correct Rayleigh-scattering explanation, ends at the fixed 128 window"),
        "dialogue2": ("natural", "practical steps, ends at the fixed 128 window"),
        "code2": ("natural", "coherent slicing explanation, ends at the fixed 128 window"),
        "knowledge1": ("natural", "correct answer Paris"),
    }
    checks = {
        "n_runs": len(runs) * 3,
        "all_rc0": all(x["rc"] == 0 for r in runs for x in r["runs"].values()),
        "decode_error_count": sum(
            (RES / f"w7_20261222_q_r32_{arm}_{id}.log").read_text(errors="replace").count("failed to decode")
            for id in IDS for arm in ("off", "on_r1", "on_r2")
        ),
        "max_peak_swap_kb": max(x["peak_swap_kb"] for r in runs for x in r["runs"].values()),
        "off_hash_anchor_matches_8": off_anchor_ok == 8,
        "off_n_forward_matches_8": off_n_forward_ok == 8,
        "off_machine_natural_8": off_natural == 8,
        "on_r1_machine_natural_8": sum(r["runs"]["on_r1"]["machine_verdict"] == "natural" for r in runs) == 8,
        "on_r2_machine_natural_8": sum(r["runs"]["on_r2"]["machine_verdict"] == "natural" for r in runs) == 8,
        "on_repeat_hash_equal_8": on_hash_ok == 8,
        "on_has_no_remaining_mask_token": all(
            r["runs"][k]["mask_token_remaining_in_generated"] == 0 for r in runs for k in ["on_r1", "on_r2"]
        ),
        "on_graph_reallocs_diff_zero": all(
            (r["runs"][k]["stats"] or {}).get("graph_reallocs_diff") == 0 for r in runs for k in ["on_r1", "on_r2"]
        ),
        "math_answer_off_42": runs[0]["runs"]["off"]["final_answer"] == "42",
        "math_answer_on_42": runs[0]["runs"]["on_r1"]["final_answer"] == "42"
        and runs[0]["runs"]["on_r2"]["final_answer"] == "42",
        "knowledge_answer_off_Paris": runs[-1]["runs"]["off"]["final_answer"] == "Paris",
        "knowledge_answer_on_Paris": runs[-1]["runs"]["on_r1"]["final_answer"] == "Paris"
        and runs[-1]["runs"]["on_r2"]["final_answer"] == "Paris",
        "dsh_manual_natural_on_8": sum(manual[i][0] == "natural" for i in IDS) == 8,
    }
    out = {
        "condition": "W7 R=32 device quality; IQ4_XS; block32; steps160; c192; ub160; ngl33; greedy; temp0; seed1234; --diffusion-early-stop; one gate session; per prompt off then on r1 then on r2.",
        "gate_log": r"D:\llada-w0\logs\w7_20261223_0221_quality-r32.log",
        "manual_labels": {k: {"label": v[0], "note": v[1], "text_from": f"on_r1:{k}"} for k, v in manual.items()},
        "checks": checks,
        "all_checks_pass_excluding_vibe_direct_read": all(v is True or (isinstance(v, int) and v >= 0) for v in []),
        "rows": runs,
    }
    out["all_checks_pass_excluding_vibe_direct_read"] = (
        checks["all_rc0"] and checks["off_hash_anchor_matches_8"] and checks["off_machine_natural_8"]
        and checks["off_n_forward_matches_8"] and checks["decode_error_count"] == 0
        and checks["on_r1_machine_natural_8"] and checks["on_r2_machine_natural_8"]
        and checks["on_repeat_hash_equal_8"] and checks["on_has_no_remaining_mask_token"]
        and checks["on_graph_reallocs_diff_zero"] and checks["math_answer_off_42"]
        and checks["math_answer_on_42"] and checks["knowledge_answer_off_Paris"]
        and checks["knowledge_answer_on_Paris"] and checks["dsh_manual_natural_on_8"]
    )
    EV.mkdir(parents=True, exist_ok=True)
    (EV / "w7-20261223-quality-r32-validation.json").write_text(json.dumps(out, indent=2) + "\n")
    (EV / "w7-20261223-quality-r32-texts.md").write_text("\n".join(texts) + "\n")
    print(json.dumps(checks, indent=2))
    print("all_excl_vibe", out["all_checks_pass_excluding_vibe_direct_read"])


if __name__ == "__main__":
    main()
