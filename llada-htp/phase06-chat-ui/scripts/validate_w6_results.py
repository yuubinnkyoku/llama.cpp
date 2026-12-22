#!/usr/bin/env python3
"""Validate W6 normal-chat UI acceptance against the W4.1 token-level anchors."""
from __future__ import annotations

import json
import re
from pathlib import Path

from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(r"D:\llada-w0\device\w6-results-20261222")
EVID = Path(__file__).resolve().parents[1] / "evidence"
W41 = ROOT / "phase04-speed" / "evidence" / "results-w41-20261222"
REF = {
    "math": "dbb36f69729a100d5b423803a6d5b21fb5b2ba29887f937962f42604153e2c1a",
    "chat": "9fc36896fabf3928ab3c25554d60e2531f278d5058181091a76514639dabce4c",
    "knowledge1": "68f6ac0ac10ca01bd8f380ac3d490c2cef805744bcf3306dd1554d4f9c6a940f",
}


def load(p):
    return json.loads(Path(p).read_text())


def txt_hash(d):
    import hashlib

    return hashlib.sha256(
        json.dumps(d["output_tokens"][d["n_input"] :], separators=(",", ":")).encode()
    ).hexdigest()


def parse_progress(path):
    if not path.is_file():
        return None
    m = re.search(r'text="([^"]*diffusion step[^"]*)"', path.read_text(errors="replace"))
    return m.group(1) if m else None


def parse_ttft(path):
    if not path.is_file():
        return None
    matches = re.findall(r"TTFT\s+([0-9.]+)s", path.read_text(errors="replace"))
    return float(matches[-1]) if matches else None


def total_ms(path):
    m = re.search(r"total time: ([0-9.]+)ms", path.read_text(errors="replace"))
    return float(m.group(1)) if m else None


def row_from_result(name, ref=None, activity=False):
    fn = f"w6_llada_activity_{name}" if activity else f"w6_{name}"
    d = load(OUT / f"{fn}_last_result.json")
    row = {
        "name": name,
        "n_input": d.get("n_input"),
        "n_forward": d.get("n_forward"),
        "n_output_tokens": d.get("n_output_tokens"),
        "first_eos_position": d.get("first_eos_position"),
        "early_stopped": d.get("early_stopped"),
        "token_hash": txt_hash(d),
        "internal_ms": total_ms(OUT / f"{fn}_llada_native.log"),
        "gtoken": d.get("n_generated"),
    }
    if ref is not None:
        r = load(W41 / f"w41_20261222_on_{name}.json")
        row["reference_hash"] = REF[name]
        row["hash_match"] = row["token_hash"] == REF[name]
        row["input_tokens_equal_w41_on"] = d.get("input_tokens") == r.get("input_tokens")
        row["output_tokens_equal_w41_on"] = d.get("output_tokens") == r.get("output_tokens")
        row["n_forward_equal_w41_on"] = d.get("n_forward") == r.get("n_forward")
        row["n_input_equal_w41_on"] = d.get("n_input") == r.get("n_input")
    return row


def main():
    tok = AutoTokenizer.from_pretrained(r"D:\llada-w0\models\iLLaDA-8B-Instruct-hf", trust_remote_code=True)
    prompts = json.loads(
        (Path(r"D:\ghq\github.com\yuubinnkyoku\Box\Android\src\app\src\main\assets\llada\prompts.json")).read_text()
    )
    out = {"single_chat": {}, "multi_turn": {}, "activity_regression": {}}

    for name in ["math", "chat", "knowledge1"]:
        row = row_from_result(name, ref=True)
        row["wall_ms"] = int((OUT / f"w6_{name}_ui_wall_ms.txt").read_text().strip())
        row["progress_label"] = parse_progress(OUT / f"w6_ui_{name}_progress_mid.xml")
        row["ui_ttft_s"] = parse_ttft(OUT / f"w6_{name}_final_ui_texts.txt")
        out["single_chat"][name] = row

    # Activity regression files use a different prefix.
    out["activity_regression"]["math"] = row_from_result("math", ref=True, activity=True)

    t1 = load(OUT / "w6_turn1_last_result.json")
    t2 = load(OUT / "w6_turn2_last_result.json")
    a1 = tok.decode(t1["output_tokens"][t1["n_input"] :], skip_special_tokens=True, clean_up_tokenization_spaces=False)
    msgs = [
        {"role": "user", "content": prompts["knowledge1"]},
        {"role": "assistant", "content": a1.strip()},
        {"role": "user", "content": prompts["math"]},
    ]
    expected = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
    expected_ids = tok(expected)["input_ids"]
    out["multi_turn"] = {
        "turn1": row_from_result("turn1", ref=None),
        "turn2": row_from_result("turn2", ref=None),
        "turn1_hash_matches_knowledge1_reference": txt_hash(t1) == REF["knowledge1"],
        "turn1_n_input": t1["n_input"],
        "turn2_n_input": t2["n_input"],
        "turn2_input_tokens_equal_official_chat_template": t2["input_tokens"] == expected_ids,
        "turn2_expected_input_len": len(expected_ids),
        "turn2_n_output_tokens": t2["n_output_tokens"],
        "turn2_first_eos_position": t2["first_eos_position"],
        "turn2_text": tok.decode(t2["output_tokens"][t2["n_input"] :], skip_special_tokens=True, clean_up_tokenization_spaces=False),
        "turn1_text": a1,
    }
    for n, prefix in [("turn1", "w6_turn1"), ("turn2", "w6_turn2")]:
        out["multi_turn"][n]["wall_ms"] = int((OUT / f"w6_{n}_ui_wall_ms.txt").read_text().strip())
        out["multi_turn"][n]["progress_label"] = parse_progress(OUT / f"w6_ui_{n}_progress_mid.xml")
        out["multi_turn"][n]["ui_ttft_s"] = parse_ttft(OUT / f"w6_{n}_final_ui_texts.txt")

    # top-level booleans used by the report
    out["summary"] = {
        "single_hashes_pass": sum(v["hash_match"] for v in out["single_chat"].values()),
        "single_inputs_pass": sum(v["input_tokens_equal_w41_on"] for v in out["single_chat"].values()),
        "single_outputs_pass": sum(v["output_tokens_equal_w41_on"] for v in out["single_chat"].values()),
        "activity_hash_match": out["activity_regression"]["math"].get("hash_match"),
        "multi_turn1_hash_anchor": out["multi_turn"]["turn1_hash_matches_knowledge1_reference"],
        "multi_turn2_template_exact": out["multi_turn"]["turn2_input_tokens_equal_official_chat_template"],
    }
    (EVID / "w6-20261222-validation.json").write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(out["summary"], indent=2))
    for k, v in out["single_chat"].items():
        print(k, v["token_hash"], v["n_forward"], v["internal_ms"], v["wall_ms"], v["ui_ttft_s"], v["progress_label"], v["hash_match"], v["input_tokens_equal_w41_on"])
    print("activity", out["activity_regression"]["math"]["token_hash"], out["activity_regression"]["math"].get("hash_match"))
    print("multi", out["multi_turn"]["turn2_n_input"], out["multi_turn"]["turn2_input_tokens_equal_official_chat_template"], out["multi_turn"]["turn2_text"])
    print("wrote", EVID / "w6-20261222-validation.json")


if __name__ == "__main__":
    main()
