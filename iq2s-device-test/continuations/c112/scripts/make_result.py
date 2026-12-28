"""Build lfm3-c112-result.json from c112 logs."""
from __future__ import annotations

import json
from pathlib import Path

HERE = Path.cwd()
LOGS = HERE / "logs"


def load(name):
    p = LOGS / name
    return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else None


def main():
    a1 = load("a1.json")
    a1t = load("a1-time.json")
    a2 = load("a2.json")
    a2w = load("a2-wall.json")
    b1 = load("b1-analysis.json")
    hsum = load("host-b1-summary.json")
    result = {
        "branch": "codex/c112-draft-quality",
        "base": "1e266a8a5",
        "a0_commit": "48d9bf606",
        "date": "2026-12-29",
        "project": "c112",
        "device": "NX741J",
        "serial": "324753221196",
        "status": "A1_PASS; A2_PEROP_EFFECTIVE; A2_WALL_BLOCKED_DEVICE_LOST; B_DONE",
        "band": {"high": 25.67, "lower_bound_abolished": True,
                 "rule": "SHA/acceptance exact AND ms/token <= 25.67"},
        "A1": {"initial": a1 and {k: a1.get(k) for k in
                                 ["status", "clean_eval_ms_per_token", "clean_cycle_ms",
                                  "clean_D_g_ms", "clean_C16", "pre_env"]},
               "time_intervention": a1t and {k: a1t.get(k) for k in
                                              ["status", "clean_eval_ms_per_token",
                                               "clean_cycle_ms", "clean_D_g_ms", "clean_C16",
                                               "pre_env"]},
               "tz0_hot_attempt": "04:58:13 TZ0_TOO_HOT 51900 (no measurement); retry 05:00:58 tz0=33400"},
        "A2": {"profiles": a2.get("profiles") if a2 else None,
               "wall": (a2w.get("status") if a2w else None),
               "wall_note": "a2_wall.py could not start: adb device 324753221196 not found (device lost after profiles)"},
        "B": {"host": b1, "host_summary": hsum},
    }
    # A3 numbers
    if a1t:
        cyc = a1t["clean_cycle_ms"]
        mean = 1.8095238095238095
        result["A3"] = {
            "cycle_ms": cyc, "eval_ms_per_token": a1t["clean_eval_ms_per_token"],
            "tps_measured_accept": mean * 1000.0 / cyc,
            "needed_mean_for_200tps": 200.0 * cyc / 1000.0,
            "b1_oracle_upper": 2.4352,
            "gap_to_oracle": 200.0 * cyc / 1000.0 - 2.4352,
            "tps_at_oracle": 2.4352 * 1000.0 / cyc,
            "tps_at_galaxy_sampling_5_37": 5.37 * 1000.0 / cyc,
            "tps_at_galaxy_greedy_6_46": 6.46 * 1000.0 / cyc,
        }
        if a2 and a2.get("profiles"):
            pb = a2["profiles"].get("base", {})
            pa = a2["profiles"].get("cap1024", {})
            if pb.get("audit_verify_op_ms") and pa.get("audit_verify_op_ms"):
                d = pb["audit_verify_op_ms"] - pa["audit_verify_op_ms"]
                result["A3"]["op_sum_delta_ms"] = d
                result["A3"]["projected_cycle_ms_after_op_sum"] = cyc - d
                result["A3"]["projected_tps"] = mean * 1000.0 / (cyc - d)
                result["A3"]["projected_needed_mean"] = 200.0 * (cyc - d) / 1000.0
    result["B"]["models"] = {
        "target_qad_q4_0": {"sha256": "43a7d09a0e9cba91b63eb7052488b9564569bddfd65754d2e426465e572a7452",
                            "size": 1049615680},
        "target_q8_0": {"sha256": "8f6b24182258205e9e01e21f1f24a1f208c1e8115578825d202ce39976af20b6",
                        "size": 1846238496},
        "target_f16": {"sha256": "b7ab8b69a85e4dfbf62cdfd0e02d7d051ed09f2c5b84c701771dddb073b85970",
                       "size": 3466626336},
        "draft_q4_0": {"sha256": "21f902addbb3c402f022a63fc2b06f94393eccc091de3c9da7f61451ddd63707",
                       "size": 231948000},
        "draft_q8_0": {"sha256": "0de5d36399e7d6a81f7c3329a211b6ff2164adb42638ec32d9c4f87947b505c0",
                       "size": 368525024},
        "draft_bf16": {"sha256": "e12ed5dd2ac160f7f9f047f65d076e075648576add63d5a24a3d5ad7c5d031e8",
                       "size": 686045568},
        "epoch7_draft": "not public (model card: public release epoch 13) - unverifiable",
    }
    result["B"]["device_reference_c111"] = {
        "chain_mean": 2.0370, "tree34_mean": 2.2963, "tree64_mean": 2.3657,
        "oracle_mean": 2.4352, "cycles": 216,
    }
    result["B"]["host_tq4_dq4"] = {"chain_mean": 4.4272, "tree34_mean": 5.7184,
                                  "oracle_mean": 7.5825, "cycles": 103}
    result["B"]["host_vs_device_argmax"] = "mismatch 5/5 prompts (host tq4_dq4 sha != device c111 B0 sha)"
    result["B"]["cause"] = ("HTP execution numerics: same weights/prompts/code on host CPU gives "
                            "chain 4.4272 / oracle 7.5825 vs device 2.0370 / 2.4352; "
                            "draft/target precision changes are small (chain 4.40-4.80, oracle 7.57-8.09)")
    result["device_loss"] = {
        "time": "2026-12-29 ~05:11:28 JST",
        "detail": "a2_wall.py first adb call failed: adb.exe: device '324753221196' not found. adb devices empty; "
                  "adb reconnect / TCP 192.168.55.12:5555 connect failed; ping to 192.168.55.12 ok; "
                  "adb server restarted. No device operation after that succeeded.",
    }
    (HERE / "lfm3-c112-result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2),
                                                encoding="utf-8")
    print("wrote lfm3-c112-result.json")


if __name__ == "__main__":
    main()
