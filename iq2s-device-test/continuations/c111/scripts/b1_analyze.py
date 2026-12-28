"""c111 B1: offline acceptance analysis from the B0 diagnostic records.

For each recorded anchor (start position):
  - continuation T_i = concat(accepted[i:]) of the target token stream.
  - chain: the greedy DFlash2 chain (draft field) vs T_i.
  - tree: best-first tree over the 16x16 selector lattice, conditional softmax only
    (same algorithm as the lfm3-metal df2_tree, without its top-16 mass term cm),
    for node budgets N = M - 1 with M in {16, 32, 34, 35, 64}.
  - oracle: at each depth, whether the target token is in the top-16 candidate list.

Mean acceptance = 1 + sum_d P(survival at depth d), the c110 B1 convention.
"""
from __future__ import annotations

import heapq
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path.cwd()
LOGS = HERE / "logs"
PROMPTS = ["jp_capital", "en_capital", "math", "en_free", "jp_short"]
M_LIST = [16, 32, 34, 35, 64]
MAX_DEPTH = 15


def load_cycles(path: Path):
    drafts = {}
    accepts = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        r = json.loads(line)
        if r["t"] == "d":
            drafts[(r["seq"], r["pos0"])] = r
        elif r["t"] == "a":
            accepts[(r["seq"], r["pos0"])] = r
    keys = sorted(set(drafts) & set(accepts), key=lambda k: (k[1], k[0]))
    cycles = []
    for k in keys:
        d, a = drafts[k], accepts[k]
        assert d["anchor"] == a["anchor"], (k, d["anchor"], a["anchor"])
        cycles.append({"seq": k[0], "pos0": k[1], "anchor": d["anchor"],
                       "cand": d["cand"], "score": d["score"], "draft": d["draft"],
                       "accepted": a["accepted"], "n_draft": a["n_draft"]})
    return cycles, {"drafts": len(drafts), "accepts": len(accepts),
                    "unpaired": len(set(drafts) ^ set(accepts))}


def logsoftmax_row(scores):
    m = max(scores)
    s = sum(math.exp(x - m) for x in scores)
    lse = m + math.log(s)
    return [x - lse for x in scores]


def chain_accept(c, T):
    n = 0
    for i, t in enumerate(c["draft"]):
        if i < len(T) and T[i] == t:
            n += 1
        else:
            break
    return n


def reconstruct_chain(c):
    out = []
    pred = 0
    for depth in range(len(c["cand"])):
        sc = c["score"][depth][pred]
        k = max(range(len(sc)), key=lambda i: sc[i])
        out.append(c["cand"][depth][k])
        pred = k
    return out


def build_tree(c, nodes):
    cand = c["cand"]
    score = c["score"]
    nd = len(cand)
    chosen = [{"token": c["anchor"], "parent": -1, "depth": 0, "value": 0.0}]
    h = []
    tie = 0
    lp0 = logsoftmax_row(score[0][0])
    for ci in range(len(cand[0])):
        heapq.heappush(h, (-lp0[ci], tie, 0, 1, ci))
        tie += 1
    while len(chosen) - 1 < nodes and h:
        negv, _, parent, depth, ci = heapq.heappop(h)
        value = -negv
        token = cand[depth - 1][ci]
        idx = len(chosen)
        chosen.append({"token": token, "parent": parent, "depth": depth, "value": value,
                       "ci": ci})
        if depth < min(MAX_DEPTH, nd) and len(chosen) - 1 < nodes:
            lp = logsoftmax_row(score[depth][ci])
            for cj in range(len(cand[depth])):
                heapq.heappush(h, (-(value + lp[cj]), tie, idx, depth + 1, cj))
                tie += 1
    return chosen


def tree_accept(c, chosen, T):
    children = defaultdict(list)
    for i, n in enumerate(chosen):
        if i == 0:
            continue
        children[(n["parent"], n["token"])].append(i)
    cur = 0
    depth = 0
    while depth < len(T) and depth < MAX_DEPTH:
        nxt = children.get((cur, T[depth]))
        if not nxt:
            break
        cur = nxt[0]
        depth += 1
    return depth


def analyze_prompt(name):
    path = LOGS / ("c111-b0-" + name) / "record.jsonl"
    cycles, load_stats = load_cycles(path)
    out = {"prompt": name, "cycles": len(cycles), "load": load_stats}
    if not cycles:
        return out

    # continuation T_i for each anchor: concat accepted[i:]
    suf = []
    acc = []
    for c in cycles:
        acc.extend(c["accepted"])
    # suffix starting index for each cycle
    starts = []
    p = 0
    for c in cycles:
        starts.append(p)
        p += len(c["accepted"])
    T_list = [acc[s:] for s in starts]
    out["generated_tokens"] = len(acc)

    recon_ok = sum(1 for c in cycles if reconstruct_chain(c) == c["draft"])
    out["reconstruct_chain_ok"] = recon_ok
    out["n_draft_hist"] = {str(k): sum(1 for c in cycles if c["n_draft"] == k)
                           for k in sorted(set(c["n_draft"] for c in cycles))}

    chain_acc = [chain_accept(c, T_list[i]) for i, c in enumerate(cycles)]
    actual_acc = [len(c["accepted"]) - 1 for c in cycles]
    out["chain_vs_actual_equal"] = sum(1 for a, b in zip(chain_acc, actual_acc) if a == b)
    out["actual_acc_sum"] = sum(actual_acc)
    out["chain_acc_sum"] = sum(chain_acc)
    out["chain_mean"] = 1.0 + sum(chain_acc) / len(cycles)
    out["actual_mean"] = 1.0 + sum(actual_acc) / len(cycles)
    out["chain_dist_exact"] = {str(k): sum(1 for a in actual_acc if a == k) for k in range(16)
                              if any(a == k for a in actual_acc)}

    def surv_of(accs):
        s = [0] * 16
        for a in accs:
            for d in range(1, a + 1):
                s[d] += 1
        return s[1:]

    out["chain_survival"] = surv_of(chain_acc)

    oracle_acc = []
    for i, c in enumerate(cycles):
        T = T_list[i]
        d = 0
        while d < min(MAX_DEPTH, len(T)) and T[d] in c["cand"][d]:
            d += 1
        oracle_acc.append(d)
    out["oracle_acc_sum"] = sum(oracle_acc)
    out["oracle_survival"] = surv_of(oracle_acc)
    out["oracle_mean"] = 1.0 + sum(oracle_acc) / len(cycles)
    out["oracle_dist_exact"] = {str(k): sum(1 for a in oracle_acc if a == k) for k in range(16)
                               if any(a == k for a in oracle_acc)}

    trees = {}
    for M in M_LIST:
        accs = [tree_accept(c, build_tree(c, M - 1), T_list[i]) for i, c in enumerate(cycles)]
        trees[str(M)] = {"mean": 1.0 + sum(accs) / len(cycles), "acc_sum": sum(accs),
                         "survival": surv_of(accs),
                         "dist_exact": {str(k): sum(1 for x in accs if x == k)
                                        for k in range(16) if any(x == k for x in accs)}}
    out["trees"] = trees

    # terminal truncation: T_i shorter than depth d (generation end)
    lens = [len(t) for t in T_list]
    out["continuation_len_hist"] = {str(k): sum(1 for x in lens if x == k)
                                    for k in sorted(set(lens))}
    out["censored_depth_counts"] = {str(d): sum(1 for x in lens if x < d) for d in range(1, 16)}

    # sequential screening replay: follow the tree from anchor 0; the next anchor must
    # be an anchor recorded in the greedy trace (otherwise no lattice is available).
    pos_to_idx = {c["pos0"]: i for i, c in enumerate(cycles)}
    for M in [34, 64]:
        cur = cycles[0]["pos0"]
        used = 0
        acc_total = 0
        missing = 0
        while cur in pos_to_idx and used < len(cycles):
            i = pos_to_idx[cur]
            a = tree_accept(cycles[i], build_tree(cycles[i], M - 1), T_list[i])
            acc_total += a
            used += 1
            cur = cur + 1 + a
            if cur not in pos_to_idx:
                missing = 1
                break
        out.setdefault("replay_screening", {})[str(M)] = {
            "cycles_used": used, "accepted_sum": acc_total,
            "stopped_by_missing_anchor": bool(missing),
            "replay_mean_if_full": (1.0 + acc_total / used) if used else None,
        }
    return out


def main():
    res = {"prompts": {}}
    for name in PROMPTS:
        try:
            res["prompts"][name] = analyze_prompt(name)
        except FileNotFoundError:
            print("missing", name)
    (LOGS / "b1-analysis.json").write_text(json.dumps(res, ensure_ascii=False, indent=2),
                                            encoding="utf-8")
    for name, r in res["prompts"].items():
        print(name, "cycles", r.get("cycles"), "chain", round(r.get("chain_mean", 0), 4),
              "oracle", round(r.get("oracle_mean", 0), 4),
              "tree", {k: round(v["mean"], 4) for k, v in r.get("trees", {}).items()})
    return 0


if __name__ == "__main__":
    sys.exit(main())
