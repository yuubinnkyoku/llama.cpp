"""c112 B1: offline acceptance analysis from the host B0 recordings (per combo).

Same method as c111 B1:
  T_i = concat(accepted[i:]) continuation; chain = greedy draft prefix match;
  tree = best-first conditional-softmax tree with node budget M-1 (root anchor),
  depth cap 15; oracle = top-16 candidate availability along the target path;
  mean = 1 + sum_d survival_d / cycles.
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
COMBOS = ["tq4_dq4", "tq4_dq8", "tq4_dbf16",
          "tq8_dq4", "tq8_dq8", "tq8_dbf16",
          "tf16_dq4", "tf16_dq8", "tf16_dbf16"]
M_LIST = [16, 34, 64]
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
        cycles.append({"seq": k[0], "pos0": k[1], "anchor": d["anchor"],
                       "cand": d["cand"], "score": d["score"], "draft": d["draft"],
                       "accepted": a["accepted"], "n_draft": a["n_draft"]})
    return cycles


def logsoftmax_row(scores):
    m = max(scores)
    s = sum(math.exp(x - m) for x in scores)
    lse = m + math.log(s)
    return [x - lse for x in scores]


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


def analyze_prompt(path):
    cycles = load_cycles(path)
    out = {"cycles": len(cycles)}
    if not cycles:
        return out
    acc = []
    for c in cycles:
        acc.extend(c["accepted"])
    starts = []
    p = 0
    for c in cycles:
        starts.append(p)
        p += len(c["accepted"])
    T_list = [acc[s:] for s in starts]
    out["generated_tokens"] = len(acc)

    chain_acc = []
    for i, c in enumerate(cycles):
        T = T_list[i]
        n = 0
        for j, t in enumerate(c["draft"]):
            if j < len(T) and T[j] == t:
                n += 1
            else:
                break
        chain_acc.append(n)
    actual_acc = [len(c["accepted"]) - 1 for c in cycles]
    out["reconstruct_chain_ok"] = sum(1 for c in cycles if reconstruct_chain(c) == c["draft"])
    out["chain_vs_actual_equal"] = sum(1 for a, b in zip(chain_acc, actual_acc) if a == b)
    out["actual_acc_sum"] = sum(actual_acc)
    out["chain_acc_sum"] = sum(chain_acc)
    out["chain_mean"] = 1.0 + sum(chain_acc) / len(cycles)
    out["actual_mean"] = 1.0 + sum(actual_acc) / len(cycles)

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

    trees = {}
    for M in M_LIST:
        accs = [tree_accept(c, build_tree(c, M - 1), T_list[i]) for i, c in enumerate(cycles)]
        trees[str(M)] = {"mean": 1.0 + sum(accs) / len(cycles), "acc_sum": sum(accs),
                         "survival": surv_of(accs)}
    out["trees"] = trees

    lens = [len(t) for t in T_list]
    out["censored_depth_counts"] = {str(d): sum(1 for x in lens if x < d) for d in range(1, 16)}
    return out


def main():
    res = {"combos": {}}
    for combo in COMBOS:
        cdir = LOGS / ("c112-b1-" + combo)
        if not cdir.is_dir():
            continue
        cs = {"prompts": {}}
        for prompt in PROMPTS:
            rp = cdir / prompt / "record.jsonl"
            if not rp.is_file():
                continue
            try:
                cs["prompts"][prompt] = analyze_prompt(rp)
            except Exception as e:
                cs["prompts"][prompt] = {"error": str(e)}
        tot = sum(x.get("cycles", 0) for x in cs["prompts"].values())
        if tot:
            cs["cycles"] = tot
            cs["chain_mean"] = 1.0 + sum(x.get("chain_acc_sum", 0) for x in cs["prompts"].values()) / tot
            cs["oracle_mean"] = 1.0 + sum(x.get("oracle_acc_sum", 0) for x in cs["prompts"].values()) / tot
            cs["trees"] = {}
            for m in M_LIST:
                s = sum(x.get("trees", {}).get(str(m), {}).get("acc_sum", 0)
                        for x in cs["prompts"].values())
                cs["trees"][str(m)] = {"acc_sum": s, "mean": 1.0 + s / tot}
        res["combos"][combo] = cs
        print(combo, "cycles", tot, "chain", round(cs.get("chain_mean", 0), 4),
              "oracle", round(cs.get("oracle_mean", 0), 4),
              "tree34", round(cs.get("trees", {}).get("34", {}).get("mean", 0), 4))
    (LOGS / "b1-analysis.json").write_text(json.dumps(res, ensure_ascii=False, indent=2),
                                            encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
