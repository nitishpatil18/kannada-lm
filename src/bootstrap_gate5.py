"""Paired bootstrap for the gate 5 forward/test result (IndicXNLI, 5010 examples).

Reads the per-example predictions of the two final runs, computes accuracy,
the paired accuracy difference (adapted minus original) with 95% percentile
CIs, and the token reduction. Appends one record to results/runs.jsonl.
The CI is reported only; it is not part of the gate 5 decision.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

SEED = 20261222
N_BOOT = 2000
ORIG = Path("runs/final_orig_perexample.json")
ADAP = Path("runs/final_adapted_perexample.json")
LOG = Path("results/runs.jsonl")
DRY = "--dry" in sys.argv


def ci(x):
    lo, hi = np.percentile(x, [2.5, 97.5])
    return [round(float(lo), 4), round(float(hi), 4)]


o = json.load(open(ORIG))["test"]
a = json.load(open(ADAP))["test"]
gold = np.array(o["gold"])
assert gold.tolist() == a["gold"], "gold labels differ between the two files"
n = len(gold)
oc = (np.array(o["pred"]) == gold).astype(float)
ac = (np.array(a["pred"]) == gold).astype(float)
ot = np.array(o["ntoks"], dtype=float)
at = np.array(a["ntoks"], dtype=float)

# premise groups: consecutive triples, each holding all three labels once
g3 = gold.reshape(-1, 3) if n % 3 == 0 else None
grouped = bool(g3 is not None and all(sorted(r) == [0, 1, 2] for r in g3.tolist()))

rng = np.random.default_rng(SEED)
idx = rng.integers(0, n, size=(N_BOOT, n))
d_ex = (ac[idx] - oc[idx]).mean(1)
o_ex = oc[idx].mean(1)
a_ex = ac[idx].mean(1)

rec = {
    "n": n,
    "orig_acc": round(float(oc.mean()), 4),
    "adapted_acc": round(float(ac.mean()), 4),
    "diff": round(float(ac.mean() - oc.mean()), 4),
    "diff_ci95_example": ci(d_ex),
    "orig_ci95_example": ci(o_ex),
    "adapted_ci95_example": ci(a_ex),
    "adapted_right_orig_wrong": int(((ac == 1) & (oc == 0)).sum()),
    "orig_right_adapted_wrong": int(((ac == 0) & (oc == 1)).sum()),
    "token_ratio": round(float(ot.mean() / at.mean()), 4),
    "n_boot": N_BOOT,
    "seed": SEED,
    "triples_all_three_labels": grouped,
}
if grouped:
    k = n // 3
    gi = rng.integers(0, k, size=(N_BOOT, k))
    dg = (ac - oc).reshape(k, 3).mean(1)
    rec["diff_ci95_premise_cluster"] = ci(dg[gi].mean(1))
    rt = (ot.reshape(k, 3).mean(1), at.reshape(k, 3).mean(1))
    rec["token_ratio_ci95_premise_cluster"] = ci(rt[0][gi].mean(1) / rt[1][gi].mean(1))

print(json.dumps(rec, indent=1))
if DRY:
    sys.exit(0)

last = json.loads(LOG.read_text().strip().splitlines()[-1])
key = next(k for k in ("type", "kind", "record", "event") if k in last)
row = {key: "gate5_xnli_bootstrap"}
for tk in ("ts", "time", "timestamp"):
    if tk in last:
        row[tk] = time.strftime("%Y-%m-%dT%H:%M:%S")
        break
row.update(rec)
with open(LOG, "a") as f:
    f.write(json.dumps(row) + "\n")
print("logged with key", key)
