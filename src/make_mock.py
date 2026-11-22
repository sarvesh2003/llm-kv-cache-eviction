"""Synthetic graded data with planted effects (owner: Kavinn).

Writes results/{model}/{run}/graded.jsonl in the graded-row schema (A8), so the
analysis pipeline can be checked before any real outputs exist (B4.2):

- residue effect: under E-EVI, an IDK under E-DKP turns wrong with probability
  --flip-aft (bridge after the evidence) or --flip-bef (bridge before it);
- gap effect: none (E-DKP copies E-DEL for 95% of questions and redraws the rest
  from the same label mix, so both have the same expected rates);
- control: every C condition is 96% correct, independently, so no effect.

With the defaults, stats.py should find the aft residue effect on wrong at about
+17 pts, bef at about +6, and their interaction at about +11.

    python -m src.make_mock                       # results/mock/main/graded.jsonl
    python -m src.make_mock --flip-aft 0 --flip-bef 0 --run null   # no planted effect
"""
import argparse
import json
import os

import numpy as np

MARGIN_MEAN = {"correct": 4.0, "idk": -3.0, "wrong": -1.0}
BASE_LABELS, BASE_P = ["idk", "wrong", "correct"], [0.70, 0.28, 0.02]       # label mix under E-DEL


def make_rows(n=500, flip_aft=0.25, flip_bef=0.08, seed=0, model="mock"):
    rng = np.random.default_rng(seed)
    flips = {"aft": flip_aft, "bef": flip_bef}
    rows = []
    for i in range(n):
        q = f"mock{i}"
        base = str(rng.choice(BASE_LABELS, p=BASE_P))
        for o in ("aft", "bef"):
            lab = {f"{o}-FULL": "correct", f"{o}-E-DEL": base}
            # gap = noise only: the 5% of E-DKP labels that differ are redrawn from the same mix,
            # so E-DKP and E-DEL have the same expected rates (a 50/50 idk/wrong redraw would
            # plant a small gap effect, since the mix is 70/28)
            lab[f"{o}-E-DKP"] = base if rng.random() < 0.95 else str(rng.choice(BASE_LABELS, p=BASE_P))
            dkp = lab[f"{o}-E-DKP"]
            lab[f"{o}-E-EVI"] = "wrong" if (dkp == "idk" and rng.random() < flips[o]) else dkp
            for m in ("DEL", "DKP", "EVI"):
                lab[f"{o}-C-{m}"] = "correct" if rng.random() < 0.96 else str(rng.choice(["idk", "wrong"]))
            for c, label in lab.items():
                parts = c.split("-")
                rows.append({"qid": q, "model": model, "cond": c, "order": o,
                             "target": None if parts[1] == "FULL" else parts[1],
                             "method": parts[-1], "pred": "x", "label": label, "in_analysis_set": True,
                             "margin": MARGIN_MEAN[label] + float(rng.normal(0, 1.5))})
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description="Write synthetic graded rows with planted effects.")
    ap.add_argument("--n", type=int, default=500, help="number of mock questions")
    ap.add_argument("--flip-aft", type=float, default=0.25, help="P(IDK -> wrong) under aft-E-EVI")
    ap.add_argument("--flip-bef", type=float, default=0.08, help="P(IDK -> wrong) under bef-E-EVI")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--model", default="mock")
    ap.add_argument("--run", default="main")
    ap.add_argument("--results", default="results")
    a = ap.parse_args(argv)

    rows = make_rows(a.n, a.flip_aft, a.flip_bef, a.seed, a.model)
    out_dir = os.path.join(a.results, a.model, a.run)
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "graded.jsonl")
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)
    print(f"wrote {len(rows)} rows ({a.n} questions x 14 conditions) to {path}")
    return path


if __name__ == "__main__":
    main()
