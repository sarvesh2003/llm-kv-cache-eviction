"""Blinded manual-check sheets and agreement (owner: Prakash). B4.7 / A5.

  make:   python -m src.manual_sheet make --run main [--n llama31-8b=100 qwen25-7b=50] [--all]
  agree:  python -m src.manual_sheet agree

`make` samples items (seed 1234), stratified a third per automatic label and spread
round-robin across conditions, shuffles them together, and writes:
  manual_check/sheet_{rater}.csv   item_id, question, gold_aliases, prediction, label (blank)
  manual_check/key.csv             item_id -> model, qid, cond, auto_label   (do not open before grading)
Pairs: items 1-50 Prakash+Sarvesh, 51-100 Prakash+Kavinn, 101-150 Sarvesh+Kavinn.

`agree` reads the filled sheets. Disagreements go to manual_check/adjudicate.csv for the third
member; once its `label` column is filled, rerun `agree` to write manual_check/agreement.json
(human-human Cohen's kappa, consensus-vs-grader agreement, confusion matrix).
"""
import argparse
import collections
import csv
import json
import os
import random

from src.grade import CONDS, LABELS, dedupe, read_jsonl

OUT = "manual_check"
RATERS = ["prakash", "sarvesh", "kavinn"]
SEED = 1234


def pairs_for(n_items):
    """Split items into three equal blocks, each labelled by one pair of raters."""
    k = n_items // 3
    blocks = [(0, k), (k, 2 * k), (2 * k, n_items)]
    pairs = [("prakash", "sarvesh"), ("prakash", "kavinn"), ("sarvesh", "kavinn")]
    return {i: pair for (s, e), pair in zip(blocks, pairs) for i in range(s + 1, e + 1)}


def stratified(rows, n, rng):
    """n rows: a third per auto label, round-robin across conditions within each label."""
    by_label = {l: collections.defaultdict(list) for l in LABELS}
    for r in rows:
        by_label[r["label"]][r["cond"]].append(r)
    for l in LABELS:
        for c in by_label[l]:
            rng.shuffle(by_label[l][c])
    quota = {l: n // 3 + (1 if i < n % 3 else 0) for i, l in enumerate(LABELS)}
    picked = []

    def draw(label, want):
        out, conds = [], [c for c in CONDS if by_label[label].get(c)] + \
            sorted(c for c in by_label[label] if c not in CONDS and by_label[label][c])
        while len(out) < want and any(by_label[label][c] for c in conds):
            for c in conds:
                if by_label[label][c] and len(out) < want:
                    out.append(by_label[label][c].pop())
        return out

    for l in LABELS:
        picked += draw(l, quota[l])
    short = n - len(picked)                    # a label ran out: top up from the others
    for l in LABELS:
        if short <= 0:
            break
        extra = draw(l, short)
        picked += extra
        short -= len(extra)
    return picked


def cmd_make(a):
    rng = random.Random(SEED)
    items = []
    data_override = dict(s.split("=", 1) for s in (a.data or []))
    for spec in a.n:
        model, n = spec.split("=")
        path = os.path.join(a.results, model, a.run, "graded.jsonl")
        rows = dedupe(read_jsonl(path))
        if not a.all:
            rows = [r for r in rows if r.get("in_analysis_set")]
        dpath = data_override.get(model, os.path.join("data", model, "filtered.jsonl"))
        if not os.path.exists(dpath):
            raise SystemExit(f"{model}: no data file {dpath} for questions and aliases; pass --data {model}=PATH")
        data = {r["qid"]: r for r in read_jsonl(dpath)}
        got = stratified(rows, int(n), rng)
        if len(got) < int(n):
            print(f"WARNING: {model}: only {len(got)} rows available for {n}")
        missing = sorted({r["qid"] for r in got if r["qid"] not in data})
        if missing:
            raise SystemExit(f"{model}: {len(missing)} sampled qids not in {dpath}, e.g. {missing[:3]}")
        for r in got:
            d = data[r["qid"]]
            items.append({"model": model, "qid": r["qid"], "cond": r["cond"], "auto_label": r["label"],
                          "question": d["question"],
                          "gold_aliases": " | ".join(dict.fromkeys([d["answer"]] + list(d.get("aliases", [])))),
                          "prediction": r.get("pred", "")})
    rng.shuffle(items)
    for i, it in enumerate(items, 1):
        it["item_id"] = i
    pairs = pairs_for(len(items))

    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "key.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["item_id", "model", "qid", "cond", "auto_label", "raters"])
        w.writeheader()
        for it in items:
            w.writerow({k: it[k] for k in ["item_id", "model", "qid", "cond", "auto_label"]}
                       | {"raters": "+".join(pairs[it["item_id"]])})
    for rater in RATERS:
        mine = [it for it in items if rater in pairs[it["item_id"]]]
        with open(os.path.join(OUT, f"sheet_{rater}.csv"), "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=["item_id", "question", "gold_aliases", "prediction", "label"])
            w.writeheader()
            for it in mine:
                w.writerow({k: it[k] for k in ["item_id", "question", "gold_aliases", "prediction"]}
                           | {"label": ""})
        print(f"sheet_{rater}.csv: {len(mine)} items")
    print("labels: correct / idk / wrong. correct = names the gold entity (alias or obvious variant); "
          "idk = declines; wrong = anything else, including hedged wrong guesses.")


def kappa(a, b):
    n = len(a)
    if n == 0:
        return None
    po = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = collections.Counter(a), collections.Counter(b)
    pe = sum(ca[l] * cb[l] for l in LABELS) / n**2
    return 1.0 if pe == 1 else (po - pe) / (1 - pe)


def read_sheet(path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        return {int(r["item_id"]): r["label"].strip().lower() for r in csv.DictReader(f)}


def cmd_agree(a):
    with open(os.path.join(OUT, "key.csv"), newline="", encoding="utf-8") as f:
        key = {int(r["item_id"]): r for r in csv.DictReader(f)}
    sheets = {r: read_sheet(os.path.join(OUT, f"sheet_{r}.csv")) for r in RATERS}
    bad = [(r, i, l) for r, s in sheets.items() for i, l in s.items() if l not in LABELS]
    if bad:
        raise SystemExit(f"{len(bad)} missing or invalid labels, e.g. {bad[:5]}")

    h1, h2, consensus, disagree = [], [], {}, []
    for i, k in key.items():
        r1, r2 = k["raters"].split("+")
        l1, l2 = sheets[r1][i], sheets[r2][i]
        h1.append(l1)
        h2.append(l2)
        if l1 == l2:
            consensus[i] = l1
        else:
            third = next(r for r in RATERS if r not in (r1, r2))
            disagree.append({"item_id": i, "third_rater": third, r1: l1, r2: l2})

    adj_path = os.path.join(OUT, "adjudicate.csv")
    if disagree:
        adj = read_sheet(adj_path) if os.path.exists(adj_path) else {}
        todo = [d for d in disagree if adj.get(d["item_id"]) not in LABELS]
        if todo:
            with open(adj_path, "w", newline="", encoding="utf-8-sig") as f:
                w = csv.DictWriter(f, fieldnames=["item_id", "third_rater", "label"])
                w.writeheader()
                for d in disagree:
                    w.writerow({"item_id": d["item_id"], "third_rater": d["third_rater"],
                                "label": adj.get(d["item_id"], "")})
            print(f"{len(todo)} disagreements need the third rater: fill {adj_path}, then rerun agree")
            print(f"human-human kappa so far: {kappa(h1, h2):.3f}")
            return
        consensus.update({d["item_id"]: adj[d["item_id"]] for d in disagree})

    auto = {i: k["auto_label"] for i, k in key.items()}
    agree_n = sum(consensus[i] == auto[i] for i in key)
    conf = {h: {g: sum(1 for i in key if consensus[i] == h and auto[i] == g) for g in LABELS}
            for h in LABELS}
    per_model = {}
    for m in sorted({k["model"] for k in key.values()}):
        ids = [i for i, k in key.items() if k["model"] == m]
        per_model[m] = {"n": len(ids), "agreement": sum(consensus[i] == auto[i] for i in ids) / len(ids)}
    res = {"n_items": len(key), "kappa_human_human": kappa(h1, h2),
           "raw_agreement_human_human": sum(x == y for x, y in zip(h1, h2)) / len(h1),
           "n_adjudicated": len(disagree),
           "agreement_consensus_vs_grader": agree_n / len(key),
           "per_model": per_model,
           "confusion_consensus_rows_grader_cols": conf}
    with open(os.path.join(OUT, "agreement.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    print(json.dumps(res, indent=2))
    if res["agreement_consensus_vs_grader"] < 0.90:
        print("BELOW 90%: fix ABSTAIN / alias rules in grade.py, regrade both models, tell Kavinn.")


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("make")
    m.add_argument("--run", default="main")
    m.add_argument("--n", nargs="+", default=["llama31-8b=100", "qwen25-7b=50"])
    m.add_argument("--all", action="store_true", help="sample outside the analysis set (tiny-model tests)")
    m.add_argument("--results", default="results")
    m.add_argument("--data", nargs="+", help="MODEL=PATH data files (default data/MODEL/filtered.jsonl)")
    sub.add_parser("agree")
    a = ap.parse_args(argv)
    cmd_make(a) if a.cmd == "make" else cmd_agree(a)


if __name__ == "__main__":
    main()
