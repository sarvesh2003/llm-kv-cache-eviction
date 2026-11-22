"""Where do the wrong answers come from? (owner: Kavinn). B4.4; exploratory (not in A6).

    python -m src.error_analysis --model M --run R --data D [--all]

For every wrong row of results/{M}/{R}/graded.jsonl, looks for the prediction in the
question's record and keeps the first source that matches, in this order:

  bridge_entity   the prediction is the bridge entity, or part of it
  bridge_para     it appears in the bridge paragraph B
  evidence_text   it appears in E's text. E is not in the context under E-removal, so a
                  match under E-EVI is a residue signature; under E-DEL it can only be
                  coincidence, which makes E-DEL the baseline. Exploratory.
  distractor      it appears in another paragraph that is still in the context
  nowhere         none of these

Short predictions (<= 8 tokens) must appear as whole words; longer ones need 60% of their
tokens in the paragraph. D supplies the paragraphs: filtered.jsonl, or the candidates
file for local runs. The CSVs use the analysis set; --all ignores it (local tests only).

Writes, under results/{M}/{R}/:
  graded.jsonl                    err_source and err_flags on every wrong row (A8)
  stats/error_sources.csv         condition x source: count, share of wrong answers, 95% CI
  stats/bridge_shift.csv          share of wrong answers from the bridge, E-EVI vs E-DEL
                                  (total) and E-EVI vs E-DKP (residue), paired over questions
  stats/error_check_sample.csv    classified errors to hand-check (App B precision)
"""
import argparse
import collections
import csv
import os
from pathlib import Path

import numpy as np
import pandas as pd

from src.grade import normalize, read_jsonl, write_jsonl
from src.stats import B, ORDERS, SEED

SOURCES = ("bridge_entity", "bridge_para", "evidence_text", "distractor", "nowhere")
BRIDGE = ("bridge_entity", "bridge_para")
SPAN_MAX_TOKENS, OVERLAP = 8, 0.6


def _in(hay, needle):
    return f" {needle} " in f" {hay} "


def classify(row, rec):
    """Apply to wrong rows only. Returns (winning source, all match flags)."""
    p = normalize(row.get("pred", ""))
    toks = p.split()
    para = {r: normalize(v.get("title", "") + " " + v.get("text", "")) for r, v in rec["paragraphs"].items()}
    present = [r for r in rec["layouts"][row["order"]] if r != row.get("target")]
    bridge = normalize(rec.get("bridge_entity", ""))

    def hit(r):                                   # short answers: span match; long: token overlap
        if not toks or r not in para:
            return False
        if len(toks) <= SPAN_MAX_TOKENS:
            return _in(para[r], p)
        words = set(para[r].split())
        return sum(w in words for w in toks) / len(toks) >= OVERLAP

    flags = {
        "bridge_entity": bool(bridge) and bool(p) and (_in(p, bridge) or (len(p) >= 4 and _in(bridge, p))),
        "bridge_para": hit("B"),
        "evidence_text": hit("E"),                # E removed under EVI -> a residue signature
        "distractor": any(hit(r) for r in present if r not in ("B", "E")),
    }
    for k in SOURCES[:-1]:
        if flags[k]:
            return k, flags
    return "nowhere", flags


def annotate(rows, recs):
    """Add err_source / err_flags to wrong rows (and drop stale ones from the others)."""
    missing = sorted({r["qid"] for r in rows if r.get("label") == "wrong" and r["qid"] not in recs})
    if missing:
        raise SystemExit(f"{len(missing)} qids with wrong rows are not in the data file, e.g. {missing[:3]}")
    for r in rows:
        r.pop("err_source", None)
        r.pop("err_flags", None)
        if r.get("label") == "wrong":
            r["err_source"], r["err_flags"] = classify(r, recs[r["qid"]])
    return rows


def _frame(rows, all_questions):
    last = {}
    for r in rows:                                # reading rule (A8): last copy of (qid, cond)
        last[(r["qid"], r["cond"])] = r
    df = pd.DataFrame([{"qid": r["qid"], "cond": r["cond"], "wrong": r.get("label") == "wrong",
                        "source": r.get("err_source"), "in_set": r.get("in_analysis_set") is True}
                       for r in last.values()], columns=["qid", "cond", "wrong", "source", "in_set"])
    return df if all_questions else df[df["in_set"]]


def _ratio_ci(num, den, idx):
    """Percentile 95% CI of sum(num)/sum(den) over the resampled question indices idx."""
    with np.errstate(invalid="ignore", divide="ignore"):
        s = num[idx].sum(axis=1) / den[idx].sum(axis=1)
    s = s[~np.isnan(s)]
    if len(s) == 0:
        return float("nan"), float("nan")
    return float(np.percentile(s, 2.5)), float(np.percentile(s, 97.5))


def source_table(df, model, run):
    rng, rows = np.random.default_rng(SEED + 3), []
    conds = list(dict.fromkeys(df["cond"]))
    for c in conds:
        g = df[df["cond"] == c]
        w = g["wrong"].to_numpy(float)
        n, n_wrong = len(g), int(w.sum())
        idx = rng.integers(0, n, size=(B, n)) if n else None
        for s in SOURCES + ("bridge",):
            members = BRIDGE if s == "bridge" else (s,)
            y = (g["wrong"] & g["source"].isin(members)).to_numpy(float)
            lo, hi = _ratio_ci(y, w, idx) if n_wrong else (float("nan"), float("nan"))
            rows.append(dict(model=model, run=run, cond=c, source=s, n_questions=n, n_wrong=n_wrong,
                             count=int(y.sum()), share=y.sum() / n_wrong if n_wrong else float("nan"),
                             share_lo=lo, share_hi=hi, rate=y.sum() / n if n else float("nan")))
    return pd.DataFrame(rows, columns=["model", "run", "cond", "source", "n_questions", "n_wrong", "count",
                                       "share", "share_lo", "share_hi", "rate"])


def bridge_shift(df, model, run):
    """Share of wrong answers that come from the bridge: E-EVI minus E-DEL / E-DKP, per order."""
    rng, rows = np.random.default_rng(SEED + 4), []
    df = df.assign(br=df["wrong"] & df["source"].isin(BRIDGE))
    W = df.pivot(index="qid", columns="cond", values="wrong")
    S = df.pivot(index="qid", columns="cond", values="br")
    for o in ORDERS:
        for eff, other in (("total", "DEL"), ("residue", "DKP")):
            ca, cb = f"{o}-E-EVI", f"{o}-E-{other}"
            if ca not in W or cb not in W:
                continue
            q = W[[ca, cb]].dropna().index
            wa, wb = W.loc[q, ca].to_numpy(float), W.loc[q, cb].to_numpy(float)
            sa, sb = S.loc[q, ca].to_numpy(float), S.loc[q, cb].to_numpy(float)
            n = len(q)
            share_a = sa.sum() / wa.sum() if wa.sum() else float("nan")
            share_b = sb.sum() / wb.sum() if wb.sum() else float("nan")
            lo = hi = float("nan")
            if n and wa.sum() and wb.sum():
                idx = rng.integers(0, n, size=(B, n))
                with np.errstate(invalid="ignore", divide="ignore"):
                    d = sa[idx].sum(1) / wa[idx].sum(1) - sb[idx].sum(1) / wb[idx].sum(1)
                d = d[~np.isnan(d)]
                if len(d):
                    lo, hi = float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))
            rows.append(dict(model=model, run=run, order=o, effect=eff, cond_a=ca, cond_b=cb, n_questions=n,
                             n_wrong_a=int(wa.sum()), n_wrong_b=int(wb.sum()), share_a=share_a, share_b=share_b,
                             diff=share_a - share_b, ci_lo=lo, ci_hi=hi))
    return pd.DataFrame(rows, columns=["model", "run", "order", "effect", "cond_a", "cond_b", "n_questions",
                                       "n_wrong_a", "n_wrong_b", "share_a", "share_b", "diff", "ci_lo", "ci_hi"])


def check_sample(rows, recs, in_scope, k):
    """Up to k wrong rows to hand-check, E-removal conditions first, fixed seed."""
    wrong = [r for r in rows if r.get("err_source") and (r["qid"], r["cond"]) in in_scope]
    rng = np.random.default_rng(SEED + 5)
    order = rng.permutation(len(wrong))
    wrong = sorted((wrong[i] for i in order), key=lambda r: r.get("target") != "E")[:k]
    out = []
    for r in wrong:
        rec = recs[r["qid"]]
        out.append({"qid": r["qid"], "cond": r["cond"], "pred": r.get("pred", ""), "err_source": r["err_source"],
                    "flags": " ".join(f for f, v in r["err_flags"].items() if v) or "-",
                    "bridge_entity": rec.get("bridge_entity", ""), "answer": rec.get("answer", ""),
                    "human_source": "", "classifier_correct": ""})
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description="Classify the sources of wrong answers (B4.4).")
    ap.add_argument("--model", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--data", help="records with paragraphs (default data/M/filtered.jsonl)")
    ap.add_argument("--results", default="results")
    ap.add_argument("--all", action="store_true", help="ignore in_analysis_set (local tiny-model tests only)")
    ap.add_argument("--sample", type=int, default=30, help="rows in the hand-check sample")
    a = ap.parse_args(argv)

    data = a.data or os.path.join("data", a.model, "filtered.jsonl")
    run_dir = Path(a.results) / a.model / a.run
    recs = {r["qid"]: r for r in read_jsonl(data)}
    rows = annotate(read_jsonl(run_dir / "graded.jsonl"), recs)
    tmp = run_dir / "graded.jsonl.tmp"
    write_jsonl(tmp, rows)
    os.replace(tmp, run_dir / "graded.jsonl")

    df = _frame(rows, a.all)
    T, S = source_table(df, a.model, a.run), bridge_shift(df, a.model, a.run)
    stats_dir = run_dir / "stats"
    stats_dir.mkdir(parents=True, exist_ok=True)
    T.to_csv(stats_dir / "error_sources.csv", index=False, lineterminator="\n")      # LF on every OS
    S.to_csv(stats_dir / "bridge_shift.csv", index=False, lineterminator="\n")
    sample = check_sample(rows, recs, set(zip(df["qid"], df["cond"])), a.sample)
    with open(stats_dir / "error_check_sample.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["qid", "cond", "pred", "err_source", "flags", "bridge_entity",
                                          "answer", "human_source", "classifier_correct"], lineterminator="\n")
        w.writeheader()
        w.writerows(sample)

    n_wrong = sum(r.get("label") == "wrong" for r in rows)
    scope = "all questions" if a.all else "analysis set"
    print(f"{a.model}/{a.run}: classified {n_wrong} wrong rows; tables use the {scope} "
          f"({df['qid'].nunique()} questions)")
    counts = collections.Counter((r["cond"], r["err_source"]) for r in rows
                                 if r.get("err_source") and (r["qid"], r["cond"]) in set(zip(df["qid"], df["cond"])))
    conds = list(dict.fromkeys(df["cond"]))
    print(f"{'cond':<12}" + "".join(f"{s[:13]:>15}" for s in SOURCES))
    for c in conds:
        print(f"{c:<12}" + "".join(f"{counts[(c, s)]:>15}" for s in SOURCES))
    for p in ("error_sources.csv", "bridge_shift.csv", "error_check_sample.csv"):
        print(f"wrote {stats_dir / p}")


if __name__ == "__main__":
    main()
