"""Report data artifacts: Table D1 (funnel), Table D2 (token lengths), qualitative examples
(owner: Prakash). B4.8.

python -m src.data_tables --model llama31-8b [--run main] [--tokenizer PATH]

Reads data/M/candidates_stats.json, candidates.jsonl, filter_log.csv, filtered.jsonl and, if
present, results/M/RUN/graded.jsonl. Writes results/M/data_tables.md and data_tables.tex.
Missing inputs are skipped, so it runs at any stage of the pipeline.
"""
import argparse
import collections
import csv
import json
import os
import statistics as st

from src.grade import normalize, read_jsonl

ROLES = ["E", "B", "DB", "C"]
FUNNEL_LABELS = [
    ("pool_2hop", "MuSiQue-Ans 2-hop items (dev + train sample)"),
    ("candidates", "Candidates (leak-free, length-matched layouts built)"),
    ("closed_book_fail", "Closed-book (whole question) not correct"),
    ("hop2_closed_book_fail", "Closed-book (hop-2 question) not correct"),
    ("full_aft_correct", "Full context correct (aft)"),
    ("full_bef_correct", "Full context correct (bef)"),
    ("regrade_excluded", "Still passing after the grader fix (pre-freeze regrade)"),
    ("final_capped", "Final filtered set (shuffled, cap 600)"),
    ("analysis_set", "Analysis set (engine FULL correct in both orders)"),
]


def msd(xs):
    return (st.mean(xs), st.stdev(xs) if len(xs) > 1 else 0.0) if xs else (float("nan"), 0.0)


def funnel(model, run):
    d = os.path.join("data", model)
    rows, drops = {}, {}
    p = os.path.join(d, "candidates_stats.json")
    if os.path.exists(p):
        s = json.load(open(p, encoding="utf-8"))
        rows["pool_2hop"] = s["pool_2hop"]
        rows["candidates"] = s["reasons"].get("ok", 0)
        drops = {k: v for k, v in s["reasons"].items() if k not in ("ok", "not_2hop")}
    p = os.path.join(d, "filter_log.csv")
    if os.path.exists(p):                      # sum the stages over top-up rounds (B4.5)
        log = list(csv.DictReader(open(p, encoding="utf-8")))
        last = max(int(r.get("round") or 1) for r in log)
        for r in log:
            if r["stage"] == "final_capped":
                if int(r.get("round") or 1) == last:
                    rows["final_capped"] = int(r["n_kept"])
            elif r["stage"] != "candidates":
                rows[r["stage"]] = rows.get(r["stage"], 0) + int(r["n_kept"])
    p = os.path.join("results", model, run, "graded.jsonl")
    if os.path.exists(p):
        rows["analysis_set"] = len({r["qid"] for r in read_jsonl(p) if r.get("in_analysis_set")})
    return [(label, rows[k]) for k, label in FUNNEL_LABELS if k in rows], drops


def lengths(model, tokenizer=None):
    p = os.path.join("data", model, "filtered.jsonl")
    if not os.path.exists(p):
        p = os.path.join("data", model, "candidates.jsonl")
    recs = read_jsonl(p)
    out = {r: msd([x["tok_len"][r] for x in recs]) for r in ROLES}
    out["10 paragraphs"] = msd([sum(x["tok_len"].values()) for x in recs])
    if tokenizer:
        from transformers import AutoTokenizer
        from src.prompts import assemble, tokenize_record
        tok = AutoTokenizer.from_pretrained(tokenizer)
        ctx = []
        for x in recs:
            T = tokenize_record(x, tok)
            ctx.append(len(assemble(T["prefix"], T["paras"], x["layouts"]["aft"])[0]) + len(T["suffix"]))
        out["whole prompt"] = msd(ctx)
    dB = collections.Counter(x["tok_len"]["B"] - x["tok_len"]["DB"] for x in recs)
    dE = collections.Counter(x["tok_len"]["E"] - x["tok_len"]["C"] for x in recs)
    return os.path.basename(p), len(recs), out, dict(sorted(dB.items())), dict(sorted(dE.items()))


def examples(model, run, k=2):
    p = os.path.join("results", model, run, "graded.jsonl")
    if not os.path.exists(p):
        return {}
    rows = [r for r in read_jsonl(p) if r.get("in_analysis_set")]
    data = {r["qid"]: r for r in read_jsonl(os.path.join("data", model, "filtered.jsonl"))} \
        if os.path.exists(os.path.join("data", model, "filtered.jsonl")) else {}

    def bridge_hit(r):
        b = data.get(r["qid"], {}).get("bridge_entity", "")
        return r.get("err_source") == "bridge_entity" or (b and normalize(b) in normalize(r["pred"]))

    picks = {
        "aft-E-EVI wrong, answer taken from the bridge":
            [r for r in rows if r["cond"] == "aft-E-EVI" and r["label"] == "wrong" and bridge_hit(r)],
        "aft-E-DEL \"I don't know\"": [r for r in rows if r["cond"] == "aft-E-DEL" and r["label"] == "idk"],
        "aft-E-EVI correct": [r for r in rows if r["cond"] == "aft-E-EVI" and r["label"] == "correct"],
    }
    out = {}
    for name, rs in picks.items():
        out[name] = (len(rs), [{"qid": r["qid"], "question": data.get(r["qid"], {}).get("question", ""),
                                "gold": data.get(r["qid"], {}).get("answer", ""),
                                "bridge": data.get(r["qid"], {}).get("bridge_entity", ""),
                                "pred": r["pred"], "margin": r.get("margin")} for r in rs[:k]])
    return out


def tex_escape(s):
    return str(s).replace("&", r"\&").replace("%", r"\%").replace("_", r"\_").replace("#", r"\#")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--run", default="main")
    ap.add_argument("--tokenizer", help="also measure whole-prompt length with this tokenizer")
    a = ap.parse_args(argv)

    fun, drops = funnel(a.model, a.run)
    src, n, L, dB, dE = lengths(a.model, a.tokenizer)
    ex = examples(a.model, a.run)

    md = [f"# Data tables: {a.model}", "", "## Table D1. Filtering funnel", "", "| Stage | N |", "|---|---:|"]
    md += [f"| {label} | {v:,} |" for label, v in fun]
    if drops:
        md += ["", "Candidate drop reasons: " + ", ".join(f"{k} {v}" for k, v in sorted(drops.items()))]
    md += ["", f"## Table D2. Token lengths ({src}, N = {n:,})", "", "| Segment | Mean | SD |", "|---|---:|---:|"]
    md += [f"| {k} | {m:.1f} | {s:.1f} |" for k, (m, s) in L.items()]
    md += ["", f"len(B) - len(DB): {dB}", f"len(E) - len(C): {dE}"]
    if ex:
        md += ["", "## Qualitative example candidates", ""]
        for name, (cnt, items) in ex.items():
            md.append(f"### {name} ({cnt} in the analysis set)")
            for it in items:
                md.append(f"- `{it['qid']}` Q: {it['question']} | gold: {it['gold']} | bridge: {it['bridge']} "
                          f"| pred: {it['pred']} | margin: {it['margin']}")
            md.append("")

    tex = [r"\begin{table}[t]", r"\centering\small", r"\begin{tabular}{lr}", r"\toprule", r"Stage & $N$ \\",
           r"\midrule"]
    tex += [f"{tex_escape(label)} & {v:,} \\\\" for label, v in fun]
    tex += [r"\bottomrule", r"\end{tabular}",
            rf"\caption{{Filtering funnel for {tex_escape(a.model)}.}}", r"\label{tab:funnel}", r"\end{table}", "",
            r"\begin{table}[t]", r"\centering\small", r"\begin{tabular}{lrr}", r"\toprule",
            r"Segment & Mean & SD \\", r"\midrule"]
    tex += [f"{tex_escape(k)} & {m:.1f} & {s:.1f} \\\\" for k, (m, s) in L.items()]
    tex += [r"\bottomrule", r"\end{tabular}",
            rf"\caption{{Token lengths ({tex_escape(a.model)} tokenizer, $N={n}$).}}", r"\label{tab:lengths}",
            r"\end{table}"]

    out_dir = os.path.join("results", a.model)
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "data_tables.md"), "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(md) + "\n")
    with open(os.path.join(out_dir, "data_tables.tex"), "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(tex) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
