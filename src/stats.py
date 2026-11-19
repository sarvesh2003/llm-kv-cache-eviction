"""Pre-registered statistics (owner: Kavinn): exact McNemar, Holm, paired bootstrap CIs.

Implements A6 on results/{model}/{run}/graded.jsonl:

- rates():       correct / IDK / wrong rate and mean margin per condition, with bootstrap CIs
- contrasts():   total (EVI - DEL), residue (EVI - DKP) and gap (DKP - DEL) for every
                 order x target; exact McNemar on the paired 0/1 outcomes; Holm within
                 each outcome's 12 contrasts
- interaction(): (EVI - DKP)aft - (EVI - DKP)bef for each target, paired bootstrap CI
- verdicts():    P1-P4 and Alt, mechanically, from the table in B4.3

    python -m src.stats --models M1 [M2] --run R [--all]

writes results/{M}/{R}/stats/{rates,contrasts,interaction}.{csv,tex}, and for --run main
also the shared results/verdicts.md and results/summary.md. --all ignores
in_analysis_set: use it only for local tiny-model tests.
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.stats.contingency_tables import mcnemar
from statsmodels.stats.multitest import multipletests

B, SEED = 10_000, 1234
ORDERS, TARGETS, OUTCOMES = ("aft", "bef"), ("E", "C"), ("wrong", "idk", "correct")
EFFECTS = (("total", "EVI", "DEL"), ("residue", "EVI", "DKP"), ("gap", "DKP", "DEL"))
CONDS = tuple(c for o in ORDERS for c in
              [f"{o}-FULL"] + [f"{o}-{t}-{m}" for t in TARGETS for m in ("DEL", "DKP", "EVI")])
KEEP = ("qid", "model", "cond", "order", "target", "method", "label", "margin", "in_analysis_set")
ALPHA = 0.05


# --------------------------------------------------------------------------- loading

def load(path, all_questions=False):
    """Graded rows, last copy of each (qid, cond); analysis set only unless all_questions."""
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                rows.append({k: r.get(k) for k in KEEP})
    df = pd.DataFrame(rows, columns=list(KEEP)).drop_duplicates(["qid", "cond"], keep="last")
    df["margin"] = pd.to_numeric(df["margin"], errors="coerce")
    if not all_questions:
        df = df[df["in_analysis_set"].eq(True)]
    return df.reset_index(drop=True)


# --------------------------------------------------------------------------- helpers

def _mean(x):
    return float(np.mean(x)) if len(x) else float("nan")


def boot(d, rng):
    """Percentile 95% CI of the mean of d over B resamples of questions."""
    d = np.asarray(d, float)
    if len(d) == 0:
        return float("nan"), float("nan")
    m = d[rng.integers(0, len(d), size=(B, len(d)))].mean(axis=1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def wide(df, outcome):
    """qid x cond table of the outcome: 0/1 for a label, the value itself for margin."""
    if outcome == "margin":
        return df.pivot(index="qid", columns="cond", values="margin")
    return df.assign(y=(df["label"] == outcome).astype(float)).pivot(index="qid", columns="cond", values="y")


def _paired(W, cols):
    """Columns of W for the questions that have all of them (paired analysis)."""
    sub = W.reindex(columns=list(cols)).dropna()
    return [sub[c].to_numpy(float) for c in cols]


# --------------------------------------------------------------------------- A6 analyses

def contrasts(df, model):
    rng, rows = np.random.default_rng(SEED), []
    for out in OUTCOMES + ("margin",):
        W = wide(df, out)
        for o in ORDERS:
            for t in TARGETS:
                for eff, a, b in EFFECTS:
                    ca, cb = f"{o}-{t}-{a}", f"{o}-{t}-{b}"
                    ya, yb = _paired(W, (ca, cb))
                    d = ya - yb
                    lo, hi = boot(d, rng)
                    r = dict(model=model, outcome=out, order=o, target=t, effect=eff,
                             cond_a=ca, cond_b=cb, mean_a=_mean(ya), mean_b=_mean(yb),
                             diff=_mean(d), ci_lo=lo, ci_hi=hi, n=len(d))
                    if out != "margin":
                        n10 = int(((ya == 1) & (yb == 0)).sum())
                        n01 = int(((ya == 0) & (yb == 1)).sum())
                        r.update(n10=n10, n01=n01,
                                 p=float(mcnemar([[0, n10], [n01, 0]], exact=True).pvalue))
                    rows.append(r)
    res = pd.DataFrame(rows)
    res["p_holm"] = np.nan
    for _, idx in res[res["p"].notna()].groupby("outcome").groups.items():   # 12 contrasts per outcome
        res.loc[idx, "p_holm"] = multipletests(res.loc[idx, "p"].to_numpy(float), method="holm")[1]
    return res


def interaction(df, model):
    rng, rows = np.random.default_rng(SEED + 1), []
    for out in OUTCOMES + ("margin",):
        W = wide(df, out)
        for t in TARGETS:
            ae, ak, be, bk = _paired(W, (f"aft-{t}-EVI", f"aft-{t}-DKP", f"bef-{t}-EVI", f"bef-{t}-DKP"))
            d = (ae - ak) - (be - bk)
            lo, hi = boot(d, rng)
            rows.append(dict(model=model, outcome=out, target=t, did=_mean(d), ci_lo=lo, ci_hi=hi, n=len(d)))
    return pd.DataFrame(rows)


def rates(df, model):
    rng, rows = np.random.default_rng(SEED + 2), []
    present = set(df["cond"])
    for c in [c for c in CONDS if c in present] + sorted(present - set(CONDS)):
        g = df[df["cond"] == c]
        r = dict(model=model, cond=c, n=len(g))
        for out in OUTCOMES:
            y = (g["label"] == out).to_numpy(float)
            r[out] = _mean(y)
            r[f"{out}_lo"], r[f"{out}_hi"] = boot(y, rng)
        mg = g["margin"].dropna().to_numpy(float)
        r["margin"] = _mean(mg)
        r["margin_lo"], r["margin_hi"] = boot(mg, rng)
        rows.append(r)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- verdicts

def fmt_p(p):
    if p != p:
        return "p_holm n/a"
    return "p_holm < .001" if p < 0.001 else f"p_holm = {p:.3f}"


def fmt_contrast(r):
    """'Δ = x.x pts [lo, hi], McNemar n10/n01, p_holm' (margin: nats, no test)."""
    if r["outcome"] == "margin":
        return f"Δ = {r['diff']:+.2f} nats [{r['ci_lo']:+.2f}, {r['ci_hi']:+.2f}]"
    return (f"Δ = {100 * r['diff']:+.1f} pts [{100 * r['ci_lo']:+.1f}, {100 * r['ci_hi']:+.1f}], "
            f"McNemar {int(r['n10'])}/{int(r['n01'])}, {fmt_p(r['p_holm'])}")


def fmt_did(r):
    if r["outcome"] == "margin":
        return f"DiD = {r['did']:+.2f} nats [{r['ci_lo']:+.2f}, {r['ci_hi']:+.2f}]"
    return f"DiD = {100 * r['did']:+.1f} pts [{100 * r['ci_lo']:+.1f}, {100 * r['ci_hi']:+.1f}]"


def _pick(T, **kw):
    sel = T
    for k, v in kw.items():
        sel = sel[sel[k] == v]
    return sel.iloc[0] if len(sel) else None


def _contains0(r):
    return bool(r["ci_lo"] <= 0 <= r["ci_hi"])


def verdicts(C, I):
    """B4.3 verdict table for one model: {id: (verdict, numbers)}."""
    v = {}
    w = _pick(C, outcome="wrong", order="aft", target="E", effect="total")
    i = _pick(C, outcome="idk", order="aft", target="E", effect="total")
    if w is None or i is None:
        v["P1"] = ("not testable", "aft-E total contrasts missing")
    else:
        up = bool(w["diff"] > 0 and w["p_holm"] < ALPHA)
        down = bool(i["diff"] < 0 and i["p_holm"] < ALPHA)
        v["P1"] = ("supported" if up and down else "partial" if up or down else "not supported",
                   f"wrong {fmt_contrast(w)}; IDK {fmt_contrast(i)}")

    res = _pick(C, outcome="wrong", order="aft", target="E", effect="residue")
    gap = _pick(C, outcome="wrong", order="aft", target="E", effect="gap")
    if res is None or gap is None:
        v["P2"] = ("not testable", "aft-E residue/gap contrasts missing")
    else:
        ok = bool(res["ci_lo"] > 0) and _contains0(gap)
        v["P2"] = ("supported" if ok else "not supported",
                   f"residue {fmt_contrast(res)}; gap {fmt_contrast(gap)}")

    x = _pick(I, outcome="wrong", target="E")
    if x is None:
        v["P3"] = ("not testable", "interaction missing")
    else:
        v["P3"] = ("supported" if x["ci_lo"] > 0 else "not supported", f"wrong, target E: {fmt_did(x)}")

    ctl = C[(C["target"] == "C") & C["outcome"].isin(OUTCOMES)]
    null = (ctl["ci_lo"] <= 0) & (ctl["ci_hi"] >= 0) & (ctl["p_holm"] >= ALPHA)
    bad = ctl[~null]
    note = f"{int(null.sum())}/{len(ctl)} control contrasts have a CI containing 0 and p_holm >= .05"
    if len(bad):
        note += "; exceptions: " + "; ".join(
            f"{r['order']} {r['effect']} {r['outcome']} {fmt_contrast(r)}" for _, r in bad.iterrows())
    v["P4"] = ("supported" if len(ctl) and bad.empty else "not supported", note)

    alt = C[(C["outcome"] == "correct") & (C["target"] == "E") & (C["effect"] == "total")]
    hit = bool(((alt["diff"] > 0) & (alt["p_holm"] < ALPHA)).any())
    v["Alt"] = ("supported" if hit else "not supported",
                "; ".join(f"{r['order']}: correct {fmt_contrast(r)}" for _, r in alt.iterrows()))
    return v


# --------------------------------------------------------------------------- reports

def _pct_ci(r, out):
    return f"{100 * r[out]:.1f} [{100 * r[f'{out}_lo']:.1f}, {100 * r[f'{out}_hi']:.1f}]"


def _md_table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return lines


def _n_lines(path):
    path = Path(path)
    if not path.exists():
        return None
    with open(path, encoding="utf-8") as f:
        return sum(1 for line in f if line.strip())


def _read_json(path):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def _compute_rows(model_dir):
    """GPU, questions, s/question and GPU hours per run folder (manifest.json + progress.csv)."""
    out = []
    for run_dir in sorted(p for p in Path(model_dir).iterdir() if p.is_dir()):
        man = _read_json(run_dir / "manifest.json")
        prog = run_dir / "progress.csv"
        if man is None or not prog.exists():
            continue
        with open(prog, encoding="utf-8", newline="") as f:
            secs = [float(r["seconds"]) for r in csv.DictReader(f) if r.get("seconds")]
        out.append([run_dir.name, man.get("gpu", "?"), len(secs),
                    f"{_mean(secs):.2f}" if secs else "n/a", f"{sum(secs) / 3600:.2f}"])
    return out


def _bugcheck_lines(model_dir):
    lines = []
    for name in ("bugcheck_strict.json", "bugcheck.json"):
        d = _read_json(Path(model_dir) / "bugcheck" / name)
        if d and isinstance(d.get("verdict"), dict):
            checks = ", ".join(f"{k} {'PASS' if ok else 'FAIL'}" for k, ok in d["verdict"].items())
            lines.append(f"- `{name}`: {checks}")
    return lines or ["- no bug-check results found"]


def write_reports(per_model, results, data_root, manual_path):
    results = Path(results)
    vd = ["# Verdicts", "",
          "Generated by `src/stats.py` from the pre-registered rules (A6). Do not edit by hand.", ""]
    sm = ["# Summary", "",
          "Generated by `src/stats.py`. Every number in the report is quoted from this file "
          "or from the stats CSVs. Do not edit by hand.", ""]
    for m, d in per_model.items():
        n_filtered = _n_lines(Path(data_root) / m / "filtered.jsonl")
        n_graded, n_analysed = d["full"]["qid"].nunique(), d["df"]["qid"].nunique()

        vd += [f"## {m} (N analysed = {n_analysed})", ""]
        vd += _md_table(["Prediction", "Verdict", "Numbers"],
                        [[k, s, num] for k, (s, num) in d["V"].items()])
        vd.append("")

        sm += [f"## {m}", "",
               f"- N filtered: {n_filtered if n_filtered is not None else 'n/a'}"
               f" · N graded: {n_graded} · N analysed: {n_analysed}", "",
               "### Outcome rates by condition (%, 95% bootstrap CI; margin in nats)", ""]
        sm += _md_table(["Condition", "n", "Correct", "IDK", "Wrong", "Margin"],
                        [[r["cond"], r["n"], _pct_ci(r, "correct"), _pct_ci(r, "idk"),
                          _pct_ci(r, "wrong"),
                          f"{r['margin']:+.2f} [{r['margin_lo']:+.2f}, {r['margin_hi']:+.2f}]"]
                         for _, r in d["R"].iterrows()])
        sm += ["", "### Contrasts (Δ = A − B; Holm within each outcome's 12 contrasts)", ""]
        rows = []
        for o in ORDERS:
            for t in TARGETS:
                for eff, a, b in EFFECTS:
                    cells = [f"{o}-{t}", f"{eff} ({a} − {b})"]
                    for out in OUTCOMES + ("margin",):
                        r = _pick(d["C"], outcome=out, order=o, target=t, effect=eff)
                        cells.append(fmt_contrast(r) if r is not None else "n/a")
                    rows.append(cells)
        sm += _md_table(["Order-target", "Effect", "Wrong", "IDK", "Correct", "Margin"], rows)
        sm += ["", "### Order interaction: (EVI − DKP)aft − (EVI − DKP)bef", ""]
        sm += _md_table(["Target", "Outcome", "Estimate"],
                        [[r["target"], r["outcome"], fmt_did(r)] for _, r in d["I"].iterrows()])
        sm += ["", "### Verdicts", ""]
        sm += _md_table(["Prediction", "Verdict", "Numbers"],
                        [[k, s, num] for k, (s, num) in d["V"].items()])
        sm += ["", "### Bug checks", ""] + _bugcheck_lines(results / m)
        comp = _compute_rows(results / m)
        sm += ["", "### Compute (from each run's manifest.json and progress.csv)", ""]
        sm += _md_table(["Run", "GPU", "Questions", "s / question", "GPU hours"], comp) if comp \
            else ["- no run manifests found"]
        sm.append("")

    agree = _read_json(manual_path)
    sm += ["## Manual check", ""]
    if isinstance(agree, dict):
        sm += [f"- {k}: {v}" for k, v in agree.items() if not isinstance(v, (dict, list))]
    else:
        sm.append(f"- not available yet (`{manual_path}`)")
    sm.append("")

    (results / "verdicts.md").write_text("\n".join(vd), encoding="utf-8")
    (results / "summary.md").write_text("\n".join(sm), encoding="utf-8")
    return results / "verdicts.md", results / "summary.md"


def save_tables(stats_dir, tables):
    stats_dir.mkdir(parents=True, exist_ok=True)
    for name, t in tables.items():
        t.to_csv(stats_dir / f"{name}.csv", index=False)
        (stats_dir / f"{name}.tex").write_text(
            t.to_latex(index=False, float_format="%.3f", escape=True, na_rep=""), encoding="utf-8")


# --------------------------------------------------------------------------- CLI

def main(argv=None):
    ap = argparse.ArgumentParser(description="Pre-registered statistics (A6).")
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--all", action="store_true",
                    help="ignore in_analysis_set (local tiny-model tests only)")
    ap.add_argument("--results", default="results")
    ap.add_argument("--data", default="data", help="folder holding {model}/filtered.jsonl (for N filtered)")
    ap.add_argument("--manual", default="manual_check/agreement.json")
    a = ap.parse_args(argv)

    per_model = {}
    for m in a.models:
        run_dir = Path(a.results) / m / a.run
        full = load(run_dir / "graded.jsonl", all_questions=True)
        df = full if a.all else full[full["in_analysis_set"].eq(True)].reset_index(drop=True)
        if df.empty:
            sys.exit(f"{m}/{a.run}: no rows in the analysis set (use --all for local tiny-model tests)")
        R, C, I = rates(df, m), contrasts(df, m), interaction(df, m)
        save_tables(run_dir / "stats", {"rates": R, "contrasts": C, "interaction": I})
        V = verdicts(C, I)
        per_model[m] = dict(full=full, df=df, R=R, C=C, I=I, V=V)
        print(f"{m}/{a.run}: {df['qid'].nunique()} questions -> {run_dir / 'stats'}")
        for k, (s, _) in V.items():
            print(f"  {k:<4} {s}")

    if a.run == "main":
        for p in write_reports(per_model, a.results, a.data, a.manual):
            print(f"wrote {p}")
    return per_model


if __name__ == "__main__":
    main()
