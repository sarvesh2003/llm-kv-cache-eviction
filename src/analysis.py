import argparse, json, os
import numpy as np, pandas as pd, torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from src.surgery import CONDITIONS

COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600"]
METHOD_COLOR = dict(zip(("FULL", "DEL", "DKP", "EVI"), COLORS))
KEY_COLOR = dict(zip(("k_next", "v_next", "k_rest", "v_rest"), COLORS))
N_BOOT, SEED = 10000, 1234
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6})


def boot(x):
    x = np.asarray(x, float)
    n = len(x)
    w = np.random.default_rng(SEED).multinomial(n, np.full(n, 1 / n), size=N_BOOT)
    m = w @ x / n
    return x.mean(0), np.percentile(m, 2.5, 0), np.percentile(m, 97.5, 0)


def last_rows(path):
    rows = {}
    for line in open(path):
        if line.strip():
            d = json.loads(line)
            rows[(d["qid"], d["cond"])] = d
    return rows


def analysis_qids(run_dir, raw, use_all):
    if use_all:
        return sorted({q for q, _ in raw})
    graded = last_rows(f"{run_dir}/graded.jsonl")
    return sorted({q for (q, _), d in graded.items() if d["in_analysis_set"]})


def save(fig, fig_dir, name):
    os.makedirs(fig_dir, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(f"{fig_dir}/{name}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)


def fig1(fig_dir):
    rows = [("DEL", "deleted, re-indexed: no gap, no residue", [0, 1, 2, None, None, None, 3, 4, 5], 6, False),
            ("DKP", "deleted, positions kept: gap, no residue", [0, 1, 2, None, None, None, 6, 7, 8], 9, False),
            ("EVI", "evicted from the cache: gap and residue", [0, 1, 2, None, None, None, 6, 7, 8], 9, True)]
    roles = ["ctx"] * 3 + ["E"] * 3 + ["B"] * 3
    fig, ax = plt.subplots(figsize=(7.2, 2.6))
    for y, (m, desc, pos, q, residue) in enumerate(rows[::-1]):
        ax.text(-0.3, y + 0.4, m, ha="right", va="center", fontweight="bold")
        ax.text(11.6, y + 0.4, desc, ha="left", va="center", color="#555555")
        for x, (p, role) in enumerate(zip(pos, roles)):
            if p is None:
                ax.add_patch(Rectangle((x + 0.05, y + 0.05), 0.9, 0.7, fill=False, ls=":", ec="#9c9c9c"))
                ax.text(x + 0.5, y + 0.4, "E", ha="center", va="center", color="#9c9c9c")
                continue
            face = METHOD_COLOR["EVI"] if residue and role == "B" else "#f2f2f2"
            ax.add_patch(Rectangle((x + 0.05, y + 0.05), 0.9, 0.7, fc=face, ec="#555555", lw=0.8,
                                   alpha=0.55 if face != "#f2f2f2" else 1))
            ax.text(x + 0.5, y + 0.4, str(p), ha="center", va="center")
        ax.add_patch(Rectangle((9.6, y + 0.05), 1.6, 0.7, fc="white", ec="#257de0", lw=1.2))
        ax.text(10.4, y + 0.4, f"Q@{q}", ha="center", va="center")
    for x, lab in ((1.5, "context"), (4.5, "evidence E"), (7.5, "bridge B")):
        ax.text(x, 3.05, lab, ha="center", va="bottom", color="#555555")
    ax.text(10.4, 3.05, "question", ha="center", va="bottom", color="#555555")
    ax.set_xlim(-1.2, 17.5)
    ax.set_ylim(-0.2, 3.4)
    ax.axis("off")
    ax.set_title("Numbers are RoPE positions; shaded slots were encoded while E was visible (residue)",
                 fontsize=8, color="#555555", loc="left")
    save(fig, fig_dir, "fig1_methods")


def margins(raw, qids):
    out = []
    for c in CONDITIONS:
        rs = [raw[(q, c)] for q in qids if (q, c) in raw]
        m, lo, hi = boot([r["margin"] for r in rs])
        am, alo, ahi = boot([r["lp_alias_best"] - r["lp_idk"] for r in rs])
        out.append({"cond": c, "n": len(rs), "margin": m, "lo": lo, "hi": hi,
                    "alias_margin": am, "alias_lo": alo, "alias_hi": ahi})
    return pd.DataFrame(out)


def fig4(tables, fig_dir):
    fig, axes = plt.subplots(1, len(tables), figsize=(4.2 * len(tables), 3.2), squeeze=False)
    for ax, (model, df) in zip(axes[0], tables.items()):
        for x, r in enumerate(df.itertuples()):
            method = r.cond.split("-")[-1]
            ax.errorbar(x, r.margin, yerr=[[r.margin - r.lo], [r.hi - r.margin]], fmt="o", ms=5,
                        color=METHOD_COLOR[method], ecolor=METHOD_COLOR[method], elinewidth=2, capsize=0)
        ax.axhline(0, color="#9c9c9c", lw=0.8)
        ax.set_xticks(range(len(df)), df["cond"], rotation=70, fontsize=7)
        ax.set_title(f"{model} (n={df['n'].max()})", loc="left")
        ax.set_ylabel("margin: log p(gold) - log p(IDK)")
    handles = [plt.Line2D([], [], marker="o", ls="", color=c, label=m) for m, c in METHOD_COLOR.items()]
    axes[0, -1].legend(handles=handles, frameon=False, fontsize=7, loc="upper left", bbox_to_anchor=(1.01, 1))
    save(fig, fig_dir, "fig4_margins")


def residue_frames(diag, qids):
    long, per_row = [], []
    for q in qids:
        for c in CONDITIONS:
            d = diag.get((q, c))
            if not d or not d.get("residue"):
                continue
            order, target, _ = c.split("-")
            res = d["residue"]
            for key in ("k_next", "v_next", "k_rest", "v_rest", "pre_rel"):
                for layer, val in enumerate(res[key]):
                    long.append({"qid": q, "order": order, "target": target, "key": key,
                                 "layer": layer, "value": val, "next_role": res["next_role"]})
            per_row.append({"qid": q, "cond": c, "pre_rel_max": max(res["pre_rel"]),
                            "pre_maxdiff": res["pre_maxdiff"],
                            "k_next_mean": float(np.mean(res["k_next"]))})
    return pd.DataFrame(long), pd.DataFrame(per_row)


def residue_table(long):
    out = []
    for (order, target, key), g in long.groupby(["order", "target", "key"]):
        per_q = g.groupby("qid")["value"].mean()
        m, lo, hi = boot(per_q.values)
        out.append({"order": order, "target": target, "key": key, "n": len(per_q),
                    "mean_over_layers": m, "lo": lo, "hi": hi})
    return pd.DataFrame(out)


def fig6(longs, fig_dir):
    fig, axes = plt.subplots(1, len(longs), figsize=(4.2 * len(longs), 3.2), squeeze=False)
    for ax, (model, long) in zip(axes[0], longs.items()):
        e = long[long["target"] == "E"]
        for order, ls in (("aft", "-"), ("bef", "--")):
            for key in ("k_next", "v_next", "k_rest", "v_rest", "pre_rel"):
                wide = e[(e["order"] == order) & (e["key"] == key)].pivot(index="qid", columns="layer",
                                                                          values="value")
                if wide.empty:
                    continue
                m, lo, hi = boot(wide.values)
                color = KEY_COLOR.get(key, "#9c9c9c")
                lw = 0.8 if key == "pre_rel" else 2
                ax.plot(wide.columns, m, ls=ls, color=color, lw=lw)
                ax.fill_between(wide.columns, lo, hi, color=color, alpha=0.15, lw=0)
        ax.set_title(f"{model}: EVI vs DKP, target E", loc="left")
        ax.set_xlabel("layer")
        ax.set_ylabel("relative L2 difference")
    handles = [plt.Line2D([], [], color=c, lw=2, label=k) for k, c in KEY_COLOR.items()]
    handles += [plt.Line2D([], [], color="#9c9c9c", lw=0.8, label="pre_rel (noise floor)"),
                plt.Line2D([], [], color="#555555", ls="-", label="aft"),
                plt.Line2D([], [], color="#555555", ls="--", label="bef")]
    axes[0, -1].legend(handles=handles, frameon=False, fontsize=7, loc="upper left", bbox_to_anchor=(1.01, 1))
    save(fig, fig_dir, "fig6_residue_by_layer")


def attention_tables(diag, qids):
    groups = ("E", "B", "DB", "C", "F", "prefix", "question")
    per = []
    for q in qids:
        for c in CONDITIONS:
            d = diag.get((q, c))
            if not d or not d.get("attn_mass"):
                continue
            am = d["attn_mass"]
            top = slice(len(am["prefix"]) // 2, None)
            row = {"qid": q, "cond": c}
            for g in groups:
                keys = [k for k in am if k.startswith("F")] if g == "F" else [g]
                row[g] = float(sum(np.mean(am[k][top]) for k in keys)) if all(k in am for k in keys) else np.nan
            per.append(row)
    per = pd.DataFrame(per)
    table = []
    for c in CONDITIONS:
        g = per[per["cond"] == c]
        row = {"cond": c, "n": len(g)}
        for k in groups:
            vals = g[k].dropna().values
            row[k] = boot(vals)[0] if len(vals) else np.nan
        table.append(row)
    diffs = []
    for o in ("aft", "bef"):
        for t in ("E", "C"):
            a = per[per["cond"] == f"{o}-{t}-EVI"].set_index("qid")["B"]
            b = per[per["cond"] == f"{o}-{t}-DEL"].set_index("qid")["B"]
            d = (a - b).dropna()
            m, lo, hi = boot(d.values)
            diffs.append({"order": o, "target": t, "n": len(d), "evi_minus_del_B": m, "lo": lo, "hi": hi})
    return pd.DataFrame(table), pd.DataFrame(diffs)


def representation_table(run_dir, qids):
    pairs = [(f"{o}-{t}-{m}", f"{o}-FULL") for o in ("aft", "bef") for t in ("E", "C")
             for m in ("DEL", "DKP", "EVI")]
    pairs += [(f"{o}-{t}-EVI", f"{o}-{t}-DEL") for o in ("aft", "bef") for t in ("E", "C")]
    sims = {p: [] for p in pairs}
    for q in qids:
        h = torch.load(f"{run_dir}/tensors/{q}.pt")
        for a, b in pairs:
            sims[(a, b)].append(torch.nn.functional.cosine_similarity(h[a].float(), h[b].float(), dim=-1).numpy())
    out = []
    for (a, b), v in sims.items():
        m, lo, hi = boot(np.stack(v))
        for depth in range(len(m)):
            out.append({"pair": f"{a} vs {b}", "depth": depth, "n": len(v),
                        "cos": m[depth], "lo": lo[depth], "hi": hi[depth]})
    return pd.DataFrame(out)


def bridge_pull(raw, qids):
    d = [raw[(q, "aft-E-EVI")]["lp_bridge"] - raw[(q, "aft-E-DEL")]["lp_bridge"]
         for q in qids if raw[(q, "aft-E-EVI")]["lp_bridge"] is not None]
    m, lo, hi = boot(d)
    return pd.DataFrame([{"contrast": "aft-E: lp_bridge EVI - DEL", "n": len(d), "mean": m, "lo": lo, "hi": hi}])


def bugcheck_table(models, run):
    out = []
    for model in models:
        for tag, suite in (("_strict", "strict fp32+eager"), ("_strict_float64", "strict fp64+eager"), ("", "bf16")):
            path = f"results/{model}/bugcheck/bugcheck{tag}.json"
            if not os.path.exists(path):
                continue
            bc = json.load(open(path))
            res = bc["results"]
            detail = {"V3": f"max_kv_diff={max(x['max_kv_diff'] for x in res['V3']):.2e}, "
                            f"margin_diff={max(x['margin_diff'] for x in res['V3']):.2e}, "
                            f"same_pred={sum(x['same_pred'] for x in res['V3'])}/{len(res['V3'])}"}
            if "V1" in res:
                detail["V1"] = f"max_diff={max(x['max_diff'] for x in res['V1'])}"
                detail["V2"] = (f"same_top1={sum(x['same_top1'] for x in res['V2'])}/{len(res['V2'])}, "
                                f"median_max_diff={np.median([x['max_diff'] for x in res['V2']]):.3f}, "
                                f"median_noise_floor={np.median([x['noise_floor'] for x in res['V2']]):.3f}")
                detail["V6"] = f"max_diff={max(x['max_diff'] for x in res['V6'])}"
                detail["V8"] = f"identical={sum(x['identical'] for x in res['V8'])}/{len(res['V8'])}"
                detail["V9"] = f"min_ratio={min(x['ratio'] for x in res['V9']):.1f}"
            for check, ok in bc["verdict"].items():
                out.append({"model": model, "suite": suite, "check": check, "pass": ok,
                            "detail": detail.get(check, "")})
        prog = f"results/{model}/{run}/progress.csv"
        if os.path.exists(prog):
            p = pd.read_csv(prog).drop_duplicates("qid", keep="last")
            out.append({"model": model, "suite": run, "check": "seconds_per_question", "pass": None,
                        "detail": f"mean={p['seconds'].mean():.2f}, peak_mem_mb={p['peak_mem_mb'].max():.0f}"})
        graded = f"results/{model}/{run}/graded.jsonl"
        if os.path.exists(graded):
            g = pd.DataFrame(last_rows(graded).values())
            rate = lambda mask: float((g[mask]["label"] == "correct").mean())
            sanity = {"FULL correct": rate(g["method"] == "FULL"),
                      "C-removal correct": rate(g["target"] == "C"),
                      "E-DEL correct": rate(g["cond"].str.endswith("E-DEL"))}
            for k, v in sanity.items():
                out.append({"model": model, "suite": run, "check": k, "pass": None, "detail": f"{v:.3f}"})
    return pd.DataFrame(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--all", action="store_true")
    a = ap.parse_args()
    fig_dir = "figures" if a.run == "main" else f"figures/{a.run}"
    fig1(fig_dir)
    margin_tabs, residue_longs, model_qids = {}, {}, {}
    for model in a.models:
        run_dir = f"results/{model}/{a.run}"
        out = f"{run_dir}/analysis"
        os.makedirs(out, exist_ok=True)
        raw, diag = last_rows(f"{run_dir}/raw.jsonl"), last_rows(f"{run_dir}/diag.jsonl")
        qids = analysis_qids(run_dir, raw, a.all)
        model_qids[model] = qids
        margin_tabs[model] = margins(raw, qids)
        margin_tabs[model].to_csv(f"{out}/margins.csv", index=False)
        long, per_row = residue_frames(diag, qids)
        residue_longs[model] = long
        residue_table(long).to_csv(f"{out}/residue_table.csv", index=False)
        per_row.describe().to_csv(f"{out}/pre_rel_summary.csv")
        att, att_diff = attention_tables(diag, qids)
        att.to_csv(f"{out}/attention.csv", index=False)
        att_diff.to_csv(f"{out}/attention_evi_del_B.csv", index=False)
        bridge_pull(raw, qids).to_csv(f"{out}/bridge_pull.csv", index=False)
        print(f"{model}: {len(qids)} questions -> {out}/")
    fig4(margin_tabs, fig_dir)
    fig6(residue_longs, fig_dir)
    bugcheck_table(a.models, a.run).to_csv(f"results/bugcheck_table_{a.run}.csv", index=False)
    print(f"figures -> {fig_dir}/, bug-check table -> results/bugcheck_table_{a.run}.csv")
    # last: it needs tensors/, which stay on the pod
    for model in a.models:
        out = f"results/{model}/{a.run}/analysis"
        representation_table(f"results/{model}/{a.run}", model_qids[model]).to_csv(
            f"{out}/representation.csv", index=False)


if __name__ == "__main__":
    main()
