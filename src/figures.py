"""Figures 2, 3 and 5 (owner: Kavinn). Sarvesh's Fig 1/4/6 live in src/analysis.py.

    python -m src.figures --models M1 [M2] --run R

reads results/{M}/{R}/stats/ (written by src.stats) and writes PDF + 300-dpi PNG to
figures/. Runs other than main get a prefix, e.g. figures/smoke_fig2_outcomes_<model>.pdf.

- Fig 2 (outcomes): 2 x 2 panels (target E / C by order aft / bef), stacked bars of
  wrong / IDK / correct for FULL, DEL, DKP and EVI; whiskers are the 95% CI of the
  wrong rate. One figure per model.
- Fig 3 (decomposition forest plot): residue and gap effects on wrong (left) and IDK
  (right) with 95% CIs; rows are model x order x target.
- Fig 5 (error sources): share of wrong answers by source under E-DEL, E-DKP and E-EVI in
  each order, one panel per model, from stats/error_sources.csv (src.error_analysis).
  Skipped for a model without that file.
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

WIDTH = 5.5                                    # NeurIPS text width (in): figures print at 100%, so 8 pt stays 8 pt
COLORS = {"correct": "#009E73", "idk": "#999999", "wrong": "#D55E00"}      # Okabe-Ito
EFFECT_STYLE = {"residue": ("#0072B2", "o"), "gap": ("#E69F00", "s")}
STACK = ("wrong", "idk", "correct")                                          # bottom to top
LABEL = {"wrong": "Wrong", "idk": "I don't know", "correct": "Correct"}
ORDERS, TARGETS = ("aft", "bef"), ("E", "C")
SOURCE_STYLE = {"bridge_entity": ("#0072B2", "Bridge entity"),
                "bridge_para": ("#56B4E9", "Bridge paragraph"),
                "evidence_text": ("#CC79A7", "Evidence text (exploratory)"),
                "distractor": ("#E69F00", "Distractor"),
                "nowhere": ("#BBBBBB", "Nowhere in context")}

plt.rcParams.update({"font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8,
                     "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
                     "pdf.fonttype": 42, "ps.fonttype": 42,
                     "axes.spines.top": False, "axes.spines.right": False})


def _prefix(run):
    return "" if run == "main" else f"{run}_"


def _save(fig, out_dir, name):
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = [out_dir / f"{name}.pdf", out_dir / f"{name}.png"]
    fig.savefig(paths[0], bbox_inches="tight")
    fig.savefig(paths[1], dpi=300, bbox_inches="tight")
    plt.close(fig)
    return paths


def fig2_outcomes(rates, model):
    fig, axes = plt.subplots(2, 2, figsize=(WIDTH, 4.6), sharey=True)
    by_cond = rates.set_index("cond")
    for i, t in enumerate(TARGETS):
        for j, o in enumerate(ORDERS):
            ax = axes[i, j]
            conds = [c for c in (f"{o}-FULL", f"{o}-{t}-DEL", f"{o}-{t}-DKP", f"{o}-{t}-EVI")
                     if c in by_cond.index]
            x = np.arange(len(conds))
            bottom = np.zeros(len(conds))
            for out in STACK:
                h = 100 * by_cond.loc[conds, out].to_numpy(float)
                ax.bar(x, h, 0.65, bottom=bottom, color=COLORS[out], label=LABEL[out],
                       edgecolor="white", linewidth=0.5)
                bottom += h
            w = 100 * by_cond.loc[conds, ["wrong", "wrong_lo", "wrong_hi"]].to_numpy(float)
            ax.errorbar(x, w[:, 0], yerr=[w[:, 0] - w[:, 1], w[:, 2] - w[:, 0]],
                        fmt="none", ecolor="black", elinewidth=0.8, capsize=2)
            ax.set_xticks(x, conds, rotation=25, ha="right")
            ax.set_ylim(0, 100)
            ax.set_title(f"Target {t} · {o}")
            if j == 0:
                ax.set_ylabel("Answers (%)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles[::-1], labels[::-1], loc="upper center", ncol=3, frameon=False,
               bbox_to_anchor=(0.5, 1.02))
    fig.suptitle(f"{model}: outcomes by condition", y=1.07, fontsize=9)
    fig.tight_layout()
    return fig


def fig3_decomposition(contrasts):
    C = contrasts[contrasts["effect"].isin(EFFECT_STYLE) & contrasts["outcome"].isin(("wrong", "idk"))]
    keys = [(m, o, t) for m in dict.fromkeys(C["model"]) for o in ORDERS for t in TARGETS]
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 0.3 * len(keys) + 1.3), sharey=True)
    for ax, out in zip(axes, ("wrong", "idk")):
        for k, (m, o, t) in enumerate(keys):
            for eff, dy in (("residue", -0.15), ("gap", 0.15)):
                sel = C[(C["model"] == m) & (C["order"] == o) & (C["target"] == t)
                        & (C["effect"] == eff) & (C["outcome"] == out)]
                if sel.empty:
                    continue
                r = sel.iloc[0]
                d, lo, hi = 100 * r["diff"], 100 * r["ci_lo"], 100 * r["ci_hi"]
                color, marker = EFFECT_STYLE[eff]
                ax.errorbar(d, k + dy, xerr=[[d - lo], [hi - d]], fmt=marker, color=color,
                            ms=4, elinewidth=1, capsize=2,
                            label=f"{eff} ({'EVI − DKP' if eff == 'residue' else 'DKP − DEL'})" if k == 0 else None)
        ax.axvline(0, color="black", lw=0.8)
        ax.set_title({"wrong": "Effect on wrong-answer rate", "idk": "Effect on IDK rate"}[out])
        ax.set_xlabel("Difference (percentage points, 95% CI)")
        ax.set_yticks(range(len(keys)), [f"{m} · {o} · {t}" for m, o, t in keys])
        ax.set_ylim(len(keys) - 0.5, -0.5)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout()
    return fig


def fig5_error_sources(tables):
    """tables: {model: error_sources DataFrame}. Stacked share of wrong answers by source."""
    conds = [f"{o}-E-{m}" for o in ORDERS for m in ("DEL", "DKP", "EVI")]
    fig, axes = plt.subplots(1, len(tables), figsize=(WIDTH, 3.6), sharey=True, squeeze=False)
    for ax, (model, T) in zip(axes[0], tables.items()):
        x, bottom = np.arange(len(conds)), np.zeros(len(conds))
        for src, (color, label) in SOURCE_STYLE.items():
            h = np.array([100 * float(r["share"].iloc[0]) if len(r) and pd.notna(r["share"].iloc[0]) else 0.0
                          for r in (T[(T["cond"] == c) & (T["source"] == src)] for c in conds)])
            ax.bar(x, h, 0.65, bottom=bottom, color=color, label=label, edgecolor="white", linewidth=0.5)
            bottom += h
        for xi, c in zip(x, conds):
            n = T.loc[T["cond"] == c, "n_wrong"]
            ax.text(xi, 101.5, f"n={int(n.iloc[0]) if len(n) else 0}", ha="center", va="bottom", fontsize=8)
        ax.axvline(2.5, color="black", lw=0.6, ls=":")
        ax.set_xticks(x, conds, rotation=45, ha="right")
        ax.set_ylim(0, 110)
        ax.set_yticks(range(0, 101, 20))
        ax.set_title(model, pad=14)
        if ax is axes[0, 0]:
            ax.set_ylabel("Wrong answers by source (%)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles[::-1], labels[::-1], loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout()
    return fig


def main(argv=None):
    ap = argparse.ArgumentParser(description="Figures 2, 3 and 5 from the stats CSVs.")
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="figures")
    a = ap.parse_args(argv)

    out_dir, pre, written, all_contrasts, err = Path(a.out), _prefix(a.run), [], [], {}
    for m in a.models:
        stats_dir = Path(a.results) / m / a.run / "stats"
        rates = pd.read_csv(stats_dir / "rates.csv")
        all_contrasts.append(pd.read_csv(stats_dir / "contrasts.csv"))
        written += _save(fig2_outcomes(rates, m), out_dir, f"{pre}fig2_outcomes_{m}")
        if (stats_dir / "error_sources.csv").exists():
            err[m] = pd.read_csv(stats_dir / "error_sources.csv")
        else:
            print(f"{m}: no Fig 5 panel ({stats_dir / 'error_sources.csv'} missing; run src.error_analysis)")
    written += _save(fig3_decomposition(pd.concat(all_contrasts, ignore_index=True)),
                     out_dir, f"{pre}fig3_decomposition")
    if err:
        written += _save(fig5_error_sources(err), out_dir, f"{pre}fig5_error_sources")
    for p in written:
        print(f"wrote {p}")
    return written


if __name__ == "__main__":
    main()
