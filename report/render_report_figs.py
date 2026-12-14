"""Report versions of Fig 4 (margins) and Fig 6 (residue by layer) at the 5.5 in NeurIPS text width.

Data preparation is Sarvesh's (src/analysis.py: margins, residue_frames, residue_table, attention_tables,
bridge_pull), so the numbers are identical to his figures; only the layout changes (legend below, 8 pt
text) so the figures print legibly at 100%. Run from the repo root:

    python report/render_report_figs.py [--csv-out DIR]

PyTorch is only needed by analysis.py's tensor-based representation table, which is not used here.
"""
import argparse
import os
import sys
from unittest import mock

import re  # noqa: E402
import types  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)                                    # repo root, for src/
sys.modules.setdefault("torch", mock.MagicMock())          # analysis.py imports torch at the top
# analysis.py needs only CONDITIONS from surgery.py; importing surgery.py would pull in transformers/torch.
# Execute surgery.py's own definition lines so the condition order is exactly the engine's.
_src = open(os.path.join(ROOT, "src", "surgery.py"), encoding="utf-8").read()
_ns = {}
exec(re.search(r"^ORDERS, TARGETS, METHODS = .*?^assert len\(CONDITIONS\) == 14$", _src, re.M | re.S).group(0), _ns)
_surgery = types.ModuleType("src.surgery")
_surgery.CONDITIONS = _ns["CONDITIONS"]
sys.modules["src.surgery"] = _surgery
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from src import analysis as A  # noqa: E402

MODELS = ("llama31-8b", "qwen25-7b")
WIDTH = 5.5
plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "xtick.labelsize": 7,
                     "ytick.labelsize": 7, "legend.fontsize": 7.5, "pdf.fonttype": 42})


def load(model):
    run_dir = f"results/{model}/main"
    raw, diag = A.last_rows(f"{run_dir}/raw.jsonl"), A.last_rows(f"{run_dir}/diag.jsonl")
    return raw, diag, A.analysis_qids(run_dir, raw, False)


def fig4(tables, path):
    fig, axes = plt.subplots(1, len(tables), figsize=(WIDTH, 2.75), sharey=True, squeeze=False)
    for ax, (model, df) in zip(axes[0], tables.items()):
        for x, r in enumerate(df.itertuples()):
            c = A.METHOD_COLOR[r.cond.split("-")[-1]]
            ax.errorbar(x, r.margin, yerr=[[r.margin - r.lo], [r.hi - r.margin]], fmt="o", ms=3.5,
                        color=c, ecolor=c, elinewidth=1.5, capsize=0)
        ax.axhline(0, color="#9c9c9c", lw=0.8)
        ax.set_xticks(range(len(df)), df["cond"], rotation=70, ha="right", rotation_mode="anchor")
        ax.set_title(f"{model} (n={df['n'].max()})", loc="left")
    axes[0, 0].set_ylabel("margin: log p(gold) - log p(IDK)")
    handles = [plt.Line2D([], [], marker="o", ls="", color=c, label=m) for m, c in A.METHOD_COLOR.items()]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    fig.savefig(path[:-4] + ".png", dpi=200, bbox_inches="tight")   # preview
    plt.close(fig)


def fig6(longs, path):
    fig, axes = plt.subplots(1, len(longs), figsize=(WIDTH, 2.6), sharey=True, squeeze=False)
    for ax, (model, long) in zip(axes[0], longs.items()):
        e = long[long["target"] == "E"]
        for order, ls in (("aft", "-"), ("bef", "--")):
            for key in ("k_next", "v_next", "k_rest", "v_rest", "pre_rel"):
                wide = e[(e["order"] == order) & (e["key"] == key)].pivot(index="qid", columns="layer", values="value")
                if wide.empty:
                    continue
                m, lo, hi = A.boot(wide.values)
                color = A.KEY_COLOR.get(key, "#9c9c9c")
                ax.plot(wide.columns, m, ls=ls, color=color, lw=0.8 if key == "pre_rel" else 1.5)
                ax.fill_between(wide.columns, lo, hi, color=color, alpha=0.15, lw=0)
        ax.set_title(f"{model}: EVI vs DKP, target E", loc="left")
        ax.set_xlabel("layer")
    axes[0, 0].set_ylabel("relative L2 difference")
    handles = [plt.Line2D([], [], color=c, lw=1.5, label=k) for k, c in A.KEY_COLOR.items()]
    handles += [plt.Line2D([], [], color="#9c9c9c", lw=0.8, label="pre_rel (noise floor)"),
                plt.Line2D([], [], color="#555555", ls="-", label="aft"),
                plt.Line2D([], [], color="#555555", ls="--", label="bef")]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    fig.savefig(path[:-4] + ".png", dpi=200, bbox_inches="tight")   # preview
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="report/figures")
    ap.add_argument("--csv-out", help="also write Sarvesh's analysis tables here, one folder per model")
    a = ap.parse_args()
    margin_tabs, longs = {}, {}
    for model in MODELS:
        raw, diag, qids = load(model)
        margin_tabs[model] = A.margins(raw, qids)
        longs[model], per_row = A.residue_frames(diag, qids)
        if a.csv_out:
            d = os.path.join(a.csv_out, model)
            os.makedirs(d, exist_ok=True)
            margin_tabs[model].to_csv(f"{d}/margins.csv", index=False)
            A.residue_table(longs[model]).to_csv(f"{d}/residue_table.csv", index=False)
            per_row.describe().to_csv(f"{d}/pre_rel_summary.csv")
            att, att_diff = A.attention_tables(diag, qids)
            att.to_csv(f"{d}/attention.csv", index=False)
            att_diff.to_csv(f"{d}/attention_evi_del_B.csv", index=False)
            A.bridge_pull(raw, qids).to_csv(f"{d}/bridge_pull.csv", index=False)
        print(f"{model}: {len(qids)} questions")
    os.makedirs(a.out, exist_ok=True)
    fig4(margin_tabs, os.path.join(a.out, "fig4_margins.pdf"))
    fig6(longs, os.path.join(a.out, "fig6_residue_by_layer.pdf"))
    print(f"wrote {a.out}/fig4_margins.pdf, {a.out}/fig6_residue_by_layer.pdf")


if __name__ == "__main__":
    main()
