"""Error-source classifier and outputs (B4.4).  python -m pytest tests/test_error_analysis.py
Needs Prakash's src/grade.py (normalize); skipped without it.
"""
import json

import pandas as pd
import pytest

pytest.importorskip("src.grade")
from src import error_analysis as ea  # noqa: E402
from src import figures  # noqa: E402

LAYOUTS = {"aft": ["F1", "F2", "F3", "C", "DB", "E", "B", "F4", "F5", "F6"],
           "bef": ["F1", "F2", "F3", "C", "B", "E", "DB", "F4", "F5", "F6"],
           "last": ["F1", "F2", "F3", "C", "DB", "B", "F4", "F5", "F6", "E"]}
TEXT = {"B": ("Radium", "Radium was discovered by Marie Curie in the Latin Quarter."),
        "E": ("Curie", "Marie Curie lived on Rue Cuvier in Paris."),
        "C": ("Etna", "Mount Etna erupts near Catania."),
        "DB": ("Danube", "The Danube flows through Vienna."),
        "F1": ("Opera", "La Scala is an opera house in Milan."),
        "F2": ("Tea", "Darjeeling grows black tea."), "F3": ("Salt", "The Dead Sea is salty."),
        "F4": ("Moon", "Apollo landed on the Moon."), "F5": ("Ice", "Greenland is covered by ice."),
        "F6": ("Wind", "Patagonia is windy.")}
REC = {"qid": "q1", "question": "Where did the discoverer of radium live?", "answer": "Paris",
       "aliases": ["Paris"], "bridge_entity": "Marie Curie", "layouts": LAYOUTS,
       "paragraphs": {r: {"title": t, "text": x} for r, (t, x) in TEXT.items()}}


def _src(pred, cond="aft-E-EVI"):
    order, target = cond.split("-")[0], cond.split("-")[1]
    return ea.classify({"pred": pred, "order": order, "target": target}, REC)[0]


@pytest.mark.parametrize("pred, cond, expected", [
    ("Marie Curie", "aft-E-EVI", "bridge_entity"),        # also in B and E: bridge entity wins
    ("Curie", "aft-E-EVI", "bridge_entity"),              # part of the bridge entity
    ("the Latin Quarter", "aft-E-EVI", "bridge_para"),
    ("Rue Cuvier", "aft-E-EVI", "evidence_text"),         # only in the removed E
    ("Vienna", "aft-E-EVI", "distractor"),
    ("Catania", "aft-E-DEL", "distractor"),               # C is still in the context
    ("Catania", "aft-C-DEL", "nowhere"),                  # C itself was removed
    ("Berlin", "bef-E-EVI", "nowhere"),
    ("La Scala is an opera house in Milan and it is old", "aft-E-EVI", "distractor"),   # long: overlap
])
def test_classify(pred, cond, expected):
    assert _src(pred, cond) == expected


def test_full_rows_see_every_paragraph():
    flags = ea.classify({"pred": "Rue Cuvier", "order": "aft", "target": None}, REC)[1]
    assert flags["evidence_text"] and not flags["distractor"]


def _graded(rows, tmp_path):
    d = tmp_path / "results" / "m" / "r"
    d.mkdir(parents=True)
    with open(d / "graded.jsonl", "w", encoding="utf-8") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)
    data = tmp_path / "recs.jsonl"
    data.write_text(json.dumps(REC) + "\n", encoding="utf-8")
    return d, data


def test_cli_annotates_wrong_rows_only(tmp_path):
    rows = [dict(qid="q1", cond="aft-E-EVI", order="aft", target="E", pred="Vienna", label="wrong",
                 in_analysis_set=True),
            dict(qid="q1", cond="aft-E-DEL", order="aft", target="E", pred="I don't know", label="idk",
                 in_analysis_set=True, err_source="stale", err_flags={}),
            dict(qid="q1", cond="aft-FULL", order="aft", target=None, pred="Paris", label="correct",
                 in_analysis_set=True)]
    d, data = _graded(rows, tmp_path)
    ea.main(["--model", "m", "--run", "r", "--data", str(data), "--results", str(tmp_path / "results")])
    out = [json.loads(l) for l in open(d / "graded.jsonl", encoding="utf-8")]
    assert out[0]["err_source"] == "distractor" and out[0]["err_flags"]["distractor"]
    assert "err_source" not in out[1] and "err_source" not in out[2]       # stale field removed
    T = pd.read_csv(d / "stats" / "error_sources.csv")
    r = T[(T["cond"] == "aft-E-EVI") & (T["source"] == "distractor")].iloc[0]
    assert r["n_wrong"] == 1 and r["count"] == 1 and r["share"] == 1.0
    assert (d / "stats" / "bridge_shift.csv").exists() and (d / "stats" / "error_check_sample.csv").exists()


def test_bridge_shift():
    rows = []
    for i in range(4):                       # EVI: 4 wrong, 2 from the bridge; DEL: 2 wrong, none from it
        rows.append(dict(qid=f"q{i}", cond="aft-E-EVI", wrong=True,
                         source="bridge_entity" if i < 2 else "nowhere", in_set=True))
        rows.append(dict(qid=f"q{i}", cond="aft-E-DEL", wrong=i < 2,
                         source="distractor" if i < 2 else None, in_set=True))
    S = ea.bridge_shift(pd.DataFrame(rows), "m", "r")
    r = S[(S["order"] == "aft") & (S["effect"] == "total")].iloc[0]
    assert (r["share_a"], r["share_b"], r["diff"]) == (0.5, 0.0, 0.5)
    assert r["n_wrong_a"] == 4 and r["n_wrong_b"] == 2


def test_fig5_renders(tmp_path):
    rows = [dict(model="m", run="r", cond=f"{o}-E-{m}", source=s, n_questions=10, n_wrong=4, count=1,
                 share=0.25 if s != "nowhere" else 0.0, share_lo=0.0, share_hi=0.5, rate=0.1)
            for o in ("aft", "bef") for m in ("DEL", "DKP", "EVI") for s in ea.SOURCES]
    paths = figures._save(figures.fig5_error_sources({"m": pd.DataFrame(rows)}), tmp_path, "fig5")
    assert all(p.stat().st_size > 0 for p in paths)
