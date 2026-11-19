"""The analysis pipeline recovers the effects planted by make_mock (B4.2) and finds none
when nothing is planted.  Run from the repo root: python -m pytest tests/test_stats.py
"""
import numpy as np
import pandas as pd
import pytest

from src import figures, make_mock, stats


def _pick(T, **kw):
    r = stats._pick(T, **kw)
    assert r is not None, kw
    return r


@pytest.fixture(scope="module")
def mock(tmp_path_factory):
    root = tmp_path_factory.mktemp("mock")
    results = root / "results"
    make_mock.main(["--results", str(results)])
    stats.main(["--models", "mock", "--run", "main", "--results", str(results),
                "--data", str(root / "data"), "--manual", str(root / "agreement.json")])
    sd = results / "mock" / "main" / "stats"
    return dict(root=root, results=results, stats_dir=sd,
                C=pd.read_csv(sd / "contrasts.csv"), I=pd.read_csv(sd / "interaction.csv"),
                R=pd.read_csv(sd / "rates.csv"))


@pytest.fixture(scope="module")
def null():
    df = pd.DataFrame(make_mock.make_rows(flip_aft=0.0, flip_bef=0.0))
    return dict(C=stats.contrasts(df, "null"), I=stats.interaction(df, "null"))


def test_outputs_written(mock):
    for name in ("rates", "contrasts", "interaction"):
        for ext in ("csv", "tex"):
            assert (mock["stats_dir"] / f"{name}.{ext}").stat().st_size > 0
    for name in ("verdicts.md", "summary.md"):
        assert (mock["results"] / name).stat().st_size > 0


def test_shapes(mock):
    assert len(mock["R"]) == 14 and mock["R"]["n"].eq(500).all()
    assert len(mock["C"]) == 4 * 12                     # 4 outcomes x 12 contrasts
    assert len(mock["I"]) == 4 * 2                      # 4 outcomes x 2 targets
    assert mock["C"].loc[mock["C"]["outcome"] != "margin", "p_holm"].notna().all()


def test_planted_effects_recovered(mock):
    C, I = mock["C"], mock["I"]
    aft = _pick(C, outcome="wrong", order="aft", target="E", effect="residue")
    bef = _pick(C, outcome="wrong", order="bef", target="E", effect="residue")
    did = _pick(I, outcome="wrong", target="E")
    assert 0.12 < aft["diff"] < 0.22 and aft["ci_lo"] > 0          # planted ~ +17 pts
    assert 0.02 < bef["diff"] < 0.10 and bef["ci_lo"] > 0          # planted ~ +6 pts
    assert 0.06 < did["did"] < 0.16 and did["ci_lo"] > 0           # planted ~ +11 pts
    gap = _pick(C, outcome="wrong", order="aft", target="E", effect="gap")
    assert gap["ci_lo"] <= 0 <= gap["ci_hi"]                       # no gap effect planted


def test_verdicts_on_mock(mock):
    v = stats.verdicts(mock["C"], mock["I"])
    assert v["P1"][0] == "supported"
    assert v["P2"][0] == "supported"
    assert v["P3"][0] == "supported"
    assert v["Alt"][0] == "not supported"


def test_decomposition_is_exact(mock):
    # total = residue + gap, exactly, for every order x target x outcome (A2)
    for _, g in mock["C"].groupby(["order", "target", "outcome"]):
        d = g.set_index("effect")["diff"]
        assert np.isclose(d["total"], d["residue"] + d["gap"])


def test_null_mock_finds_nothing(null):
    C, I = null["C"], null["I"]
    res = _pick(C, outcome="wrong", order="aft", target="E", effect="residue")
    assert res["diff"] == 0 and res["n10"] == 0 and res["n01"] == 0
    assert res["p"] == 1.0                              # no discordant pairs -> McNemar p = 1
    v = stats.verdicts(C, I)
    assert v["P1"][0] != "supported"
    assert v["P2"][0] == "not supported"
    assert v["P3"][0] == "not supported"


def test_bootstrap_is_reproducible():
    d = np.random.default_rng(7).integers(0, 2, 300).astype(float)
    a = stats.boot(d, np.random.default_rng(stats.SEED))
    b = stats.boot(d, np.random.default_rng(stats.SEED))
    assert a == b and a[0] <= d.mean() <= a[1]
    assert all(np.isnan(stats.boot(np.array([]), np.random.default_rng(0))))


def test_load_dedupes_and_filters(tmp_path):
    rows = [dict(qid="q1", cond="aft-FULL", label="wrong", margin=0.0, in_analysis_set=True),
            dict(qid="q1", cond="aft-FULL", label="correct", margin=1.0, in_analysis_set=True),
            dict(qid="q2", cond="aft-FULL", label="idk", margin=-1.0, in_analysis_set=False)]
    p = tmp_path / "graded.jsonl"
    pd.DataFrame(rows).to_json(p, orient="records", lines=True)
    df = stats.load(p)
    assert list(df["qid"]) == ["q1"] and df["label"].iloc[0] == "correct"   # last copy kept
    assert len(stats.load(p, all_questions=True)) == 2


def test_figures_render(mock):
    out = mock["root"] / "figures"
    paths = figures.main(["--models", "mock", "--run", "main",
                          "--results", str(mock["results"]), "--out", str(out)])
    names = {p.name for p in paths}
    assert {"fig2_outcomes_mock.pdf", "fig2_outcomes_mock.png",
            "fig3_decomposition.pdf", "fig3_decomposition.png"} <= names
    assert all(p.stat().st_size > 0 for p in paths)
