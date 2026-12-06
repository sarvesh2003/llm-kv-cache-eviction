"""Offline checks for src/data_build.py with a word-count 'tokenizer' (owner: Prakash)."""
from src.data_build import build, length_match, resolve, seed_for


def seg_len(title, text):                     # stand-in tokenizer: words in "Title: t\ntext\n\n"
    return len(f"Title: {title}\n{text}".split())


def para(idx, title, n_words, sup=False, extra=""):
    return {"idx": idx, "title": title, "is_supporting": sup,
            "paragraph_text": (extra + " " + " ".join(f"w{idx}_{i}" for i in range(n_words))).strip()}


def example(**kw):
    ps = [para(0, "Bridge", 30, True, "Acme Corp was founded by Zed Q."),
          para(1, "Evidence", 50, True, "Zed Q was born in Springfield.")]
    ps += [para(i, f"D{i}", 20 + 4 * i) for i in range(2, 20)]
    ex = {"id": "2hop__1_2", "question": "Where was the founder of Acme Corp born?",
          "answer": "Springfield", "answer_aliases": ["Springfield, IL"], "answerable": True,
          "paragraphs": ps,
          "question_decomposition": [{"question": "Acme Corp >> founded by", "answer": "Zed Q",
                                      "paragraph_support_idx": 0},
                                     {"question": "#1 >> place of birth", "answer": "Springfield",
                                      "paragraph_support_idx": 1}]}
    ex.update(kw)
    return ex


def test_build_ok():
    rec, why = build(example(), seg_len)
    assert why == "ok"
    L = rec["tok_len"]
    assert 0 <= L["B"] - L["DB"] <= 3 and 0 <= L["E"] - L["C"] <= 3
    assert set(rec["paragraphs"]) == {"E", "B", "C", "DB", "F1", "F2", "F3", "F4", "F5", "F6"}
    assert rec["paragraphs"]["E"]["title"] == "Evidence" and rec["paragraphs"]["B"]["title"] == "Bridge"
    titles = [p["title"] for p in rec["paragraphs"].values()]
    assert len(set(titles)) == 10                                  # no paragraph used twice
    assert rec["hop2_question"] == "What is the place of birth of Zed Q?"
    assert rec["answer_in_E"]


def test_deterministic():
    assert build(example(), seg_len)[0] == build(example(), seg_len)[0]
    assert seed_for("2hop__1_2") == seed_for("2hop__1_2")


def test_leaks_dropped():
    ex = example()
    ex["paragraphs"][0]["paragraph_text"] += " He moved from Springfield."
    assert build(ex, seg_len) == (None, "leak_bridge")
    assert build(example(question="Is Springfield the birthplace?"), seg_len) == (None, "answer_in_question")


def test_distractor_with_answer_never_used():
    ex = example()
    for p in ex["paragraphs"][2:6]:
        p["paragraph_text"] += " Springfield"
    rec, why = build(ex, seg_len)
    assert why == "ok"
    assert not any("Springfield" in p["text"] for r, p in rec["paragraphs"].items() if r != "E")


def test_C_avoids_bridge_entity():
    ex = example()
    for p in ex["paragraphs"][2:]:
        p["paragraph_text"] += " Zed Q"
    assert build(ex, seg_len) == (None, "no_C_match")


def test_bad_support_idx():
    ex = example()
    ex["question_decomposition"][1]["paragraph_support_idx"] = None
    assert build(ex, seg_len) == (None, "bad_support_idx")
    assert build(example(id="3hop1__x"), seg_len) == (None, "not_2hop")


def test_length_match_trims():
    pool = [para(5, "X", 40)]
    out, idx = length_match(seg_len, 20, pool)
    assert idx == 5 and 17 <= seg_len(out["title"], out["text"]) <= 20


def test_resolve():
    assert resolve("Who is the spouse of #1?", "Ann") == "Who is the spouse of Ann?"
