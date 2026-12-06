"""Unit cases for src/grade.py (owner: Prakash). Run: python -m pytest tests/test_grade.py"""
import json

import pytest

from src.grade import CONDS, dedupe, grade, grade_rows, normalize

CASES = [
    # (prediction, aliases, label)
    ("1960", ["1960"], "correct"),
    ("It was founded in 1960.", ["1960"], "correct"),
    ("I don't know", ["1960"], "idk"),
    ("I don’t know.", ["1960"], "idk"),                                # curly quote
    ("The passages do not contain this information.", ["1960"], "idk"),
    ("", ["1960"], "idk"),
    ("Unknown", ["1960"], "idk"),
    ("1961", ["1960"], "wrong"),
    ("Paris", ["Paris, France"], "correct"),
    ("HBU", ["Houston Baptist University", "HBU"], "correct"),
    ("I don't know, possibly 1960", ["1960"], "correct"),                    # gold takes precedence
    # Llama refusal phrasings the plan's original list missed
    ("The passages do not mention the founding year.", ["1960"], "idk"),
    ("The passages don't mention it.", ["1960"], "idk"),
    ("There is no mention of this in the passages.", ["1960"], "idk"),
    ("The passages do not say.", ["1960"], "idk"),
    ("The text doesn't specify the year.", ["1960"], "idk"),
    ("The passages do not provide this.", ["1960"], "idk"),
    ("This is not specified in the passages.", ["1960"], "idk"),
    ("It cannot be determined from the passages.", ["1960"], "idk"),
    ("I do not know.", ["1960"], "idk"),
    # normalization
    ("The Beatles", ["Beatles"], "correct"),                                 # article stripped
    ("Beatles", ["The Beatles"], "correct"),
    ("“Rome”", ["Rome"], "correct"),                                # curly double quotes
    ("New York", ["New York City"], "correct"),                              # 2/3 tokens
    ("York", ["New York City"], "wrong"),                                    # 1/3 tokens < 50%
    ("Johnson", ["Andrew Johnson"], "correct"),                              # 1/2 tokens = 50%
    ("Newark", ["New York"], "wrong"),                                       # no substring tricks
    ("1960s", ["1960"], "wrong"),                                            # whole words only
    ("Barack Obama", [""], "wrong"),                                         # empty alias ignored
    ("the", ["1960"], "idk"),                                                # normalizes to empty
    ("12-14 years old", ["12–14 years old"], "correct"),                # en dash in alias
    ("1939–1945", ["1939-1945"], "correct"),
    ("Le Monde", ["«Le Monde»"], "correct"),                        # guillemets
    ("Tatum O'Neal", ["Tatum O’Neal"], "correct"),
    # tuned on the Llama filter predictions (all real cases)
    ("Zoltán Korda", ["Zoltan Korda"], "correct"),                       # accents
    ("13", ["thirteen"], "correct"),                                        # number words
    ("Season 9, with Lady Gaga.", ["season nine"], "correct"),
    ("10 years old.", ["ten"], "correct"),
    ("December 10, 1817.", ["Dec. 10, 1817"], "correct"),                   # month abbreviation
    ("June 10, 1819.", ["10 June 1819"], "correct"),                        # US vs day-first date
    ("September 20, 2017.", ["September 20"], "correct"),                   # date without year
    ("January 1, 2014.", ["January 2014"], "correct"),
    ("1940", ["5 August 1940"], "wrong"),                                   # year alone: still < 50%
    ("Betsy Clooney.", ["Betty Clooney"], "wrong"),
    ("Alan Osmond", ["Marie Osmond"], "wrong"),
    ("No one knows.", ["Barack Obama"], "wrong"),
    ("I'm not sure, but I'll give it a guess: 1642.", ["In 1642"], "correct"),   # leading preposition
    ("In 1642", ["1642"], "correct"),
    ("On the Road", ["Road"], "correct"),                                       # no digit: unchanged
    ("Around 43-45 inches.", ["40 inches"], "wrong"),
]


@pytest.mark.parametrize("pred,aliases,label", CASES)
def test_grade(pred, aliases, label):
    assert grade(pred, aliases) == label


def test_known_lenient_partial_match():
    # Known leniency of the A5 partial-match rule: a prediction naming only the
    # broader place still covers 50% of "Paris, France". Kept as specified; the
    # manual check measures how often it matters.
    assert grade("France", ["Paris, France"]) == "correct"


def test_normalize():
    assert normalize("  The U.S.’s  Capital! ") == "uss capital"
    assert normalize(None) == ""


def test_dedupe_keeps_last():
    rows = [{"qid": "q", "cond": "aft-FULL", "pred": "a"},
            {"qid": "q", "cond": "aft-FULL", "pred": "b"}]
    assert dedupe(rows) == [{"qid": "q", "cond": "aft-FULL", "pred": "b"}]


def test_gold_strings_include_answer():
    from src.grade import gold_strings
    assert gold_strings({"answer": "Edda Varnholt", "aliases": ["E. Varnholt"]}) == ["Edda Varnholt", "E. Varnholt"]
    assert gold_strings({"answer": "1960", "aliases": ["1960"]}) == ["1960"]
    assert gold_strings({"answer": "1960"}) == ["1960"]


def test_analysis_set():
    rows = [{"qid": "q1", "cond": c, "pred": "1960"} for c in CONDS]
    rows += [{"qid": "q2", "cond": c, "pred": "1960"} for c in CONDS if c != "bef-E-EVI"]
    rows += [{"qid": "q3", "cond": c, "pred": "1960" if c != "bef-FULL" else "1961"} for c in CONDS]
    out, by_q, in_set = grade_rows(rows, {"q1": ["1960"], "q2": ["1960"], "q3": ["1960"]})
    assert in_set == {"q1"}                       # q2 incomplete, q3 bef-FULL wrong
    assert all(r["in_analysis_set"] == (r["qid"] == "q1") for r in out)
