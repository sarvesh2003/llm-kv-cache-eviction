"""Answer normalization and 3-way labels (owner: Prakash). Frozen at H8.

Label rules (Part A, A5):
  1. normalize: NFKC, curly quotes -> straight, lower-case, strip punctuation and articles;
     also (tuned on the Llama filter predictions before the H8 freeze) strip accents, map
     number words zero-twenty to digits, expand month abbreviations, and write dates day-first
     ("December 10, 1817" == "10 December 1817"; "September 20" == "20 September"), and drop a
     leading preposition before a number ("In 1642" == "1642")
  2. correct if a normalized alias appears as whole words in the prediction, or the
     prediction appears as whole words inside an alias and covers >= 50% of its tokens
  3. otherwise idk if an abstention pattern matches or the output is empty
  4. otherwise wrong

CLI:  python -m src.grade --model M --run R [--data D]
"""
import argparse
import collections
import json
import os
import re
import string
import unicodedata

# Abstention patterns, matched as whole words on normalized text. Tuned on the
# pilot before the H8 freeze. "not mention" covers Llama's frequent
# "The passages do not mention X", which "not mentioned" alone misses.
_NEG = ["not", "dont", "doesnt", "didnt"]            # "do not" / "don't" / "doesn't" / "didn't"
ABSTAIN = (["i dont know", "i do not know", "dont know", "not mentioned", "no mention",
            "no information", "not provided", "not specified", "not stated",
            "not enough information", "cannot be determined", "can not be determined",
            "unable to determine", "cannot answer", "can not answer", "unknown"]
           + [f"{n} {v}" for n in _NEG
              for v in ["mention", "contain", "say", "state", "specify", "provide", "include"]])
_P = set(string.punctuation)
CONDS = ["aft-FULL", "aft-E-DEL", "aft-E-DKP", "aft-E-EVI", "aft-C-DEL", "aft-C-DKP", "aft-C-EVI",
         "bef-FULL", "bef-E-DEL", "bef-E-DKP", "bef-E-EVI", "bef-C-DEL", "bef-C-DKP", "bef-C-EVI"]
LABELS = ["correct", "idk", "wrong"]


_NUMBERS = {w: str(i) for i, w in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen "
    "fifteen sixteen seventeen eighteen nineteen twenty".split())}
_MONTHS = "january february march april may june july august september october november december".split()
_MONTH_ABBR = {"jan": "january", "feb": "february", "mar": "march", "apr": "april", "jun": "june",
               "jul": "july", "aug": "august", "sep": "september", "sept": "september",
               "oct": "october", "nov": "november", "dec": "december"}
_TOKEN_MAP = {**_NUMBERS, **_MONTH_ABBR}
_MONTH_DAY = re.compile(r"\b(" + "|".join(_MONTHS) + r") (\d{1,2})\b")
# leading preposition/hedge before a number: gold "In 1642" == "1642"; "about 5 to 6 million years ago"
_LEAD_PREP = re.compile(r"^(in|on|at|by|since|from|around|about|circa|c|approximately|roughly) (?=\S*\d)")


def normalize(s):
    s = unicodedata.normalize("NFKC", s or "")
    s = s.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
    # accents: "Zoltán" == "Zoltan" (MuSiQue mixes both spellings)
    s = "".join(c for c in unicodedata.normalize("NFKD", s) if not unicodedata.combining(c))
    # ASCII and Unicode punctuation (en/em dashes, guillemets, ...): MuSiQue writes "1939–1945"
    s = "".join(c for c in s.lower() if c not in _P and not unicodedata.category(c).startswith("P"))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    s = " ".join(_TOKEN_MAP.get(t, t) for t in s.split())        # "thirteen" -> "13", "dec" -> "december"
    s = _LEAD_PREP.sub("", s)                                   # "in 1642" -> "1642"
    return _MONTH_DAY.sub(r"\2 \1", s)                          # Llama writes US dates, MuSiQue day-first


def grade(pred, aliases):
    p = normalize(pred)
    P = f" {p} "
    for a in map(normalize, aliases):
        if not a:
            continue
        if f" {a} " in P:                                              # gold inside prediction
            return "correct"
        if p and f" {p} " in f" {a} " and len(p.split()) >= 0.5 * len(a.split()):
            return "correct"                                           # e.g. "Paris" vs "Paris, France"
    if not p or any(f" {k} " in P for k in ABSTAIN):
        return "idk"
    return "wrong"


# ---------------------------------------------------------------- I/O helpers

def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def dedupe(rows):
    """Reading rule (A8): dedupe on (qid, cond), keep the last row."""
    last = {}
    for r in rows:
        last[(r["qid"], r["cond"])] = r
    return list(last.values())


def gold_strings(rec):
    """The answer plus its aliases, answer first, deduplicated (robust to files whose
    `aliases` omits the answer)."""
    return list(dict.fromkeys([rec["answer"]] + list(rec.get("aliases") or [])))


def grade_rows(rows, aliases_by_qid):
    rows = dedupe(rows)
    missing = sorted({r["qid"] for r in rows if r["qid"] not in aliases_by_qid})
    if missing:
        raise SystemExit(f"{len(missing)} qids have no aliases in the data file, e.g. {missing[:3]}")
    for r in rows:
        r["label"] = grade(r.get("pred", ""), aliases_by_qid[r["qid"]])
    by_q = collections.defaultdict(dict)
    for r in rows:
        by_q[r["qid"]][r["cond"]] = r["label"]
    in_set = {q for q, c in by_q.items()
              if all(k in c for k in CONDS) and c["aft-FULL"] == "correct" and c["bef-FULL"] == "correct"}
    for r in rows:
        r["in_analysis_set"] = r["qid"] in in_set
    return rows, by_q, in_set


def label_table(rows, conds=None):
    cnt = collections.Counter((r["cond"], r["label"]) for r in rows)
    conds = conds or [c for c in CONDS if any(r["cond"] == c for r in rows)] \
        or sorted({r["cond"] for r in rows})
    lines = [f"{'cond':<12}" + "".join(f"{l:>9}" for l in LABELS) + f"{'n':>7}"]
    for c in conds:
        n = sum(cnt[(c, l)] for l in LABELS)
        lines.append(f"{c:<12}" + "".join(f"{cnt[(c, l)]:>9}" for l in LABELS) + f"{n:>7}")
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Grade a run folder's raw.jsonl")
    ap.add_argument("--model", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--data", help="candidates/filtered file with aliases (default data/M/filtered.jsonl)")
    ap.add_argument("--results", default="results")
    a = ap.parse_args(argv)

    data = a.data or os.path.join("data", a.model, "filtered.jsonl")
    run_dir = os.path.join(a.results, a.model, a.run)
    aliases = {r["qid"]: gold_strings(r) for r in read_jsonl(data)}
    rows, by_q, in_set = grade_rows(read_jsonl(os.path.join(run_dir, "raw.jsonl")), aliases)
    write_jsonl(os.path.join(run_dir, "graded.jsonl"), rows)

    print(label_table(rows))
    print(f"\nquestions: {len(by_q)}   in analysis set: {len(in_set)}   rows: {len(rows)}")
    print(f"wrote {os.path.join(run_dir, 'graded.jsonl')}")


if __name__ == "__main__":
    main()
