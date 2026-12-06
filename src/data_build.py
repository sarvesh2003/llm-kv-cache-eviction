"""MuSiQue-Ans 2-hop -> candidates with E/B/DB/C/F1-F6 and three layouts (owner: Prakash).

python -m src.data_build --tokenizer meta-llama/Llama-3.1-8B-Instruct --out data/llama31-8b/candidates.jsonl

Writes the candidates file plus <out dir>/candidates_stats.json (drop reasons, for Table D1).
"""
import argparse
import collections
import hashlib
import json
import os
import random

from src.grade import normalize
from src.prompts import PARA_FMT

LAYOUTS = {"aft": ["F1", "F2", "F3", "C", "DB", "E", "B", "F4", "F5", "F6"],
           "bef": ["F1", "F2", "F3", "C", "B", "E", "DB", "F4", "F5", "F6"],
           "last": ["F1", "F2", "F3", "C", "DB", "B", "F4", "F5", "F6", "E"]}
MAX_PARA_TOKENS = 3500          # all 10 paragraphs; prefix + suffix keep the total < 4,000 (A3)


def seed_for(qid):                       # Python's hash() is salted per process: use md5
    return int(hashlib.md5(qid.encode()).hexdigest(), 16) % 2**32


def has_any(text, strings):
    t = f" {normalize(text)} "
    return any(f" {normalize(s)} " in t for s in strings if normalize(s))


def resolve(q, bridge):                  # MuSiQue sometimes writes hops as "Entity >> relation"
    q = q.replace("#1", bridge).strip()
    if ">>" in q:
        ent, rel = [x.strip() for x in q.split(">>", 1)]
        q = f"What is the {rel} of {ent}?"
    return q


class Lengths:
    """Memoized token length of a formatted paragraph segment."""

    def __init__(self, tok):
        self.tok, self.cache = tok, {}

    def __call__(self, title, text):
        k = (title, text)
        if k not in self.cache:
            self.cache[k] = len(self.tok(PARA_FMT.format(title=title, text=text),
                                         add_special_tokens=False).input_ids)
        return self.cache[k]


def _trim(seg_len, p, target):
    words = p["paragraph_text"].split()
    while len(words) > 5 and seg_len(p["title"], " ".join(words)) > target:
        words.pop()
    text = " ".join(words)
    return text, seg_len(p["title"], text)


def length_match(seg_len, target, pool, tol=3):
    """Distractor trimmed at a word boundary to land in [target-tol, target] tokens.

    Prefers an exact match (shortest candidate that trims to exactly `target`), so E keeps
    the same positions in aft and bef and the same amount of text follows it (A3). Falls
    back to the shortest candidate landing within tolerance."""
    cands = [p for p in sorted(pool, key=lambda p: seg_len(p["title"], p["paragraph_text"]))
             if seg_len(p["title"], p["paragraph_text"]) >= target - tol]
    fallback = None
    for p in cands:
        text, n = _trim(seg_len, p, target)
        if n == target:
            return {"title": p["title"], "text": text}, p["idx"]
        if fallback is None and target - tol <= n <= target:
            fallback = ({"title": p["title"], "text": text}, p["idx"])
    return fallback or (None, None)


def build(ex, seg_len):
    d = ex.get("question_decomposition") or []
    if not ex["id"].startswith("2hop") or len(d) != 2 or not ex.get("answerable", True):
        return None, "not_2hop"
    P = {p["idx"]: p for p in ex["paragraphs"]}                 # map by idx, not list position
    bi, ei = d[0].get("paragraph_support_idx"), d[1].get("paragraph_support_idx")
    if bi not in P or ei not in P or bi == ei:
        return None, "bad_support_idx"
    B, E = P[bi], P[ei]
    aliases = list(dict.fromkeys([ex["answer"]] + (ex.get("answer_aliases") or [])))
    bridge = d[0]["answer"]
    if has_any(ex["question"], aliases):
        return None, "answer_in_question"
    if has_any(B["title"] + " " + B["paragraph_text"], aliases):
        return None, "leak_bridge"
    clean = [p for p in ex["paragraphs"] if not p["is_supporting"] and p["idx"] not in (bi, ei)
             and not has_any(p["title"] + " " + p["paragraph_text"], aliases)]
    rng = random.Random(seed_for(ex["id"]))
    rng.shuffle(clean)
    lE = seg_len(E["title"], E["paragraph_text"])
    lB = seg_len(B["title"], B["paragraph_text"])
    C, c_idx = length_match(seg_len, lE, [p for p in clean
                                          if not has_any(p["title"] + " " + p["paragraph_text"], [bridge])])
    if C is None:
        return None, "no_C_match"
    rest = [p for p in clean if p["idx"] != c_idx]
    # DB must match B exactly: then E sits at the same positions in aft and bef, and the same
    # number of tokens follows it (A3). C sits in slot 4 in both orders, so 0-3 is fine there.
    DB, db_idx = length_match(seg_len, lB, rest, tol=0)
    if DB is None:
        return None, "no_DB_match"
    rest = [p for p in rest if p["idx"] != db_idx]
    if len(rest) < 6:
        return None, "too_few_distractors"
    paras = {"E": {"title": E["title"], "text": E["paragraph_text"]},
             "B": {"title": B["title"], "text": B["paragraph_text"]}, "C": C, "DB": DB}
    for i, p in enumerate(rest[:6], 1):
        paras[f"F{i}"] = {"title": p["title"], "text": p["paragraph_text"]}
    tok_len = {r: seg_len(p["title"], p["text"]) for r, p in paras.items()}
    if sum(tok_len.values()) > MAX_PARA_TOKENS:
        return None, "too_long"
    return {"qid": ex["id"], "question": ex["question"], "answer": ex["answer"],
            "aliases": aliases, "bridge_entity": bridge,
            "hop2_question": resolve(d[1]["question"], bridge),
            "answer_in_E": has_any(E["title"] + " " + E["paragraph_text"], aliases),
            "paragraphs": paras, "layouts": LAYOUTS, "tok_len": tok_len}, "ok"


def load_pool(dev_path, train_path, n_train):
    with open(dev_path, encoding="utf-8") as f:
        dev = [json.loads(l) for l in f if l.strip()]
    with open(train_path, encoding="utf-8") as f:
        train = [e for e in map(json.loads, f) if e["id"].startswith("2hop")]
    random.Random(1234).shuffle(train)
    return [("dev", e) for e in dev] + [("train", e) for e in train[:n_train]]


def validate(path, tok, n_show=0):
    """B3 H3:15 checks on a candidates file. Returns a list of problems (empty = PASS)."""
    from src.prompts import assemble, tokenize_record
    with open(path, encoding="utf-8") as f:
        recs = [json.loads(l) for l in f if l.strip()]
    problems, totals, dB, dE = [], [], collections.Counter(), collections.Counter()
    for r in recs:
        q = r["qid"]
        L = r["tok_len"]
        dB[L["B"] - L["DB"]] += 1
        dE[L["E"] - L["C"]] += 1
        if not 0 <= L["B"] - L["DB"] <= 3:
            problems.append((q, f"len(B)-len(DB) = {L['B'] - L['DB']}"))
        if not 0 <= L["E"] - L["C"] <= 3:
            problems.append((q, f"len(E)-len(C) = {L['E'] - L['C']}"))
        for role, p in r["paragraphs"].items():
            if role != "E" and has_any(p["title"] + " " + p["text"], r["aliases"]):
                problems.append((q, f"answer leak in {role}"))
        if has_any(r["question"], r["aliases"]):
            problems.append((q, "answer in question"))
        if has_any(r["paragraphs"]["C"]["title"] + " " + r["paragraphs"]["C"]["text"], [r["bridge_entity"]]):
            problems.append((q, "bridge entity in C"))
        if len({(p["title"], p["text"]) for p in r["paragraphs"].values()}) != 10:
            problems.append((q, "duplicate paragraph"))
        T = tokenize_record(r, tok)
        for order in ("aft", "bef", "last"):
            ids, spans = assemble(T["prefix"], T["paras"], r["layouts"][order])
            n = len(ids) + len(T["suffix"])
            if n >= 4000:
                problems.append((q, f"{order} context {n} >= 4000"))
            if order == "aft":
                totals.append(n)
        sa = assemble(T["prefix"], T["paras"], r["layouts"]["aft"])[1]["E"]
        sb = assemble(T["prefix"], T["paras"], r["layouts"]["bef"])[1]["E"]
        if sa != sb:
            problems.append((q, f"E span differs between aft {sa} and bef {sb}"))
    totals.sort()
    print(f"{len(recs)} records; context tokens min/median/max = "
          f"{totals[0]}/{totals[len(totals) // 2]}/{totals[-1]}")
    print(f"len(B)-len(DB): {dict(sorted(dB.items()))}   len(E)-len(C): {dict(sorted(dE.items()))}")
    print(f"answer_in_E: {sum(r['answer_in_E'] for r in recs)}/{len(recs)}   "
          f"splits: {dict(collections.Counter(r['split'] for r in recs))}")
    for r in random.Random(SHOW_SEED).sample(recs, min(n_show, len(recs))):
        print(f"\n--- {r['qid']}\nQ: {r['question']}\nA: {r['aliases']}   bridge: {r['bridge_entity']}\n"
              f"hop2: {r['hop2_question']}\nE: {r['paragraphs']['E']['text'][:200]}\n"
              f"B: {r['paragraphs']['B']['text'][:160]}\nDB: {r['paragraphs']['DB']['text'][-120:]}")
    print(f"\n{'PASS' if not problems else 'FAIL'}: {len(problems)} problems", problems[:10])
    return problems


SHOW_SEED = 7


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--out", required=True, help="candidates file to write (or to check, with --validate)")
    ap.add_argument("--validate", action="store_true", help="only run the H3:15 checks on --out")
    ap.add_argument("--show", type=int, default=0, help="with --validate: print N random records")
    ap.add_argument("--dev", default="data/raw/musique_ans_v1.0_dev.jsonl")
    ap.add_argument("--train", default="data/raw/musique_ans_v1.0_train.jsonl")
    ap.add_argument("--n_train", type=int, default=3000,
                    help="2-hop train items added after dev (plan's fallback size, used up front)")
    ap.add_argument("--limit", type=int)
    a = ap.parse_args(argv)

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.tokenizer)
    if a.validate:
        raise SystemExit(1 if validate(a.out, tok, a.show) else 0)
    seg_len = Lengths(tok)
    pool = load_pool(a.dev, a.train, a.n_train)

    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    stats, by_split = collections.Counter(), collections.Counter()
    with open(a.out, "w", encoding="utf-8", newline="\n") as f:
        for split, ex in pool[: a.limit]:
            rec, why = build(ex, seg_len)
            stats[why] += 1
            if rec:
                rec["split"] = split
                by_split[split] += 1
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    summary = {"tokenizer": a.tokenizer, "n_train": a.n_train, "limit": a.limit,
               "pool": len(pool[: a.limit]),
               "pool_2hop": sum(1 for _, e in pool[: a.limit] if e["id"].startswith("2hop")),
               "reasons": dict(stats), "kept_by_split": dict(by_split)}
    with open(os.path.join(os.path.dirname(a.out) or ".", "candidates_stats.json"), "w",
              encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
