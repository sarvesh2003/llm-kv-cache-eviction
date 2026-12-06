"""Re-apply the current grader to stored filter predictions (owner: Prakash).

python -m src.regrade_filter --model llama31-8b

No model is run. Every filter stage's prediction is in filter_preds.jsonl, so a grader fix made
before the H8 freeze can be applied offline:
  1. rebuild the original order of all survivors (sorted by qid, shuffled with seed 1234), and
     check that the current filtered.jsonl follows that order (it is its first 600 after any
     earlier regrades);
  2. drop any survivor that fails a stage under the current grader, or whose answer now matches
     a non-evidence paragraph or the question under the current normalization (leak re-check);
  3. refill to 600 from the remaining survivors in that same order.
Questions that only start passing under the new grader are not added: they would need
generation for stages they never reached, and adding them would reorder the shuffle.
Updates filtered.jsonl, appends a "regrade" round to filter_log.csv, and records the excluded and
replacement qids in filter_manifest.json.
"""
import argparse
import csv
import datetime
import json
import os
import random
import subprocess

from src.data_build import has_any
from src.filter import CAP, SEED, sha256
from src.grade import gold_strings, grade, read_jsonl

STAGES = {"closed_book_fail": False, "hop2_closed_book_fail": False,
          "full_aft_correct": True, "full_bef_correct": True}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    a = ap.parse_args(argv)
    d = os.path.join("data", a.model)
    preds = read_jsonl(os.path.join(d, "filter_preds.jsonl"))
    cands = {r["qid"]: r for r in read_jsonl(os.path.join(d, "candidates.jsonl"))}
    surv = read_jsonl(os.path.join(d, "filter_survivors.jsonl"))
    current = read_jsonl(os.path.join(d, "filtered.jsonl"))

    order = sorted(surv, key=lambda r: r["qid"])
    random.Random(SEED).shuffle(order)
    pos = {r["qid"]: i for i, r in enumerate(order)}
    cur_pos = [pos.get(r["qid"], -1) for r in current]
    assert -1 not in cur_pos and cur_pos == sorted(cur_pos), \
        "current filtered.jsonl does not follow the seeded survivor order; stop"

    by_q = {}
    for p in preds:
        by_q.setdefault(p["qid"], {})[p["stage"]] = p["pred"]

    def reasons(q):
        st, r = by_q[q], cands[q]
        why = [s for s, must in STAGES.items()
               if s not in st or (grade(st[s], gold_strings(r)) == "correct") != must]
        why += [f"leak_{role}" for role, p in r["paragraphs"].items()
                if role != "E" and has_any(p["title"] + " " + p["text"], gold_strings(r))]
        if has_any(r["question"], gold_strings(r)):
            why.append("answer_in_question")
        return why

    why = {r["qid"]: reasons(r["qid"]) for r in order}
    keep = [r for r in order if not why[r["qid"]]]
    new = keep[:CAP]
    cur_q, new_q = [r["qid"] for r in current], [r["qid"] for r in new]
    excluded = [q for q in cur_q if q not in set(new_q)]
    added = [q for q in new_q if q not in set(cur_q)]
    print(f"survivors {len(order)} -> {len(keep)} under the current grader and leak check; "
          f"excluded from the current {len(cur_q)}: {len(excluded)}, replacements: {len(added)}")
    for q in excluded:
        print(f"  excluded {q} (position {cur_q.index(q)}): {why[q]}")
    print(f"first 30 unchanged: {cur_q[:30] == new_q[:30]}")

    with open(os.path.join(d, "filtered.jsonl"), "w", encoding="utf-8", newline="\n") as f:
        for r in new:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    log_path = os.path.join(d, "filter_log.csv")
    with open(log_path, encoding="utf-8") as f:
        log = list(csv.DictReader(f))
    rnd = max(int(r["round"]) for r in log) + 1
    log += [{"round": rnd, "stage": "regrade_excluded", "n_in": len(order), "n_kept": len(keep), "seconds": 0},
            {"round": rnd, "stage": "final_capped", "n_in": len(keep), "n_kept": len(new), "seconds": 0}]
    with open(log_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["round", "stage", "n_in", "n_kept", "seconds"], lineterminator="\n")
        w.writeheader()
        w.writerows(log)
    man_path = os.path.join(d, "filter_manifest.json")
    with open(man_path, encoding="utf-8") as f:
        man = json.load(f)
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    man.setdefault("regrades", []).append({
        "utc": datetime.datetime.now(datetime.timezone.utc).isoformat(), "git_commit": commit,
        "rule": "drop survivors failing a stage under the current grader or the leak re-check; refill from the seeded survivor order",
        "survivors_before": len(order), "survivors_after": len(keep),
        "excluded": {q: why[q] for q in excluded}, "replacements": added})
    man["n_filtered"] = len(new)
    man["filtered_sha256"] = sha256(os.path.join(d, "filtered.jsonl"))
    with open(man_path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(man, f, indent=2, default=str)
    print(f"filtered.jsonl: {len(new)} questions, sha256 {man['filtered_sha256'][:16]}")


if __name__ == "__main__":
    main()
