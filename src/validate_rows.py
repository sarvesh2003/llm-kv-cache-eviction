import argparse, json, math, os, sys
from collections import Counter

REQUIRED = ["run_id", "qid", "model", "cond", "order", "target", "method", "pred", "pred_raw",
            "gen_ids", "gen_lps", "n_gen", "stop_reason", "lp_gold", "lp_gold_tok", "lp_idk",
            "lp_idk_tok", "margin", "lp_bridge", "lp_aliases", "lp_alias_best", "first_topk",
            "first_entropy", "ctx_len", "suffix_len", "q_start_pos", "removed_span", "removed_len",
            "kv_len_before", "kv_len_after", "kv_retained_frac", "pos_gap", "kv_bytes", "spans",
            "ctx_sha", "t_prefill_ms", "t_attn_ms", "t_append_ms", "t_score_ms", "t_decode_ms",
            "decode_ms_per_tok"]

ap = argparse.ArgumentParser()
ap.add_argument("run_dir")
ap.add_argument("--expect", type=int, default=14)
a = ap.parse_args()
rows = {}
for line in open(f"{a.run_dir}/raw.jsonl"):
    if line.strip():
        r = json.loads(line)
        rows[(r["qid"], r["cond"])] = r
errs = []
per_q = Counter(q for q, _ in rows)
bad = [q for q, n in per_q.items() if n != a.expect]
if bad:
    errs.append(f"{len(bad)} questions without {a.expect} rows, e.g. {bad[:3]}")
for (q, c), r in rows.items():
    miss = [k for k in REQUIRED if k not in r]
    if miss:
        errs.append(f"{q} {c}: missing {miss}")
        continue
    if not all(math.isfinite(r[k]) for k in ("lp_gold", "lp_idk", "margin")):
        errs.append(f"{q} {c}: non-finite score")
    if not 0 < r["kv_retained_frac"] <= 1:
        errs.append(f"{q} {c}: kv_retained_frac out of range")
    if r["method"] == "DEL" and r["q_start_pos"] != r["kv_len_after"]:
        errs.append(f"{q} {c}: DEL question position should equal kept length")
    if r["method"] in ("DKP", "EVI", "FULL") and r["q_start_pos"] != r["ctx_len"]:
        errs.append(f"{q} {c}: question position should equal ctx_len")
    if r["method"] in ("DKP", "EVI") and r["pos_gap"] != r["removed_len"]:
        errs.append(f"{q} {c}: pos_gap should equal removed_len")
diag = {(d["qid"], d["cond"]) for d in map(json.loads, open(f"{a.run_dir}/diag.jsonl")) if d}
if set(rows) - diag:
    errs.append(f"{len(set(rows) - diag)} rows without a diag line")
tens = {f[:-3] for f in os.listdir(f"{a.run_dir}/tensors")} if os.path.isdir(f"{a.run_dir}/tensors") else set()
if set(per_q) - tens:
    errs.append(f"{len(set(per_q) - tens)} questions without a tensor file")
n_err = sum(1 for _ in open(f"{a.run_dir}/errors.jsonl")) if os.path.exists(f"{a.run_dir}/errors.jsonl") else 0
print(f"{a.run_dir}: {len(per_q)} questions, {len(rows)} rows, {n_err} failed questions in errors.jsonl")
for e in errs[:20]:
    print("  FAIL", e)
print("PASS" if not errs else f"FAIL ({len(errs)} problems)")
sys.exit(1 if errs else 0)
