"""Closed-book / hop-2 / full-context filtering with full logging (owner: Prakash).

python -m src.filter --model llama31-8b --cands data/llama31-8b/candidates.jsonl \
                     --out data/llama31-8b/filtered.jsonl

Stages, cheapest first (B4.5). The leak check already ran in data_build.
  1. closed_book_fail       whole question, closed book: must NOT be correct
  2. hop2_closed_book_fail  hop-2 question (bridge filled in), closed book: must NOT be correct
  3. full_aft_correct       full context, aft layout: must be correct
  4. full_bef_correct       full context, bef layout: must be correct

Writes next to --out: filtered.jsonl (shuffled with seed 1234, capped at 600),
filter_log.csv (funnel), filter_preds.jsonl (every prediction at every stage reached),
filter_manifest.json.
"""
import argparse
import csv
import datetime
import hashlib
import json
import os
import platform
import random
import subprocess
import sys
import time

import torch

from src import prompts
from src.grade import grade, read_jsonl
from src.prompts import assemble, closed_book_ids, tokenize_record

MODELS = {  # fallback when configs/{model}.yaml is absent (A9)
    "llama31-8b": "meta-llama/Llama-3.1-8B-Instruct",
    "qwen25-7b": "Qwen/Qwen2.5-7B-Instruct",
    "smollm2-360m": "HuggingFaceTB/SmolLM2-360M-Instruct",
    "qwen25-05b": "Qwen/Qwen2.5-0.5B-Instruct",
}
CAP, SEED = 600, 1234


def load_config(name):
    path = os.path.join("configs", f"{name}.yaml")
    if os.path.exists(path):
        import yaml
        with open(path, encoding="utf-8") as f:
            return yaml.safe_load(f)
    if name not in MODELS:
        raise SystemExit(f"unknown model {name!r}: no {path} and not in {sorted(MODELS)}")
    return {"name": name, "path": MODELS[name], "dtype": "bfloat16", "max_new_tokens": 32, "seed": SEED}


@torch.no_grad()
def gen(model, tok, seqs, bs, max_new=32, desc=""):
    """Plain batched greedy generation with left padding. Returns the first line of each output."""
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    if isinstance(pad, list):
        pad = pad[0]
    preds, t0 = [], time.time()
    for i in range(0, len(seqs), bs):
        chunk = seqs[i:i + bs]
        L = max(map(len, chunk))
        ids = torch.full((len(chunk), L), pad, dtype=torch.long)
        att = torch.zeros((len(chunk), L), dtype=torch.long)
        for j, s in enumerate(chunk):
            ids[j, L - len(s):] = torch.tensor(s)
            att[j, L - len(s):] = 1
        out = model.generate(input_ids=ids.to(model.device), attention_mask=att.to(model.device),
                             max_new_tokens=max_new, do_sample=False, temperature=None,
                             top_p=None, top_k=None, pad_token_id=pad)
        # Same rule as the engine: cut at the first newline, then trim.
        preds += [tok.decode(o[L:], skip_special_tokens=True).split("\n")[0].strip() for o in out]
        done = min(i + bs, len(seqs))
        if done == len(seqs) or (i // bs) % 10 == 0:
            print(f"  [{desc}] {done}/{len(seqs)}  {time.time() - t0:.0f}s", flush=True)
    return preds


def full_ids(rec, tok, order):
    T = tokenize_record(rec, tok)
    return assemble(T["prefix"], T["paras"], rec["layouts"][order])[0] + T["suffix"]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def manifest(cfg, model, tok, args, extra, data_path):
    try:                                   # Sarvesh's runlog, once it exists
        from src import runlog
        return runlog.manifest(cfg, model, tok, args, extra, data_path)
    except Exception:
        pass

    def git(*a):
        try:
            return subprocess.run(["git", *a], capture_output=True, text=True, timeout=10).stdout.strip()
        except Exception:
            return None
    import transformers
    gpu = torch.cuda.get_device_properties(0) if torch.cuda.is_available() else None
    return {"started_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "argv": sys.argv, "args": vars(args), "settings": extra, "config": cfg,
            "git_commit": git("rev-parse", "HEAD"), "git_dirty": bool(git("status", "--porcelain")),
            "model_path": cfg["path"],
            "model_revision": getattr(model.config, "_commit_hash", None),
            "dtype": str(model.dtype), "attn_impl": getattr(model.config, "_attn_implementation", None),
            "versions": {"python": platform.python_version(), "torch": torch.__version__,
                         "transformers": transformers.__version__},
            "gpu": {"name": gpu.name, "mem_mb": gpu.total_memory // 2**20} if gpu else None,
            "pod_id": os.environ.get("RUNPOD_POD_ID"),
            "data_file": data_path, "data_sha256": sha256(data_path),
            "prompts": {k: getattr(prompts, k) for k in
                        ["INSTRUCTION", "PARA_FMT", "QUESTION_FMT", "CLOSED_BOOK_FMT", "IDK_STRING"]}}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="config name (A9)")
    ap.add_argument("--cands", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--dtype", help="override the config dtype, e.g. float32 on CPU")
    ap.add_argument("--model-path", help="override the config's HF path, e.g. an ungated copy of "
                                         "identical weights (B6); recorded in the manifest")
    ap.add_argument("--bs-closed", type=int, default=64)
    ap.add_argument("--bs-full", type=int, default=4)
    ap.add_argument("--add-round", action="store_true",
                    help="B4.5 top-up: filter only candidates whose qid is not yet in the output dir's "
                         "filter_preds.jsonl, append to its logs, and merge the new survivors with the "
                         "earlier ones before shuffling and capping")
    a = ap.parse_args(argv)

    from transformers import AutoModelForCausalLM, AutoTokenizer
    cfg = load_config(a.model)
    if a.model_path:
        cfg = {**cfg, "config_path": cfg["path"], "path": a.model_path}
    dtype = getattr(torch, a.dtype or cfg.get("dtype", "bfloat16"))
    max_new = cfg.get("max_new_tokens", 32)
    tok = AutoTokenizer.from_pretrained(cfg["path"])
    model = AutoModelForCausalLM.from_pretrained(cfg["path"], torch_dtype=dtype,
                                                 attn_implementation="sdpa").to(a.device).eval()

    out_dir = os.path.dirname(a.out) or "."
    os.makedirs(out_dir, exist_ok=True)
    man = manifest(cfg, model, tok, a, {"batch_sizes": [a.bs_closed, a.bs_closed, a.bs_full, a.bs_full],
                                        "cap": CAP, "seed": SEED, "device": a.device}, a.cands)
    man_path = os.path.join(out_dir, "filter_manifest.json")
    preds_path = os.path.join(out_dir, "filter_preds.jsonl")
    log_path = os.path.join(out_dir, "filter_log.csv")
    surv_path = os.path.join(out_dir, "filter_survivors.jsonl")     # every survivor, before the cap

    recs = read_jsonl(a.cands)[: a.limit]
    prev_log, prev_surv, rnd = [], [], 1
    if a.add_round:
        seen = {p["qid"] for p in read_jsonl(preds_path)}
        prev_surv = read_jsonl(surv_path if os.path.exists(surv_path) else a.out)
        with open(log_path, encoding="utf-8") as f:
            prev_log = [{"round": r.get("round") or 1, **{k: r[k] for k in ("stage", "n_in", "n_kept", "seconds")}}
                        for r in csv.DictReader(f)]
        rnd = max(int(r["round"]) for r in prev_log) + 1
        with open(man_path, encoding="utf-8") as f:
            old = json.load(f)
        man["previous_rounds"] = old.pop("previous_rounds", []) + [old]
        n_all = len(recs)
        recs = [r for r in recs if r["qid"] not in seen]
        print(f"round {rnd}: {n_all - len(recs)} candidates already filtered, {len(recs)} new; "
              f"{len(prev_surv)} earlier survivors", flush=True)
    man["round"] = rnd
    with open(man_path, "w", encoding="utf-8", newline="\n") as f:       # written at start, completed at the end
        json.dump(man, f, indent=2, default=str)
    for r in recs:
        r["filter"] = {}
    stages = [  # (name, key in rec["filter"], build_fn, batch size, must_be_correct)
        ("closed_book_fail", "cb_pred", lambda r: closed_book_ids(tok, r["question"]), a.bs_closed, False),
        ("hop2_closed_book_fail", "hop2_pred", lambda r: closed_book_ids(tok, r["hop2_question"]), a.bs_closed, False),
        ("full_aft_correct", "full_aft_pred", lambda r: full_ids(r, tok, "aft"), a.bs_full, True),
        ("full_bef_correct", "full_bef_pred", lambda r: full_ids(r, tok, "bef"), a.bs_full, True),
    ]

    log = [{"round": rnd, "stage": "candidates", "n_in": len(recs), "n_kept": len(recs), "seconds": 0}]
    keep = recs
    with open(preds_path, "a" if a.add_round else "w", encoding="utf-8", newline="\n") as fp:
        for name, key, build, bs, must in stages:
            t0 = time.time()
            seqs = [build(r) for r in keep]
            if seqs:
                assert max(map(len, seqs)) < 4000, "context over the 4K cap (A3)"
            preds = gen(model, tok, seqs, bs, max_new, desc=name)
            nxt = []
            for r, p in zip(keep, preds):
                lab = grade(p, r["aliases"])
                r["filter"][key] = p
                fp.write(json.dumps({"qid": r["qid"], "stage": name, "pred": p, "label": lab},
                                    ensure_ascii=False) + "\n")
                if (lab == "correct") == must:
                    nxt.append(r)
            fp.flush()
            log.append({"round": rnd, "stage": name, "n_in": len(keep), "n_kept": len(nxt),
                        "seconds": round(time.time() - t0, 1)})
            print(f"{name:<24} {len(keep):>5} -> {len(nxt):>5}", flush=True)
            keep = nxt

    seen_q = {r["qid"] for r in prev_surv}
    survivors = prev_surv + [r for r in keep if r["qid"] not in seen_q]
    with open(surv_path, "w", encoding="utf-8", newline="\n") as f:
        for r in survivors:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    keep = sorted(survivors, key=lambda r: r["qid"])       # order-independent before the seeded shuffle
    random.Random(SEED).shuffle(keep)
    n_pass = len(keep)
    keep = keep[:CAP]
    log.append({"round": rnd, "stage": "final_capped", "n_in": n_pass, "n_kept": len(keep), "seconds": 0})
    with open(a.out, "w", encoding="utf-8", newline="\n") as f:
        for r in keep:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(log_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["round", "stage", "n_in", "n_kept", "seconds"], lineterminator="\n")
        w.writeheader()
        w.writerows(prev_log + log)

    man.update({"finished_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                "funnel": log, "n_survivors_all_rounds": n_pass, "n_filtered": len(keep),
                "filtered_sha256": sha256(a.out)})
    with open(man_path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(man, f, indent=2, default=str)
    print(f"\nfiltered: {len(keep)} (passed all stages: {n_pass}, cap {CAP})  ->  {a.out}")
    if len(keep) < 400 and a.limit is None:
        print("WARNING: fewer than 400 questions; see B4.5 (rerun data_build with a larger --n_train)")


if __name__ == "__main__":
    main()
