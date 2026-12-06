import argparse, json, os, time, traceback
from collections import Counter
import torch, yaml
from transformers import AutoTokenizer, AutoModelForCausalLM
from src.prompts import tokenize_record
from src.grade import normalize
from src.surgery import run_question
from src import runlog

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--data", required=True)
ap.add_argument("--run", required=True)
ap.add_argument("--limit", type=int)
ap.add_argument("--orders", default="aft,bef")
ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
ap.add_argument("--dtype")
ap.add_argument("--no-attn-diag", action="store_true")
a = ap.parse_args()

cfg = yaml.safe_load(open(f"configs/{a.model}.yaml"))
out = f"results/{a.model}/{a.run}"
os.makedirs(f"{out}/tensors", exist_ok=True)
torch.manual_seed(cfg["seed"])
tok = AutoTokenizer.from_pretrained(cfg["path"])
model = AutoModelForCausalLM.from_pretrained(
    cfg["path"], torch_dtype=getattr(torch, a.dtype or cfg["dtype"]),
    device_map=a.device, attn_implementation="sdpa").eval()
eos = model.generation_config.eos_token_id
stop = set(eos if isinstance(eos, list) else [eos])
nl = model.config.num_hidden_layers
run_cfg = {"max_new_tokens": cfg["max_new_tokens"], "attn_diag": not a.no_attn_diag,
           "hidden_layers": [nl // 4, nl // 2, 3 * nl // 4, nl], "alias_cap": 3,
           "orders": a.orders}
man = runlog.start(out, cfg, model, tok, a, run_cfg, a.data)
gpu = runlog.GpuMonitor(out)
cuda = a.device.startswith("cuda")

n_rows = 7 * len(a.orders.split(","))
raw_path = f"{out}/raw.jsonl"
done = set()
if os.path.exists(raw_path):
    cnt = Counter(json.loads(l)["qid"] for l in open(raw_path) if l.strip())
    done = {q for q, n in cnt.items() if n >= n_rows}
recs = [json.loads(l) for l in open(a.data)][: a.limit]

with open(raw_path, "a") as fr, open(f"{out}/diag.jsonl", "a") as fd, \
     open(f"{out}/progress.csv", "a") as fp, open(f"{out}/errors.jsonl", "a") as fe:
    if fp.tell() == 0:
        fp.write("time_utc,i,qid,seconds,peak_mem_mb,rows\n")
    for i, rec in enumerate(recs):
        if rec["qid"] in done:
            continue
        t0 = time.time()
        if cuda:
            torch.cuda.reset_peak_memory_stats()
        try:
            if os.environ.get("KVX_FAIL_QID") == rec["qid"]:
                raise RuntimeError("injected failure (crash test)")
            T = tokenize_record(rec, tok)
            T["stop_ids"] = stop
            T["bridge"] = tok(rec["bridge_entity"], add_special_tokens=False).input_ids \
                if rec.get("bridge_entity") else []
            seen, T["aliases"] = {normalize(rec["answer"])}, {}
            for al in rec.get("aliases", []):
                if normalize(al) not in seen and len(T["aliases"]) < run_cfg["alias_cap"]:
                    seen.add(normalize(al))
                    T["aliases"][al] = tok(al, add_special_tokens=False).input_ids
            rows = run_question(model, tok, rec, T, run_cfg, tuple(a.orders.split(",")))
        except Exception:
            fe.write(json.dumps({"qid": rec["qid"], "time": runlog.now(),
                                 "trace": traceback.format_exc()}) + "\n")
            fe.flush()
            continue
        torch.save({r["cond"]: r.pop("hidden") for r in rows}, f"{out}/tensors/{rec['qid']}.pt")
        for r in rows:
            fd.write(json.dumps({"qid": rec["qid"], "cond": r["cond"],
                                 "attn_mass": r.pop("attn_mass", None),
                                 "residue": r.pop("residue", None)}) + "\n")
            r.update(qid=rec["qid"], model=a.model, run_id=man["run_id"])
            fr.write(json.dumps(r) + "\n")
        fd.flush()
        fr.flush()
        peak = torch.cuda.max_memory_allocated() / 2**20 if cuda else 0
        fp.write(f"{runlog.now()},{i},{rec['qid']},{time.time() - t0:.2f},{peak:.0f},{len(rows)}\n")
        fp.flush()
        print(f"[{i + 1}/{len(recs)}] {rec['qid']} {time.time() - t0:.1f}s peak {peak:.0f} MB",
              flush=True)
gpu.stop()
runlog.finish(out, man)
