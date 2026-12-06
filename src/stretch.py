import argparse, copy, json, os
import torch, yaml, kvpress
from transformers import AutoTokenizer, AutoModelForCausalLM
from src.prompts import tokenize_record, assemble
from src.surgery import prefill, finish, kv_pairs, kv_bytes_per_token
from src import runlog

PRESSES = [("snapkv", "SnapKVPress"), ("knorm", "KnormPress")]
RATIOS = [(0.5, "50"), (0.75, "25")]


def _qdq_(x, bits, group, dim):
    orig = x.float()
    y = orig.movedim(dim, -1)
    n, pad = y.shape[-1], (-y.shape[-1]) % group
    if pad:
        y = torch.cat([y, y[..., -1:].expand(*y.shape[:-1], pad)], -1)
    g = y.reshape(*y.shape[:-1], -1, group)
    lo, hi = g.amin(-1, keepdim=True), g.amax(-1, keepdim=True)
    scale = (hi - lo).clamp_min(1e-8) / (2 ** bits - 1)
    deq = (((g - lo) / scale).round().clamp(0, 2 ** bits - 1) * scale + lo)
    deq = deq.reshape(*y.shape)[..., :n].movedim(-1, dim)
    x.copy_(deq.to(x.dtype))
    return ((deq - orig).norm() / orig.norm().clamp_min(1e-12)).item()


def quantize_(cache, bits, group=32):
    return [[round(_qdq_(k, bits, group, 2), 5), round(_qdq_(v, bits, group, 3), 5)]
            for k, v in kv_pairs(cache)]


def q_bytes(n_elems, bits, group=32):
    return int(n_elems * bits / 8 + n_elems / group * 4)


def survival(full, comp, spans):
    out = {r: [] for r in spans}
    for (kf, _), (kc, _) in zip(kv_pairs(full), kv_pairs(comp)):
        kept = torch.zeros(kf.shape[1], kf.shape[2], dtype=torch.bool, device=kf.device)
        for h in range(kf.shape[1]):
            d = torch.cdist(kc[0, h].float(), kf[0, h].float())
            idx = d.argmin(-1)
            ok = d.gather(1, idx[:, None]).squeeze(1) < 1e-3
            kept[h, idx[ok]] = True
        for r, (s, e) in spans.items():
            out[r].append(round(kept[:, s:e].float().mean().item(), 4))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--graded")
    ap.add_argument("--limit", type=int, default=300)
    ap.add_argument("--run", default="stretch")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    cfg = yaml.safe_load(open(f"configs/{a.model}.yaml"))
    out = f"results/{a.model}/{a.run}"
    os.makedirs(f"{out}/tensors", exist_ok=True)
    tok = AutoTokenizer.from_pretrained(cfg["path"])
    model = AutoModelForCausalLM.from_pretrained(cfg["path"], torch_dtype=getattr(torch, cfg["dtype"]),
                                                 device_map=a.device, attn_implementation="sdpa").eval()
    eos = model.generation_config.eos_token_id
    nl = model.config.num_hidden_layers
    rc = {"max_new_tokens": cfg["max_new_tokens"], "attn_diag": False,
          "hidden_layers": [nl // 4, nl // 2, 3 * nl // 4, nl]}
    man = runlog.start(out, cfg, model, tok, a, rc, a.data)
    recs = [json.loads(l) for l in open(a.data)]
    if a.graded:
        keep = {json.loads(l)["qid"] for l in open(a.graded) if json.loads(l).get("in_analysis_set")}
        recs = [r for r in recs if r["qid"] in keep]
    recs, bpt = recs[: a.limit], kv_bytes_per_token(model)
    done = set()
    if os.path.exists(f"{out}/raw.jsonl"):
        done = {json.loads(l)["qid"] for l in open(f"{out}/raw.jsonl")}
    with open(f"{out}/raw.jsonl", "a") as fr, open(f"{out}/diag.jsonl", "a") as fd:
        for rec in recs:
            if rec["qid"] in done:
                continue
            T = tokenize_record(rec, tok)
            T["stop_ids"] = set(eos if isinstance(eos, list) else [eos])
            T["bridge"], T["aliases"] = [], {}
            ids, spans = assemble(T["prefix"], T["paras"], rec["layouts"]["aft"])
            L = len(ids)
            full = prefill(model, ids, list(range(L)))
            rows = []
            for name, cls in PRESSES:
                for ratio, tag in RATIOS:
                    press = getattr(kvpress, cls)(compression_ratio=ratio)
                    with press(model):
                        c = prefill(model, ids, list(range(L)))
                    lens = [k.shape[2] for k, _ in kv_pairs(c)]
                    surv = survival(full, c, spans)
                    r = finish(model, tok, c, L, T, {}, rc)
                    r.update(cond=f"aft-{name}-{tag}", press=name, ratio_requested=ratio,
                             kv_len_per_layer=lens, kv_retained_frac=round(sum(lens) / len(lens) / L, 5),
                             kv_bytes=int(sum(lens) / len(lens) * bpt), survival=surv)
                    rows.append(r)
            for bits in (8, 4):
                c = copy.deepcopy(full)
                err = quantize_(c, bits)
                r = finish(model, tok, c, L, T, {}, rc)
                r.update(cond=f"aft-q{bits}", bits=bits, q_err=err, kv_retained_frac=1.0,
                         kv_bytes=q_bytes(L * bpt // 2, bits))
                rows.append(r)
            r = finish(model, tok, full, L, T, {}, rc)
            r.update(cond="aft-FULL", kv_retained_frac=1.0, kv_bytes=L * bpt)
            rows.append(r)
            torch.save({x["cond"]: x.pop("hidden") for x in rows}, f"{out}/tensors/{rec['qid']}.pt")
            for x in rows:
                x.update(qid=rec["qid"], model=a.model, run_id=man["run_id"], ctx_len=L,
                         spans={k: list(v) for k, v in spans.items()})
                fd.write(json.dumps({"qid": rec["qid"], "cond": x["cond"], "attn_mass": None,
                                     "residue": None}) + "\n")
                fr.write(json.dumps(x) + "\n")
            fd.flush()
            fr.flush()
    runlog.finish(out, man)


if __name__ == "__main__":
    main()
