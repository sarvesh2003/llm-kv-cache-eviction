import argparse, copy, json, os, statistics
import torch, yaml
from transformers import AutoTokenizer, AutoModelForCausalLM
from src.prompts import tokenize_record, assemble
from src.surgery import prefill, evict, forward, finish, run_question, kv_pairs
from src import runlog


def suffix_logits(model, cache, T, start):
    n = len(T["suffix"])
    return forward(model, T["suffix"], list(range(start, start + n)), cache).logits[0, -1].float()


def v1_identity(model, rec, T):
    ids, _ = assemble(T["prefix"], T["paras"], rec["layouts"]["aft"])
    L = len(ids)
    full = prefill(model, ids, list(range(L)))
    a = suffix_logits(model, copy.deepcopy(full), T, L)
    b = suffix_logits(model, evict(copy.deepcopy(full), 5, 5), T, L)
    return {"max_diff": (a - b).abs().max().item()}


def v2_del_plain(model, rec, T):
    ids, sp = assemble(T["prefix"], T["paras"], rec["layouts"]["aft"])
    s, e = sp["E"]
    kept = ids[:s] + ids[e:]
    a = suffix_logits(model, prefill(model, kept, list(range(len(kept)))), T, len(kept))
    f = suffix_logits(model, prefill(model, ids, list(range(len(ids)))), T, len(ids))
    with torch.no_grad():
        b = model(input_ids=torch.tensor([kept + T["suffix"]], device=model.device)).logits[0, -1].float()
        g = model(input_ids=torch.tensor([ids + T["suffix"]], device=model.device)).logits[0, -1].float()
    return {"max_diff": (a - b).abs().max().item(), "same_top1": int(a.argmax()) == int(b.argmax()),
            "noise_floor": (f - g).abs().max().item()}


def v3_evidence_last(model, tok, rec, T, cfg):
    ids, sp = assemble(T["prefix"], T["paras"], rec["layouts"]["last"])
    L = len(ids)
    s, e = sp["E"]
    assert e == L
    evi = evict(prefill(model, ids, list(range(L))), s, e)
    dkp = prefill(model, ids[:s], list(range(s)))
    kv = max(max((k1 - k2).abs().max().item(), (v1 - v2).abs().max().item())
             for (k1, v1), (k2, v2) in zip(kv_pairs(evi), kv_pairs(dkp)))
    x, y = finish(model, tok, evi, L, T, {}, cfg), finish(model, tok, dkp, L, T, {}, cfg)
    return {"qid": rec["qid"], "max_kv_diff": kv, "margin_diff": abs(x["margin"] - y["margin"]),
            "same_pred": x["pred"] == y["pred"]}


def v6_dkp_empty(model, rec, T):
    ids, _ = assemble(T["prefix"], T["paras"], rec["layouts"]["aft"])
    L = len(ids)
    a = suffix_logits(model, prefill(model, ids, list(range(L))), T, L)
    b = suffix_logits(model, prefill(model, ids[:5] + ids[5:], list(range(5)) + list(range(5, L))), T, L)
    return {"max_diff": (a - b).abs().max().item()}


def v8_determinism(model, tok, rec, T, cfg):
    keep = lambda r: {k: v for k, v in r.items()
                      if k != "hidden" and not k.startswith("t_") and k != "decode_ms_per_tok"}
    r1, r2 = run_question(model, tok, rec, T, cfg), run_question(model, tok, rec, T, cfg)
    return {"identical": all(keep(x) == keep(y) for x, y in zip(r1, r2))}


def v9_residue(model, tok, rec, T, cfg):
    rows = run_question(model, tok, rec, T, cfg, orders=("aft",))
    r = next(x for x in rows if x["cond"] == "aft-E-EVI")["residue"]
    nxt, floor = sum(r["k_next"]) / len(r["k_next"]), max(r["pre_rel"])
    return {"k_next_mean": nxt, "pre_rel_max": floor, "ratio": nxt / max(floor, 1e-12)}


def judge(res, strict):
    v3 = res["V3"]
    if strict:
        out = {"V3": all(x["max_kv_diff"] < 1e-4 and x["margin_diff"] < 1e-3 and x["same_pred"]
                         for x in v3)}
    else:
        out = {"V3": sum(x["same_pred"] for x in v3) >= len(v3) - 1,
               "V1": all(x["max_diff"] == 0.0 for x in res["V1"]),
               "V2": sum(x["same_top1"] for x in res["V2"]) >= len(res["V2"]) - 1
                     and statistics.median(x["max_diff"] for x in res["V2"])
                     < max(0.25, 2 * statistics.median(x["noise_floor"] for x in res["V2"])),
               "V4_V5": True,              # asserts inside run_question; reaching here means PASS
               "V6": all(x["max_diff"] == 0.0 for x in res["V6"]),
               "V8": all(x["identical"] for x in res["V8"]),
               "V9": all(x["ratio"] >= 10 for x in res["V9"])}
    out["ALL_PASS"] = all(out.values())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--shortest", action="store_true")
    ap.add_argument("--strict", action="store_true")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--dtype")
    a = ap.parse_args()
    cfg = yaml.safe_load(open(f"configs/{a.model}.yaml"))
    out = f"results/{a.model}/bugcheck"
    os.makedirs(out, exist_ok=True)
    recs = [json.loads(l) for l in open(a.data)]
    if a.shortest:
        recs.sort(key=lambda r: sum(r["tok_len"].values()))
    recs = recs[: a.n]
    tok = AutoTokenizer.from_pretrained(cfg["path"])
    model = AutoModelForCausalLM.from_pretrained(
        cfg["path"], device_map=a.device,
        torch_dtype=getattr(torch, a.dtype or ("float32" if a.strict else cfg["dtype"])),
        attn_implementation="eager" if a.strict else "sdpa").eval()
    eos = model.generation_config.eos_token_id
    nl = model.config.num_hidden_layers
    rc = {"max_new_tokens": cfg["max_new_tokens"], "attn_diag": True, "alias_cap": 3,
          "hidden_layers": [nl // 4, nl // 2, 3 * nl // 4, nl]}
    tag = ("_strict" if a.strict else "") + (f"_{a.dtype}" if a.dtype else "")
    runlog.save(runlog.manifest(cfg, model, tok, a, rc, a.data), f"{out}/manifest{tag}.json")

    def prep(rec):
        T = tokenize_record(rec, tok)
        T["stop_ids"] = set(eos if isinstance(eos, list) else [eos])
        T["bridge"], T["aliases"] = [], {}
        return T

    res = {"V3": [v3_evidence_last(model, tok, r, prep(r), rc) for r in recs]}
    if not a.strict:
        res["V1"] = [v1_identity(model, r, prep(r)) for r in recs[:5]]
        res["V2"] = [v2_del_plain(model, r, prep(r)) for r in recs]
        res["V6"] = [v6_dkp_empty(model, r, prep(r)) for r in recs[:5]]
        res["V8"] = [v8_determinism(model, tok, r, prep(r), rc) for r in recs[:3]]
        res["V9"] = [v9_residue(model, tok, r, prep(r), rc) for r in recs[:10]]
    verdict = judge(res, a.strict)
    json.dump({"model": a.model, "strict": a.strict, "n": len(recs), "verdict": verdict,
               "results": res}, open(f"{out}/bugcheck{tag}.json", "w"), indent=1)
    print(json.dumps(verdict, indent=1))


if __name__ == "__main__":
    main()
