import copy, hashlib, time
from contextlib import contextmanager
import torch
from transformers import DynamicCache
from src.prompts import assemble

ORDERS, TARGETS, METHODS = ("aft", "bef"), ("E", "C"), ("DEL", "DKP", "EVI")
CONDITIONS = [f"{o}-FULL" for o in ORDERS] + \
             [f"{o}-{t}-{m}" for o in ORDERS for t in TARGETS for m in METHODS]
assert len(CONDITIONS) == 14


def kv_pairs(cache):
    if hasattr(cache, "layers"):
        return [(l.keys, l.values) for l in cache.layers]
    return list(zip(cache.key_cache, cache.value_cache))


def kv_bytes_per_token(model):
    c = model.config
    hd = getattr(c, "head_dim", None) or c.hidden_size // c.num_attention_heads
    return 2 * c.num_hidden_layers * c.num_key_value_heads * hd * torch.finfo(model.dtype).bits // 8


def sha(ids):
    return hashlib.sha256(str(list(ids)).encode()).hexdigest()[:16]


@contextmanager
def timed(d, key):
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    yield
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    d[key] = d.get(key, 0.0) + 1000 * (time.perf_counter() - t0)


@torch.no_grad()
def forward(model, ids, pos, cache, last_only=True, hidden=False, attn=False):
    dev = model.device
    return model(input_ids=torch.tensor([ids], device=dev),
                 position_ids=torch.tensor([pos], device=dev),
                 past_key_values=cache, use_cache=True,
                 logits_to_keep=1 if last_only else 0,
                 output_hidden_states=hidden, output_attentions=attn)


def prefill(model, ids, pos):
    cache = DynamicCache()
    forward(model, ids, pos, cache)
    return cache


def evict(cache, s, e):
    if hasattr(cache, "layers"):
        for l in cache.layers:
            l.keys = torch.cat([l.keys[:, :, :s], l.keys[:, :, e:]], dim=2)
            l.values = torch.cat([l.values[:, :, :s], l.values[:, :, e:]], dim=2)
    else:
        for i in range(len(cache.key_cache)):
            k, v = cache.key_cache[i], cache.value_cache[i]
            cache.key_cache[i] = torch.cat([k[:, :, :s], k[:, :, e:]], dim=2)
            cache.value_cache[i] = torch.cat([v[:, :, :s], v[:, :, e:]], dim=2)
    return cache


def shifted_spans(spans, s, e):
    d, out = e - s, {}
    for r, (a, b) in spans.items():
        if (a, b) == (s, e):
            continue
        out[r] = (a, b) if b <= s else (a - d, b - d)
    return out


def rel(x, y):
    return ((x - y).norm() / y.norm().clamp_min(1e-12)).item() if y.numel() else 0.0


def residue_stats(evi, dkp, s, n_next):
    out = {k: [] for k in ("k_next", "v_next", "k_rest", "v_rest", "pre_rel")}
    out["pre_maxdiff"] = 0.0
    nx, rs = slice(s, s + n_next), slice(s + n_next, None)
    for (k1, v1), (k2, v2) in zip(kv_pairs(evi), kv_pairs(dkp)):
        k1, v1, k2, v2 = k1.float(), v1.float(), k2.float(), v2.float()
        out["k_next"].append(rel(k1[:, :, nx], k2[:, :, nx]))
        out["v_next"].append(rel(v1[:, :, nx], v2[:, :, nx]))
        out["k_rest"].append(rel(k1[:, :, rs], k2[:, :, rs]))
        out["v_rest"].append(rel(v1[:, :, rs], v2[:, :, rs]))
        a = torch.cat([k1[:, :, :s], v1[:, :, :s]], -1)
        b = torch.cat([k2[:, :, :s], v2[:, :, :s]], -1)
        out["pre_rel"].append(rel(a, b))
        if s:
            out["pre_maxdiff"] = max(out["pre_maxdiff"], (a - b).abs().max().item())
    return out


def attn_mass(model, cache, suffix, q_start, roles):
    c = copy.deepcopy(cache)
    out = forward(model, suffix, list(range(q_start, q_start + len(suffix))), c, attn=True)
    first = min(a for a, _ in roles.values())
    res = {r: [] for r in roles}
    res["prefix"], res["question"] = [], []
    for att in out.attentions:
        w = att[0, :, -1, :].float().mean(0)
        res["prefix"].append(w[:first].sum().item())
        for r, (a, b) in roles.items():
            res[r].append(w[a:b].sum().item())
        res["question"].append(w[w.shape[0] - len(suffix):].sum().item())
    del c, out
    return {k: [round(x, 5) for x in v] for k, v in res.items()}


def score(model, cache, first_lp, cont, start):
    lps = [first_lp[cont[0]].item()]
    if len(cont) > 1:
        c = copy.deepcopy(cache)
        lg = forward(model, cont[:-1], list(range(start, start + len(cont) - 1)), c,
                     last_only=False).logits[0].float()
        lp = torch.log_softmax(lg, -1)
        lps += lp[torch.arange(len(cont) - 1, device=lp.device),
                  torch.tensor(cont[1:], device=lp.device)].tolist()
        del c
    return lps


def greedy(model, tok, cache, first_lp, start, stop_ids, max_new):
    ids, lps, pos, lp, stop = [], [], start, first_lp, "max_new"
    for _ in range(max_new):
        nxt = int(lp.argmax())
        if nxt in stop_ids:
            stop = "eos"
            break
        ids.append(nxt)
        lps.append(round(lp[nxt].item(), 4))
        if "\n" in tok.decode([nxt]):
            stop = "newline"
            break
        lp = torch.log_softmax(forward(model, [nxt], [pos], cache).logits[0, -1].float(), -1)
        pos += 1
    raw = tok.decode(ids, skip_special_tokens=True)
    return {"pred": raw.split("\n")[0].strip(), "pred_raw": raw, "gen_ids": ids,
            "gen_lps": lps, "n_gen": len(ids), "stop_reason": stop}


def finish(model, tok, cache, q_start, T, roles, cfg):
    r, tm, n = {}, {}, len(T["suffix"])
    if cfg["attn_diag"] and roles:
        with timed(tm, "t_attn_ms"):
            r["attn_mass"] = attn_mass(model, cache, T["suffix"], q_start, roles)
    with timed(tm, "t_append_ms"):
        out = forward(model, T["suffix"], list(range(q_start, q_start + n)), cache, hidden=True)
    first_lp = torch.log_softmax(out.logits[0, -1].float(), -1)
    r["hidden"] = torch.stack([out.hidden_states[i][0, -1] for i in cfg["hidden_layers"]]).half().cpu()
    del out
    top = first_lp.topk(10)
    r["first_topk"] = [[int(i), round(float(v), 4)] for v, i in zip(top.values, top.indices)]
    r["first_entropy"] = round(float(-(first_lp.exp() * first_lp).sum()), 5)
    a0 = q_start + n
    with timed(tm, "t_score_ms"):
        r["lp_gold_tok"] = score(model, cache, first_lp, T["gold"], a0)
        r["lp_idk_tok"] = score(model, cache, first_lp, T["idk"], a0)
        r["lp_bridge"] = sum(score(model, cache, first_lp, T["bridge"], a0)) if T["bridge"] else None
        r["lp_aliases"] = {al: sum(score(model, cache, first_lp, ids, a0))
                           for al, ids in T["aliases"].items() if ids}
    r["lp_gold"], r["lp_idk"] = sum(r["lp_gold_tok"]), sum(r["lp_idk_tok"])
    r["margin"] = r["lp_gold"] - r["lp_idk"]
    r["lp_alias_best"] = max([r["lp_gold"], *r["lp_aliases"].values()])
    with timed(tm, "t_decode_ms"):
        r.update(greedy(model, tok, cache, first_lp, a0, T["stop_ids"], cfg["max_new_tokens"]))
    r["decode_ms_per_tok"] = round(tm["t_decode_ms"] / max(r["n_gen"], 1), 2)
    r.update({k: round(v, 2) for k, v in tm.items()}, q_start_pos=q_start, suffix_len=n)
    r.setdefault("t_attn_ms", 0.0)
    return r


def run_question(model, tok, rec, T, cfg, orders=ORDERS):
    rows, bpt = [], kv_bytes_per_token(model)
    for o in orders:
        lay = rec["layouts"][o]
        ids, spans = assemble(T["prefix"], T["paras"], lay)
        L, tm = len(ids), {}
        with timed(tm, "full"):
            full = prefill(model, ids, list(range(L)))
        base = {"order": o, "ctx_len": L, "kv_len_before": L,
                "spans": {k: list(v) for k, v in spans.items()}}
        for t in TARGETS:
            s, e = spans[t]
            kept, tt = ids[:s] + ids[e:], {}
            with timed(tt, "evi"):
                evi = evict(copy.deepcopy(full), s, e)
            assert all(k.shape[2] == len(kept) for k, _ in kv_pairs(evi))          # V5
            with timed(tt, "dkp"):
                dkp = prefill(model, kept, list(range(s)) + list(range(e, L)))
            with timed(tt, "del"):
                dele = prefill(model, kept, list(range(len(kept))))
            nxt = lay[lay.index(t) + 1]
            res = residue_stats(evi, dkp, s, spans[nxt][1] - spans[nxt][0])
            res["next_role"] = nxt
            roles = shifted_spans(spans, s, e)
            for m, cache, q0, pre in (("EVI", evi, L, tm["full"] + tt["evi"]),
                                      ("DKP", dkp, L, tt["dkp"]),
                                      ("DEL", dele, len(kept), tt["del"])):
                assert q0 == (len(kept) if m == "DEL" else L)                       # V4
                r = finish(model, tok, cache, q0, T, roles, cfg)
                r.update(base, cond=f"{o}-{t}-{m}", target=t, method=m,
                         removed_span=[s, e], removed_len=e - s, kv_len_after=len(kept),
                         kv_retained_frac=round(len(kept) / L, 5), kv_bytes=len(kept) * bpt,
                         pos_gap=0 if m == "DEL" else e - s, t_prefill_ms=round(pre, 2),
                         ctx_sha=sha(kept))
                if m == "EVI":
                    r["residue"] = res
                rows.append(r)
            del evi, dkp, dele
        r = finish(model, tok, full, L, T, dict(spans), cfg)   # FULL last: it consumes the cache
        r.update(base, cond=f"{o}-FULL", target=None, method="FULL", removed_span=None,
                 removed_len=0, kv_len_after=L, kv_retained_frac=1.0, kv_bytes=L * bpt,
                 pos_gap=0, t_prefill_ms=round(tm["full"], 2), ctx_sha=sha(ids))
        rows.append(r)
        del full
    return rows
