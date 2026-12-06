import hashlib, json, os, platform, socket, subprocess, sys, time, uuid
import torch, transformers
from src import stubs as prompts


def now():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _cmd(*args):
    try:
        return subprocess.run(list(args), capture_output=True, text=True, timeout=60).stdout.strip()
    except Exception:
        return None


def _snapshot(model_id):
    try:
        from huggingface_hub import try_to_load_from_cache
        p = try_to_load_from_cache(model_id, "config.json")
        return p.split("/snapshots/")[1].split("/")[0] if isinstance(p, str) else None
    except Exception:
        return None


def manifest(cfg, model, tok, args, run_cfg, data_path):
    cuda = torch.cuda.is_available()
    return {
        "run_id": time.strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:6],
        "started_utc": now(), "argv": sys.argv, "args": vars(args),
        "config": cfg, "run_cfg": run_cfg,
        "git_commit": _cmd("git", "rev-parse", "HEAD"),
        "git_dirty": bool(_cmd("git", "status", "--porcelain")),
        "model_id": cfg["path"],
        "model_revision": getattr(model.config, "_commit_hash", None) or _snapshot(cfg["path"]),
        "tokenizer_class": type(tok).__name__,
        "dtype": str(model.dtype), "attn_impl": model.config._attn_implementation,
        "n_layers": model.config.num_hidden_layers,
        "n_kv_heads": model.config.num_key_value_heads,
        "torch": torch.__version__, "transformers": transformers.__version__,
        "cuda": torch.version.cuda, "python": platform.python_version(),
        "gpu": torch.cuda.get_device_name(0) if cuda else "cpu",
        "gpu_mem_gb": round(torch.cuda.get_device_properties(0).total_memory / 2**30, 1) if cuda else 0,
        "host": socket.gethostname(), "runpod_pod_id": os.environ.get("RUNPOD_POD_ID"),
        "data_path": data_path, "data_sha256": sha256_file(data_path),
        "prompts": {k: getattr(prompts, k)
                    for k in ("INSTRUCTION", "PARA_FMT", "QUESTION_FMT", "IDK_STRING")},
    }


def save(man, path):
    with open(path, "w") as f:
        json.dump(man, f, indent=2, default=str)


def start(out_dir, cfg, model, tok, args, run_cfg, data_path):
    man = manifest(cfg, model, tok, args, run_cfg, data_path)
    save(man, f"{out_dir}/manifest.json")
    with open(f"{out_dir}/env.txt", "w") as f:
        f.write(_cmd(sys.executable, "-m", "pip", "freeze") or "")
    return man


def finish(out_dir, man):
    path = f"{out_dir}/raw.jsonl"
    rows = sum(1 for _ in open(path)) if os.path.exists(path) else 0
    man.update(finished_utc=now(), raw_rows=rows, raw_sha256=sha256_file(path) if rows else None)
    save(man, f"{out_dir}/manifest.json")


class GpuMonitor:
    def __init__(self, out_dir, every=30):
        self.p = None
        try:
            self.f = open(f"{out_dir}/gpu_log.csv", "a")
            self.p = subprocess.Popen(
                ["nvidia-smi", "--query-gpu=timestamp,name,memory.used,memory.total,"
                 "utilization.gpu,temperature.gpu,power.draw,clocks.sm", "--format=csv",
                 "-l", str(every)], stdout=self.f, stderr=subprocess.DEVNULL)
        except OSError:
            self.p = None

    def stop(self):
        if self.p:
            self.p.terminate()
