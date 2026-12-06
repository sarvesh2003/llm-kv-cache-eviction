# kvcache-deleted-vs-evicted

Deleted or Evicted? Does it matter how evidence goes missing from an LLM's KV cache? (CS6180 final project)

## Setup

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt && mkdir -p logs results
```

## Reproduce

```bash
./run_all.sh --local      # whole pipeline on the two tiny models (Gate 1)
./run_all.sh --analysis   # rebuild every table and figure from the main runs
```
