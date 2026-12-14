# Deleted or Evicted? Does It Matter How Evidence Goes Missing from an LLM's KV Cache?

CS6180 Final Project (Team 12): Sarvesh Elanchezhian, Prakash Kumar Ramesh, Kavinn Premmesh Tamilarasu.

When the same evidence paragraph is missing from a model's context, does it matter whether it was
**deleted** from the prompt or **evicted** from the KV cache after the model read it? We remove the
evidence three ways on two-hop MuSiQue questions:

| Method | What happens | Position gap | Residue |
|---|---|:-:|:-:|
| `DEL` | deleted from the prompt, positions renumbered | no | no |
| `DKP` | deleted from the prompt, original positions kept | yes | no |
| `EVI` | whole prompt read, then the evidence's KV entries evicted from every layer and head | yes | yes |

so that `EVI - DEL` (total) = `EVI - DKP` (residue) + `DKP - DEL` (gap). Each question runs under 14
conditions (bridge paragraph after/before the evidence x evidence or an unrelated control removed x
three methods, plus full-context baselines) on Llama 3.1 8B Instruct and Qwen2.5-7B-Instruct (bf16).

**Result.** For both models, evicting the evidence gives more wrong answers and fewer "I don't know"
answers than deleting it, and the difference comes from residue, not the position gap
(Llama: residue +4.1 pts [1.7, 6.5], gap -0.2; Qwen: residue +5.8 pts [3.0, 8.6], gap -0.6).
All numbers: [`results/summary.md`](results/summary.md); pre-registered verdicts:
[`results/verdicts.md`](results/verdicts.md); figures: [`figures/`](figures/); final report:
[`report/Report.pdf`](report/Report.pdf).

## Repository layout

```
configs/            model configs (Llama 3.1 8B, Qwen2.5-7B, and the tiny test models SmolLM2-360M, Qwen2.5-0.5B)
data/{model}/       candidates and filtered question sets with filter logs (data/raw/ holds MuSiQue, not committed)
src/
  prompts.py        prompt template and per-segment tokenization
  data_build.py     MuSiQue 2-hop -> candidate records (evidence, bridge, control, distractors, layouts)
  filter.py         closed-book / hop-2 / full-context filtering (cap 600 per model)
  regrade_filter.py re-applies the frozen grader to stored filter predictions
  surgery.py        KV-cache surgery: prefill, eviction, deletion with kept positions, scoring
  run_conditions.py runs the 14 conditions per question (resumable, full logging)
  runlog.py         run manifests, GPU monitoring, checksums
  validate_rows.py  schema and integrity check of a run folder
  bugcheck.py       validation suite V1-V9 (e.g. evidence-last EVI == DKP)
  grade.py          answer normalization and correct / I-don't-know / wrong labels
  error_analysis.py source of each wrong answer (bridge, distractor, evidence text, nowhere)
  stats.py          pre-registered statistics: exact McNemar, Holm, paired bootstrap CIs, verdicts, summary.md
  figures.py        Fig 2 (outcomes), Fig 3 (residue vs gap), Fig 5 (error sources)
  analysis.py       Fig 1 (methods), Fig 4 (margins), Fig 6 and exploratory diagnostics
  data_tables.py    appendix tables D1 (filtering funnel) and D2 (token lengths)
  manual_sheet.py   blinded manual-grading sheets and agreement
  make_mock.py      synthetic graded data with planted effects (tests the statistics)
  stretch.py        kvpress / KV-quantization runner (stretch goal, not run; needs kvpress)
results/{model}/{run}/  raw.jsonl, graded.jsonl, diag.jsonl, manifest.json, progress.csv, stats/, analysis/
manual_check/       blinded grading sheets (3 raters), tiebreaks and agreement.json
report/             final report (NeurIPS 2026 LaTeX source, tables, figures, Report.pdf)
logs/               filtering and timing logs from the pods
pod/                scripts used on the RunPod GPU pods (setup, filtering, checks, main runs)
scripts/            collect.sh (validate + checksum + bundle a run), autosave.sh
tests/              unit tests (prompts, grader, data build, statistics, error analysis, Qwen template checks)
run_all.sh          end-to-end entry points (see below)
```

## Setup

Python 3.12 (3.11 also works):

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

The 7-8B models need one GPU with 24 GB (bf16, about 16 GB peak). Analysis, figures and tests run on
CPU. MuSiQue v1.0 comes from the official release (https://github.com/StonyBrookNLP/musique); put
`musique_ans_v1.0_dev.jsonl` and `musique_ans_v1.0_train.jsonl` in `data/raw/`.

## How it was run

All GPU work ran on **RunPod** cloud pods, one 24 GB GPU per pod (RTX 3090, RTX 4090, A40), using the
scripts in `pod/`. The code was frozen at tag `v1.0-frozen` before the main runs.

| Run | GPU | Size | Time |
|---|---|---|---|
| Llama 3.1 8B main run | RTX 3090 | 600 questions x 14 conditions | 84 min |
| Qwen2.5-7B main run | RTX 3090 | 551 questions x 14 conditions | 67 min |

Per model, in order (Llama shown; Qwen uses `qwen25-7b` and `--tokenizer Qwen/Qwen2.5-7B-Instruct`):

```bash
python -m src.data_build --tokenizer unsloth/Llama-3.1-8B-Instruct --out data/llama31-8b/candidates.jsonl --n_train 7000
python -m src.filter --model llama31-8b --cands data/llama31-8b/candidates.jsonl --out data/llama31-8b/filtered.jsonl
python -m src.bugcheck --model llama31-8b --data data/llama31-8b/filtered.jsonl --n 30
python -m src.run_conditions --model llama31-8b --data data/llama31-8b/filtered.jsonl --run main
scripts/collect.sh llama31-8b main
```

Both question sets were filtered in two rounds (`--add-round` filters only new candidates and merges
them with the earlier survivors); the Qwen candidates were built with `--n_train 19938` and gave 551
questions. Then, on any machine:

```bash
./run_all.sh --analysis   # grade -> error analysis -> statistics -> figures, for both models
```

This rebuilds `results/*/main/graded.jsonl`, `results/*/main/stats/`, `results/summary.md`,
`results/verdicts.md` and `figures/` from the committed raw outputs; the labels and statistics
tables reproduce byte for byte.
`python -m src.analysis --models llama31-8b qwen25-7b --run main` draws Figs 1, 4 and 6 and writes the
exploratory tables in `results/*/main/analysis/`; its last step, `representation.csv`, needs the
hidden-state tensors from the run bundles.
`./run_all.sh --local` runs the whole pipeline on the two tiny models (no large GPU needed).
`python -m pytest tests` runs the unit tests. Model weights, hidden-state tensors and run bundles
are not committed.

## Libraries

Exact versions used for both main runs (Python 3.12.3, CUDA 12.9), pinned in `requirements.txt`:

| Package | Version | Package | Version |
|---|---|---|---|
| torch | 2.8.0 | numpy | 2.5.4 |
| transformers | 4.51.3 | pandas | 3.1.2 |
| tokenizers | 0.21.4 | scipy | 1.18.1 |
| accelerate | 1.16.0 | statsmodels | 0.15.0 |
| safetensors | 0.8.0 | matplotlib | 3.11.2 |
| huggingface_hub | 0.36.2 | Jinja2 | 3.1.6 |
| hf_transfer | 0.1.9 | PyYAML | 6.0.4 |
| tqdm | 4.70.1 | pytest | 9.2.0 |

## Team

- **Sarvesh Elanchezhian**: KV-cache surgery engine, validation suite, run logging, margins and diagnostics.
- **Prakash Kumar Ramesh**: MuSiQue data pipeline, prompts, answer grader, Llama filtering and main run.
- **Kavinn Premmesh Tamilarasu**: Qwen replication, statistics, error analysis, Figs 2/3/5.
