# Llama 3.1 8B timing run (10 questions)

Engine: `sarvesh/engine` at 48f284b, run on Prakash's RunPod pod (RTX 3090, bf16, SDPA) with a
pod-only config pointing at `unsloth/Llama-3.1-8B-Instruct`. All diagnostics on.
Data: first 10 questions of `data/llama31-8b/filtered.jsonl`.

The run was named `timing_full` on the pod (see `manifest.json` argv); it was copied here as
`timing`. `tensors/` is not committed. A second 5-question run with `--no-attn-diag` was used only
for timing (`logs/pod_timing_nodiag.log`).

- 8.8 s/question mean (7.0-11.7), peak 16.5 GB; 7.7 s/question without the attention diagnostic
- `validate_rows`: PASS, 140 rows, no errors
- graded with `python -m src.grade --model llama31-8b --run timing`
