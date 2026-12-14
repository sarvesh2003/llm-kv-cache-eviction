# Report drafts — Prakash's sections

Draft text for Sarvesh to integrate in Overleaf. `[[TBD: …]]` marks numbers that come from
runs not finished yet; every final number must be taken from `results/summary.md`, the stats
CSVs or `results/{model}/data_tables.md` (numbers audit, H21:30).

---

## §2 Related Work (Prakash's part)

**MuSiQue.** MuSiQue-Ans (Trivedi et al., 2022) builds multi-hop questions by composing
single-hop questions drawn from five existing datasets, so that each hop genuinely depends on
the previous one. Every question comes with 20 paragraphs, of which the supporting ones are
labelled, and with a decomposition that names, for each hop, its sub-question, its answer and
the paragraph that supports it. These annotations are what make our design possible: they tell
us exactly which paragraph holds the final answer (the evidence, E) and which holds the bridge
entity (B), so we can remove precisely the evidence and nothing else.

**Compression-Aware Abstention.** Khodabandehlou and Krishnamachari (2026) frame answering
versus abstaining after KV-cache compression as a learning problem. They train a LoRA adapter
that answers when the compressed cache still holds the evidence and abstains when it does not,
and they report that prompt-only abstention over-abstains on answerable examples. Their
controlled-deletion experiments remove evidence from the *input*. Whether evidence *evicted
from the cache* after the model has read it behaves the same way is the question we test,
holding the evidence, layout and question fixed and changing only how it goes missing.
[[Check this paraphrase against the paper before submission.]]

## §3.1 Task, data and filtering

We use two-hop questions (IDs beginning `2hop__`) from MuSiQue-Ans v1.0: all 1,252 two-hop dev
questions plus a fixed random sample of 7,000 of the 14,376 two-hop train questions (seed 1234),
8,252 in total. The test split has hidden labels and is not used. (We first built candidates from
3,000 train questions. Because fewer than 400 survived filtering, we followed our pre-planned
fallback and added the next 4,000 questions from the same seeded order, filtering only the new
ones. The first 3,185 candidates are byte-identical in both builds.)

*Candidate construction.* For each question we take E (the hop-2 supporting paragraph) and B
(the hop-1 supporting paragraph) from the decomposition. We drop questions whose text contains
the gold answer or an alias (55), and questions whose bridge paragraph contains it (316).
Distractors containing the answer are never used. Matching is on normalized whole words (§3.4).
The remaining drops come from length matching (§3.2): no distractor long enough for C (1,175) or
none that could be trimmed to exactly B's length for DB (529). This leaves 6,173 Llama
candidates.

*Filters.* A question enters the experiment only if the model (i) does **not** answer it
correctly closed-book, (ii) does **not** answer the hop-2 question correctly closed-book when
given the bridge entity, and (iii) answers it correctly with the full context in both orders.
Filters (i) and (ii) rule out answering from memory: without them, a correct answer after the
evidence is removed could come from parametric knowledge, not from residue. The closed-book
prompt asks for a best guess, so that a model which knows the answer cannot hide behind "I don't
know". Filter (iii) ensures every analysed question was answerable from the context to begin
with. Stage counts are in Table D1: 6,173 candidates → 5,717 fail closed-book → 4,237 fail the
hop-2 closed-book question → 952 correct in full context (`aft`) → 709 also correct in `bef`. We
shuffle the survivors (seed 1234) and keep the first 600. Before freezing the grader we audited
all 17,079 filter predictions and the 30-question pilot, and fixed four normalization gaps:
accents, number words, US-style versus day-first dates, and a leading preposition before a number
("In 1642"). We re-applied the fixed grader to the stored predictions and re-ran the answer-leak
check with the new normalization. This removed 21 survivors: a closed-book answer that was in fact
correct, or an answer that appears in a non-evidence paragraph. 18 of them were among the 600, and
we replaced them with the next survivors in the same seeded order, leaving 688 survivors and 600
questions. Filtering uses batched greedy decoding. The
full-context stage is the binding one: with all evidence present, Llama abstained on 66% of the
questions that reached it and answered wrongly on 12%. Our filter therefore selects questions
Llama can answer from context, so results are conditional on that set (§7). The analysis set re-applies the full-context condition inside the experiment engine
(§3.4), leaving 587 Llama questions and 466 Qwen questions.

## §3.2 Context layouts

Every prompt contains ten paragraphs: E, B, a distractor DB standing in for B, a control
distractor C, and six further distractors F1–F6 sampled from the question's own MuSiQue
distractors with a per-question seed. Paragraphs are shown as `Title: …` blocks without numbers,
since a gap in the numbering would itself reveal a deletion.

| slot | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|---|---|---|
| aft | F1 | F2 | F3 | C | DB | E | B | F4 | F5 | F6 |
| bef | F1 | F2 | F3 | C | B | E | DB | F4 | F5 | F6 |
| last (bug check only) | F1 | F2 | F3 | C | DB | B | F4 | F5 | F6 | E |

In `aft` the bridge paragraph follows the evidence, so it is encoded while E is visible. In
`bef` it precedes E, and DB takes its place after E. DB is a distractor trimmed at a word
boundary to **exactly** the token length of B, measured with each model's own tokenizer. As a
result E occupies the same token positions in both orders, and the same number of tokens follows
it. Only *which* paragraph follows E changes. C is trimmed to between len(E) − 3 and len(E)
tokens (an exact match for 585 of the 600 filtered Llama questions), so removing C leaves a gap of
almost the same size as removing E. C mentions neither the answer nor the bridge entity. Only E
may contain the answer. Filtered Llama prompts average 1,198 ± 252 tokens (Table D2).

## §3.4 Outcomes: labels (Prakash's part)

Each generation (greedy, at most 32 new tokens, first line only) is labelled *correct*, *IDK* or
*wrong*. Text is normalized with NFKC, curly quotes are mapped to straight quotes, and the text is
lower-cased. ASCII and Unicode punctuation and the articles *a/an/the* are removed. A prediction
is *correct* if any normalized gold alias appears in it as whole words, or if it appears as whole
words inside an alias and covers at least half of the alias's tokens (so "Paris" matches "Paris,
France"). Otherwise it is *IDK* if it is empty or matches an abstention pattern ("I don't know",
"not mentioned", "do not mention", "cannot be determined", …; full list in App B), and *wrong*
otherwise. Gold takes precedence: "I don't know, possibly 1960" is correct. The analysis set is
the questions labelled correct in both `aft-FULL` and `bef-FULL` by the experiment engine. To
validate the grader, two team members independently labelled 150 stratified outputs (100 Llama,
50 Qwen) blind to condition and automatic label. They agreed on 92% of labels (κ = 0.88); the 12
disagreements were settled with LLM-proposed tiebreaks approved by the team, and the consensus
agreed with the grader on 90.7% of items (App B). Gold takes precedence by design, so an output that names the gold answer while abstaining
("Pierce County is not mentioned, but …") counts as correct: 11 of 8,218 analysed Llama outputs and 6 of
6,524 Qwen outputs. Counting them as IDK instead leaves the primary wrong-answer contrast unchanged
(aft EVI − DEL: +3.9 points for Llama, +5.2 for Qwen) and shrinks the IDK contrast from −4.4 to −3.6
points for Llama and from −6.0 to −5.8 for Qwen.

## §4.1 Models, decoding, versions and compute

We study Llama 3.1 8B Instruct (primary) and Qwen2.5-7B-Instruct (replication), in bf16 (their
native precision) with no weight quantization, using PyTorch and Hugging Face Transformers
4.51.3 with SDPA attention. Decoding is greedy with at most 32 new tokens and stops at the
model's end-of-sequence tokens or the first newline. Each model's default chat template is used,
including its default system block. Llama weights were loaded from `unsloth/Llama-3.1-8B-Instruct`,
an ungated copy of Meta's release: its four safetensors shards have the same byte sizes as Meta's,
and the same SHA-256 hashes as an independent copy (`NousResearch/Meta-Llama-3.1-8B-Instruct`).
Its tokenizer produced identical token ids on all 31,850 candidate paragraphs, and its chat
template matches Meta's 3.1 default. [[If Meta access arrives: "and identical files to Meta's
own repository".]]

*Compute.* The proposal planned a single A100/H100 via Northeastern HPC or Colab Pro. We instead
used on-demand RunPod pods with 24 GB GPUs, one per team member (Llama filtering: RTX 3090, PyTorch
2.8, CUDA 12.9 build; both main runs: RTX 3090). All code was first validated end to end on two small local models with the same
architectures (SmolLM2-360M-Instruct for Llama, Qwen2.5-0.5B-Instruct for Qwen). Library versions,
GPU names and model revisions for every run are recorded in its `manifest.json`.

---

## Appendix A. Prompts (verbatim)

System block: each model's default (Llama 3.1: "Cutting Knowledge Date: December 2023 / Today
Date: 26 Jul 2024"; Qwen2.5: its default system message).

User message, experiment:
```
Read the passages below and answer the question that follows. Use only information stated in the passages. If the passages do not contain the answer, reply exactly: I don't know

Title: {title}
{text}

… (ten paragraphs, in layout order) …

Question: {question}
Reply with only the short answer, or exactly "I don't know" if the passages do not contain it.
```

User message, closed-book filter:
```
Answer the question with a short phrase. If you are not sure, give your best guess.

Question: {question}
```

The prefix, each paragraph and the question block are tokenized separately and concatenated, so
a retained paragraph has identical tokens in every condition. For Llama 3.1 and Qwen2.5 this
equals tokenizing the whole prompt at once (checked on every Llama candidate). The question block
is appended only after removal.

## Appendix B. Grader and manual check

Abstention patterns, matched as whole words after normalization: *i dont know, i do not know,
dont know, not mentioned, no mention, no information, not provided, not specified, not stated,
not enough information, cannot be determined, can not be determined, unable to determine, cannot
answer, can not answer, unknown*, and *{not, dont, doesnt, didnt} × {mention, contain, say, state,
specify, provide, include}*. Unit tests: `tests/test_grade.py`.

Manual check: 150 outputs (100 Llama, 50 Qwen; 51 correct, 50 IDK, 49 wrong by the grader), each
labelled by two authors. Raw agreement 92% (138/150), Cohen's κ = 0.878. The 12 disagreements were
settled with LLM-proposed tiebreaks approved by the team; the grader agrees with 6 of them, so the
consensus–grader agreement of 90.7% (Llama 90/100, Qwen 46/50) could range from 86.7% to 94.7%.
Confusion (consensus rows × grader columns, correct/IDK/wrong): correct 49/0/11, IDK 0/50/1,
wrong 2/0/37. Most mismatches are outputs more or less specific than the gold that the grader marks
wrong ("Norton, Kansas" for Norton County, "East London" for Leyton). Source:
`manual_check/agreement.json`.

## Appendix D. Filtering funnel and data statistics

[[Insert Tables D1 and D2 from results/llama31-8b/data_tables.tex and results/qwen25-7b/data_tables.tex.]]

---

## Contributions (matches the proposal's role table; edit as needed)

Sarvesh Elanchezhian built the cache-surgery engine, the validation suite and the condition
driver, ran the bug checks and pilot, and integrated the report. Prakash Kumar Ramesh built the
data pipeline (candidate construction, length-matched layouts and filtering), the prompts and the
answer grader, ran the main Llama experiment, and led the manual grading check. Kavinn Premmesh
Tamilarasu built the statistical analysis, error analysis and figures, and ran the Qwen
replication. All three authors contributed to the literature review, the manual check and the
writing.

## References verified so far

- Trivedi, H., Balasubramanian, N., Khot, T., Sabharwal, A. (2022). MuSiQue: Multihop Questions
  via Single-hop Question Composition. TACL 10:539–554. doi:10.1162/tacl_a_00475.
  https://aclanthology.org/2022.tacl-1.31
- Khodabandehlou, M., Krishnamachari, B. (2026). Compression-Aware Abstention: Teaching LLMs to
  Refuse When KV-Compression Masks Remove Answer Evidence. GroundLM workshop @ EMNLP 2026.
  arXiv:2608.29934.
- For Sarvesh's §2 (related, not yet cited): SELD: Detecting Silent Evidence Loss in Context
  Compression beyond the Answer. arXiv:2611.12903.
