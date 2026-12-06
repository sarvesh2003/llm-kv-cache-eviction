# Data tables: llama31-8b

## Table D1. Filtering funnel

| Stage | N |
|---|---:|
| MuSiQue-Ans 2-hop items (dev + train sample) | 8,252 |
| Candidates (leak-free, length-matched layouts built) | 6,173 |
| Closed-book (whole question) not correct | 5,717 |
| Closed-book (hop-2 question) not correct | 4,237 |
| Full context correct (aft) | 952 |
| Full context correct (bef) | 709 |
| Still passing after the grader fix (pre-freeze regrade) | 697 |
| Final filtered set (shuffled, cap 600) | 600 |

Candidate drop reasons: answer_in_question 55, leak_bridge 316, no_C_match 1175, no_DB_match 529, too_few_distractors 4

## Table D2. Token lengths (filtered.jsonl, N = 600)

| Segment | Mean | SD |
|---|---:|---:|
| E | 105.5 | 51.6 |
| B | 96.0 | 46.6 |
| DB | 96.0 | 46.6 |
| C | 105.5 | 51.5 |
| 10 paragraphs | 1089.0 | 254.4 |
| whole prompt | 1202.7 | 255.3 |

len(B) - len(DB): {0: 600}
len(E) - len(C): {0: 584, 1: 7, 2: 5, 3: 4}
