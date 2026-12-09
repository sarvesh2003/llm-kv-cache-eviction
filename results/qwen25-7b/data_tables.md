# Data tables: qwen25-7b

## Table D1. Filtering funnel

| Stage | N |
|---|---:|
| MuSiQue-Ans 2-hop items (dev + train sample) | 15,628 |
| Candidates (leak-free, length-matched layouts built) | 11,537 |
| Closed-book (whole question) not correct | 10,751 |
| Closed-book (hop-2 question) not correct | 9,043 |
| Full context correct (aft) | 974 |
| Full context correct (bef) | 551 |
| Final filtered set (shuffled, cap 600) | 551 |
| Analysis set (engine FULL correct in both orders) | 466 |

Candidate drop reasons: answer_in_question 93, leak_bridge 583, no_C_match 2329, no_DB_match 1079, too_few_distractors 7

## Table D2. Token lengths (filtered.jsonl, N = 551)

| Segment | Mean | SD |
|---|---:|---:|
| E | 105.4 | 45.3 |
| B | 102.9 | 49.7 |
| DB | 102.9 | 49.7 |
| C | 105.3 | 45.2 |
| 10 paragraphs | 1108.8 | 275.9 |
| whole prompt | 1215.7 | 277.0 |

len(B) - len(DB): {0: 551}
len(E) - len(C): {0: 524, 1: 16, 2: 8, 3: 3}

## Qualitative example candidates

### aft-E-EVI wrong, answer taken from the bridge (13 in the analysis set)
- `2hop__128436_368521` Q: In what county is the city containing KSTZ located? | gold: Warren County | bridge: Des Moines | pred: Des Moines | margin: -20.84133295413909
- `2hop__515667_13703` Q: What organization shares jurisdiction with the agency which National Center for the Analysis of Violent Crime is part of? | gold: DEA | bridge: FBI | pred: FBI | margin: -21.062322870895976

### aft-E-DEL "I don't know" (403 in the analysis set)
- `2hop__130410_85298` Q: How old do you have to be to drink with a parent in the state where WJWD is located? | gold: 18 - 20 | bridge: Wisconsin | pred: I don't know | margin: -71.81079895896664
- `2hop__46704_5225` Q: The person coming up with the cartesian coordinate system lived from what year to what year? | gold: 1596-1650 | bridge: René Descartes | pred: I don't know | margin: -16.701412603288134

### aft-E-EVI correct (27 in the analysis set)
- `2hop__677070_45731` Q: In which part of Utah will you find the birthplace of Helaman Ferguson? | gold: Salt Lake City metropolitan area | bridge: Salt Lake City | pred: Salt Lake City | margin: -11.25567789125546
- `2hop__591982_680902` Q: Jeff Durgan's birthplace is part of what county? | gold: Pierce County | bridge: Tacoma | pred: Tacoma, Washington is part of Pierce County. I don't know | margin: -2.5809189855372168

