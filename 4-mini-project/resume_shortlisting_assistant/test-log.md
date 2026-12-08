# Test Log

Only results that were actually observed are recorded here. Everything else is marked **Pending**.

## A. Offline tests (fake Groq client, no live API)

- **Date:** 2026-12-08
- **Command:** `python test_offline.py`
- **Environment:** Python 3.12.3, pandas 3.0.6. `streamlit` and `groq` were **not installed** in this environment, so `test_offline.py` used small stand-ins for them. The Streamlit UI was therefore **not executed**.
- **Result:** 25 of 25 passed. `python -m py_compile app.py test_offline.py` also passed.
- **What this proves:** validation, filtering, AI-response validation, ranking, tie handling, identical-profile caching and the contents of outgoing requests behave as designed **against a fake client**.
- **What this does not prove:** real model output quality, JSON validity from Groq, score consistency, UI behaviour, or deployment.

## B. Scenario checklist

| # | Scenario | Expected | Offline logic test | Live app test |
|---|---|---|---|---|
| 1 | Valid sample CSV | Data preview | Pass (loads, 40 rows) | Pending |
| 2 | Empty CSV | Error | Pass | Pending |
| 3 | Missing column | Error | Pass | Pending |
| 4 | Personal columns (name, gender, age, photo) | Reject | Pass | Pending |
| 5 | Invalid experience | Reject | Pass | Pending |
| 6 | Duplicate ID | Reject | Pass | Pending |
| 7 | Empty JD | Warning | Not covered (UI) | Pending |
| 8 | JD without clear skills | Warning | Not covered (UI) | Pending |
| 9 | Experience filter | Correct rows | Pass | Pending |
| 10 | Degree filter | Correct rows | Pass | Pending |
| 11 | No eligible candidates | Warning, skip evaluation | Pass (filter returns empty) | Pending |
| 12 | API failure | Error / excluded + reported | Pass (fake errors) | Pending |
| 13 | Invalid AI JSON / score | Reject that evaluation | Pass (fake bad outputs) | Pending |
| 14 | Valid JD, ranked results | Ranked table | Pass (fake client) | Pending |
| 15 | Candidate comparison | Two results shown | Not covered (UI) | Pending |
| 16 | Identical profiles (C-039, C-040) | Same score within a run | Pass (cache) | Pending |
| 17 | Same profile, independent runs | Compare score stability | Not applicable offline | Pending |

## C. Live test record (fill in after running with a real key)

Run at least 10 of the scenarios above on the live app. Record real outcomes only.

| Test | Input | Observed result | Pass / Fail | Notes |
|---|---|---|---|---|
| | | | | |

## D. Prompt improvement (pending)

1. In the sidebar, select `candidate_scoring_v1_baseline.txt`. Run the same JD and filters 3 times. Record: number of failed evaluations, score of 3–5 chosen candidates in each run, and whether matched/missing skills are supported by the profile.
2. Select `candidate_scoring.txt` (explicit rubric, evidence rules, strict schema). Repeat with identical inputs.
3. Compare JSON validity, evidence quality and score variation.

| Metric | Baseline prompt | Improved prompt |
|---|---|---|
| Failed evaluations (per run) | _pending_ | _pending_ |
| Score spread for the same candidate across runs | _pending_ | _pending_ |
| Gap between AI score and "Rubric check (Python)" | _pending_ | _pending_ |
| Unsupported matched skills found on manual review | _pending_ | _pending_ |

**Outcome:** _not yet established._

## E. Deployment

**Live app link:** _pending_
