# System Design — Resume Shortlisting Assistant (AI-12)

_Design document carried over from the Prompt 2 (System Design Mentor) stage. The implementation in `app.py` follows this design; deviations are listed at the end of this file._

## 1. Project Goal and Requirements Checklist

A Generative AI application that ranks anonymous candidate profiles against a job description and explains each match. It supports recruiters and HR teams; final hiring decisions remain with humans.

**Users:** Recruiters, HR professionals and hiring managers.

**Inputs:** Candidate CSV, job description, minimum experience and required degree.

**Outputs:** Must-have and nice-to-have skills, match score (0–100), matched and missing skills, two-line justification, ranked shortlist and side-by-side comparison.

**Mandatory requirements (design checklist, not test results):**
- [ ] Upload CSV with Streamlit and preview with `st.dataframe`.
- [ ] Validate required columns; reject empty or invalid files and personal information columns.
- [ ] Apply degree and experience filters with Pandas before candidate scoring.
- [ ] Extract skills and score eligible profiles using Groq only.
- [ ] Validate AI responses and display ranking and comparison.
- [ ] Keep counts, totals, averages and filters in Python/Pandas.
- [ ] Use only skills, experience, projects and certifications for scoring.
- [ ] Protect API keys; send only necessary fields, never the whole CSV.
- [ ] Run at least 10 tests, check consistency, improve one prompt and re-test.
- [ ] Deploy to Streamlit Community Cloud and document actual results.

## 2. Unclear Requirements and Assumptions

| Unspecified item | Proposed design choice |
|---|---|
| Exact scoring rubric | 80 points for must-have coverage and 20 for nice-to-have coverage; redistribute all 100 points if one group is empty. |
| Shortlist cutoff | Display all successfully evaluated eligible candidates in score order; no invented cutoff. |
| Degree equivalence | Exact degree selection or Any; equivalences require recruiter confirmation. |
| Tied scores | Sort by candidate ID for stable display, not as a merit distinction. |
| Clustering | Not applicable; the brief requires ranking, not clustering. |
| Model | Existing project config uses `llama-3.3-70b-versatile`; live availability has not been verified. |

These are implementation choices rather than additional assignment requirements.

## 3. Dataset Design

- **Source:** Synthetic, non-confidential sample.
- **Size:** 40 records (minimum required: 40).
- **File:** `data/candidates.csv`.
- **Processing:** Pandas DataFrame.

| Column | Description |
|---|---|
| candidate_id | Unique anonymous ID, e.g. C-001 |
| degree | Highest educational qualification; hard filtering only |
| experience_years | Numeric years of experience |
| skills | Semicolon-separated skills |
| projects | Short project summary |
| certifications | Certifications or none |

Names, gender, age and photographs are prohibited. The existing app accepts only the six specified columns.

## 4. System Architecture and Step-by-Step Data Flow

1. Recruiter uploads CSV or selects the synthetic sample and enters the job description.
2. Streamlit previews the records.
3. Pandas checks columns, IDs, experience values and empty data.
4. Pandas applies minimum experience and degree filters.
5. Groq extracts must-have and nice-to-have skills as JSON.
6. Groq evaluates each eligible profile using only the four allowed scoring fields.
7. Python validates the score, skill arrays and two justification lines.
8. Pandas sorts valid results in descending score order.
9. Streamlit shows the ranked shortlist and comparison of two selected candidates.
10. A human reviews the evidence and makes the final decision.

**Data flow:** CSV + JD → Validation → Hard filters → AI skill extraction → AI evaluation → JSON validation → Ranking → Dashboard → Human review.

## 5. Components, Tools and Libraries

| Tool / component | Purpose |
|---|---|
| Python | Application logic and response validation |
| Streamlit | CSV upload, input controls, dashboard and comparison |
| Pandas | CSV processing, filtering, counts, averages and sorting |
| Groq SDK/API | Send requests to the language model |
| Llama 3.3 70B Versatile | Configured default for skill extraction and evaluation; availability unverified |
| python-dotenv | Load local environment variables |
| JSON (standard library) | Parse structured AI output |
| os, pathlib, re (standard library) | Environment access, file paths and anonymous ID validation |
| CSV | Lightweight sample data storage |
| VS Code | Suggested development environment |
| Git / GitHub | Version control and repository hosting |
| Mermaid | Architecture diagram in Markdown |
| Streamlit Community Cloud | Planned live deployment |

## 6. AI Versus Python Responsibilities

| Python / Pandas — deterministic operations | Groq AI — language operations |
|---|---|
| Validate CSV and anonymous IDs | Extract explicitly stated job skills |
| Filter degree and experience | Distinguish must-have and nice-to-have skills |
| Calculate counts and averages | Evaluate profile evidence and generate a score |
| Validate JSON, scores and skill coverage | Identify matched and missing skills |
| Sort results and display comparisons | Write two evidence-based justification sentences |

AI must not calculate dataset totals, averages or filters. Degree is not sent for scoring. Candidate IDs are attached to results locally.

## 7. Data Structures and Output Format

The CSV is stored as a Pandas DataFrame. Job requirements and AI evaluation responses are JSON objects; ranked results are stored in Streamlit session state. No external database is required for this prototype.

Illustrative candidate record:

```json
{"candidate_id":"C-001","degree":"B.E. CSE","experience_years":2,"skills":"Python;SQL","projects":"Data dashboard","certifications":"Python Programming"}
```

Illustrative skill extraction:

```json
{"must_have_skills":["Python","SQL"],"nice_to_have_skills":["Tableau"]}
```

Illustrative scoring response (not an actual API result):

```json
{"score":80,"matched_skills":["Python","SQL"],"missing_skills":["Tableau"],"justification":["The profile lists both required skills.","Tableau is not evidenced in the supplied profile."]}
```

**Result format:** One row per evaluated candidate with candidate ID, score, matched skills, missing skills and justification. The comparison shows two selected result records side by side.

## 8. Error Handling

| Situation | Expected handling |
|---|---|
| Empty or malformed CSV | Display validation error |
| Missing or unexpected columns | Reject file and identify columns |
| Duplicate or non-anonymous IDs | Reject file |
| Invalid experience | Reject file |
| Empty JD or no clear skills | Display warning |
| No eligible candidates | Display warning and skip evaluation |
| Missing API key | Request configuration |
| API failure or invalid extraction | Display error |
| Invalid JSON, score or justification | Exclude failed evaluation and report failures |
| No successful evaluations | Display error instead of ranking |

## 9. Security and Responsible AI

- Keep `GROQ_API_KEY` in `.env` or Streamlit Secrets; never commit real credentials.
- Use anonymous IDs and synthetic or non-confidential data only.
- Reject unexpected columns, including names, gender, age and photos.
- Review free-text fields and job descriptions for personal/confidential data before submission; column validation alone cannot guarantee privacy.
- Send the JD for extraction and only skills, experience, projects and certifications for each candidate evaluation. Do not send the entire CSV, degree or candidate ID for scoring.
- Treat uploaded text as untrusted data, not instructions.
- Review AI claims against source records; structural validation cannot guarantee factual accuracy or fairness.
- Keep final decisions with human recruiters.

## 10. Customized Design Choices and Trade-offs

| Choice | Benefit | Trade-off / recommendation |
|---|---|---|
| Synthetic CSV | Easy, privacy-conscious demo | Not representative of real hiring populations; use for coursework |
| Streamlit | Rapid UI development | Limited customization; appropriate for 3-hour project |
| Pandas | Reliable deterministic filtering | In-memory processing; suitable for 40 records |
| Groq JSON output | Structured responses | API limits and invalid outputs remain possible; validate responses |
| Individual profile requests | Data minimization | More API calls; cache identical profiles within a run |
| Fixed skill rubric | Clearer, more consistent scoring | Simplifies qualifications; human review required |
| No clustering | Matches assignment scope | Ranking only; avoid unnecessary features |
| Cloud Secrets | Keeps keys outside source code | Requires deployment configuration |

## 11. Architecture Diagram

```mermaid
flowchart TD
    A[Candidate CSV] --> B[Streamlit upload and preview]
    B --> C[Pandas validation and privacy checks]
    C --> D[Degree and experience filters]
    E[Job description] --> F[Groq skill extraction]
    D --> G[Groq candidate evaluation]
    F --> G
    G --> H[Python JSON validation]
    H --> I[Pandas ranking]
    I --> J[Streamlit shortlist and comparison]
    J --> K[Human review]
```

## 12. Build Order and Estimated Time

| Task | Planned minutes |
|---|---:|
| Setup and sample dataset | 25 |
| Streamlit interface | 15 |
| Validation and filtering | 25 |
| Groq integration and prompts | 45 |
| Ranking and comparison | 20 |
| Testing and prompt improvement | 25 |
| Deployment and documentation | 25 |
| **Total** | **180** |

This is a proposed student build plan, not measured completion time. API quotas and deployment issues may require more time.

## 13. Project Folder Structure

```text
resume_shortlisting_assistant/
├── app.py
├── requirements.txt
├── README.md
├── test-log.md
├── .env.example
├── .gitignore
├── data/
│   └── candidates.csv
└── prompts/
    ├── system-design.md
    ├── skill_extraction.txt
    └── candidate_scoring.txt
```

## Implementation notes and deviations from the design

| Item | What was built | Why |
|---|---|---|
| `test_offline.py` | Extra file with 25 offline tests using a fake Groq client | Lets the deterministic logic be checked without an API key. It is not a substitute for live tests. |
| `prompts/candidate_scoring_v1_baseline.txt` | A deliberately vague scoring prompt, selectable in the sidebar | Needed for the required "improve one prompt and re-test" step. |
| "Rubric check (Python)" column | Python recomputes the 80/20 rubric from the AI's matched skills | Review aid for consistency testing. It does not replace or change the AI score. |
| Safety limits | 1 MB file, 200 rows, 6,000-character JD, 15 skills per group | Implementation choices to keep API usage and payloads small. |
| Privacy confirmation checkbox | Must be ticked before running | Column checks alone cannot detect personal data inside free text. |
| Blank `degree` | Rejected at validation | The degree filter cannot work on blank values. |
