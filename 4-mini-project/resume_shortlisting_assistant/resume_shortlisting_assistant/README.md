# Resume Shortlisting Assistant (AI-12)

A Generative AI app that ranks **anonymous** candidate profiles against a job description and explains each match.
It supports recruiters; **final hiring decisions stay with humans.** This is a coursework prototype, not a verified production hiring system.

**Stack:** Python · Streamlit · Pandas · Groq API (`llama-3.3-70b-versatile` by default) · python-dotenv · Git/GitHub · Streamlit Community Cloud

## How it works

```
CSV + JD → validation → degree/experience filters (Pandas) → Groq skill extraction
        → Groq evaluation per eligible profile → Python JSON validation → Pandas ranking
        → Streamlit shortlist + side-by-side comparison → human review
```

| Python / Pandas | Groq (LLM) |
|---|---|
| Validate CSV and anonymous IDs | Extract must-have / nice-to-have skills from the JD |
| Degree and experience filters | Score each profile 0–100 using an 80/20 rubric |
| Counts, averages, sorting | List matched and missing skills |
| Validate AI JSON, scores, skill coverage | Write two-sentence justification |

Scoring uses only **skills, experience, projects and certifications**. Degree is a hard filter only and is never sent to the AI.
Only one profile (without candidate ID or degree) is sent per request; the whole CSV is never sent.

## Run locally

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env             # then put your own GROQ_API_KEY in .env
streamlit run app.py
```

Confirm that the model in `GROQ_MODEL` is currently available on your Groq account before running.

## Using the app

1. Choose the synthetic sample (`data/candidates.csv`, 40 records) or upload your own CSV with exactly these columns:
   `candidate_id, degree, experience_years, skills, projects, certifications` (skills separated by `;`, IDs like `C-001`).
2. Paste a job description, set minimum experience and (optionally) an exact degree.
3. Tick the privacy confirmation and press **Rank candidates**.
4. Review the ranked table, then compare any two candidates side by side.

The sidebar lets you switch between the improved scoring prompt (default) and the vague baseline prompt, which is needed for the prompt-improvement test.

## Project structure

```
resume_shortlisting_assistant/
├── app.py                          # Streamlit app + all logic
├── test_offline.py                 # offline tests with a fake Groq client
├── requirements.txt
├── README.md
├── test-log.md                     # honest test record
├── .env.example
├── .gitignore                      # .env is ignored
├── data/candidates.csv             # 40 synthetic, anonymous records
└── prompts/
    ├── system-design.md
    ├── skill_extraction.txt
    ├── candidate_scoring.txt              # improved prompt (explicit rubric + evidence rules)
    └── candidate_scoring_v1_baseline.txt  # vague baseline for the before/after test
```

## Upload to GitHub

```bash
git init
git add .
git status                 # confirm .env is NOT listed
git commit -m "Initial commit: resume shortlisting assistant"
git branch -M main
git remote add origin https://github.com/<your-username>/resume_shortlisting_assistant.git
git push -u origin main
```

## Deploy to Streamlit Community Cloud

1. Go to <https://share.streamlit.io>, sign in with GitHub and choose **Create app**.
2. Select the repository, the `main` branch and `app.py` as the main file.
3. Open **Advanced settings → Secrets** and add:
   ```toml
   GROQ_API_KEY = "your_groq_api_key"
   # GROQ_MODEL = "llama-3.3-70b-versatile"
   ```
4. Deploy, then run the test cases from `test-log.md` on the live app and record the real results.

**Live app link:** _pending deployment_

## Security and responsible AI

- The API key comes only from `.env` or Streamlit Secrets; it is never in source code.
- Files with personal columns (name, gender, age, photo, …), non-anonymous IDs, duplicates or invalid experience are rejected.
- Uploaded text and the JD are treated as untrusted data (sent as JSON, with prompts that ignore embedded instructions).
- Review the free-text fields for personal data before upload. Column checks cannot guarantee privacy.
- AI output is checked structurally, not for factual accuracy or fairness. Check claims against the source records.

## Status

See `test-log.md`. Offline logic tests pass; **live API tests, score-consistency checks, the prompt-improvement comparison and deployment are still pending.**
