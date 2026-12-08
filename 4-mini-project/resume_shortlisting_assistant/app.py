"""Resume Shortlisting Assistant (AI-12).

Ranks anonymous candidate profiles against a job description and explains each match.

Responsibilities
- Python / Pandas: validate the CSV, apply degree and experience filters, count,
  average, validate AI output, sort and display.
- Groq (LLM): extract must-have / nice-to-have skills from the job description and
  evaluate each eligible profile (score, matched / missing skills, justification).

Final hiring decisions always stay with a human.
"""

import io
import json
import os
import re
from pathlib import Path

import pandas as pd
import streamlit as st
from dotenv import load_dotenv
from groq import Groq
import groq

# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
BASE_DIR = Path(__file__).resolve().parent
SAMPLE_PATH = BASE_DIR / "data" / "candidates.csv"
PROMPT_DIR = BASE_DIR / "prompts"
SKILL_PROMPT_FILE = "skill_extraction.txt"
DEFAULT_SCORING_PROMPT = "candidate_scoring.txt"

DEFAULT_MODEL = "llama-3.3-70b-versatile"  # design choice; availability must be confirmed

REQUIRED_COLUMNS = [
    "candidate_id",
    "degree",
    "experience_years",
    "skills",
    "projects",
    "certifications",
]
TEXT_COLUMNS = ["skills", "projects", "certifications"]
ID_PATTERN = r"C-\d{3,6}"  # anonymous IDs such as C-001

# Words that suggest a personal-information column (used only to give a clearer error).
PERSONAL_TOKENS = {
    "name", "fullname", "gender", "sex", "age", "dob", "birth", "photo", "photograph",
    "image", "picture", "email", "phone", "mobile", "address", "nationality",
}

# Safety limits (implementation choices, not assignment requirements).
MAX_FILE_BYTES = 1_000_000
MAX_ROWS = 200
MAX_EXPERIENCE_YEARS = 60
MAX_FIELD_CHARS = 1000
MAX_JD_CHARS = 6000
MAX_SKILLS_PER_GROUP = 15
MAX_SKILL_CHARS = 60
MAX_JUSTIFICATION_CHARS = 400


# --------------------------------------------------------------------------- #
# Exceptions
# --------------------------------------------------------------------------- #
class AIResponseError(ValueError):
    """The AI response was empty, malformed or failed validation."""


class APICallError(RuntimeError):
    """A Groq API call failed (network, rate limit, unknown model, ...)."""


class FatalAPIError(RuntimeError):
    """A Groq error that will affect every call (for example a rejected API key)."""


# --------------------------------------------------------------------------- #
# Configuration helpers (API key never hard-coded)
# --------------------------------------------------------------------------- #
def _secret(name):
    """Read a value from the environment (.env) or Streamlit Secrets."""
    value = os.getenv(name)
    if value:
        return value
    try:
        return st.secrets.get(name)
    except Exception:  # no secrets file configured
        return None


def get_api_key():
    return _secret("GROQ_API_KEY")


def get_model():
    return _secret("GROQ_MODEL") or DEFAULT_MODEL


def read_prompt(file_name):
    return (PROMPT_DIR / file_name).read_text(encoding="utf-8")


def list_scoring_prompts():
    return sorted(p.name for p in PROMPT_DIR.glob("candidate_scoring*.txt"))


# --------------------------------------------------------------------------- #
# CSV loading and validation (Python / Pandas only)
# --------------------------------------------------------------------------- #
def _preview(items, limit=5):
    items = [str(i) for i in items]
    text = ", ".join(items[:limit])
    return text + (f" (+{len(items) - limit} more)" if len(items) > limit else "")


def load_candidates(raw):
    """Parse and validate CSV bytes. Returns (DataFrame or None, list of error messages)."""
    if not raw or not raw.strip():
        return None, ["The file is empty."]
    if len(raw) > MAX_FILE_BYTES:
        return None, [f"The file is larger than {MAX_FILE_BYTES // 1000} KB."]
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        return None, ["The file is not UTF-8 text. Save it as a UTF-8 CSV."]
    try:
        df = pd.read_csv(io.StringIO(text), dtype=str, keep_default_na=False)
    except pd.errors.EmptyDataError:
        return None, ["The file contains no data."]
    except (pd.errors.ParserError, ValueError) as exc:
        return None, [f"The file is not a valid CSV: {exc}"]

    df.columns = [str(c).strip().lower() for c in df.columns]
    errors = validate_candidates(df)
    if errors:
        return None, errors

    df = df.apply(lambda col: col.str.strip())
    df["experience_years"] = pd.to_numeric(df["experience_years"])
    return df.reset_index(drop=True), []


def validate_candidates(df):
    """Return a list of validation errors (empty list = valid)."""
    if df.empty:
        return ["The file has headers but no candidate rows."]

    present = list(df.columns)
    missing = [c for c in REQUIRED_COLUMNS if c not in present]
    unexpected = [c for c in present if c not in REQUIRED_COLUMNS]
    errors = []
    if missing:
        errors.append(f"Missing required column(s): {', '.join(missing)}.")
    if unexpected:
        personal = [
            c for c in unexpected if PERSONAL_TOKENS & set(re.split(r"[^a-z0-9]+", c))
        ]
        if personal:
            errors.append(
                "Personal-information column(s) are not allowed: "
                f"{', '.join(personal)}. Remove them and use anonymous IDs only."
            )
        others = [c for c in unexpected if c not in personal]
        if others:
            errors.append(
                f"Unexpected column(s): {', '.join(others)}. "
                f"Only these columns are accepted: {', '.join(REQUIRED_COLUMNS)}."
            )
    if errors:
        return errors  # cannot check row contents reliably without the right columns

    data = df.apply(lambda col: col.str.strip())

    if len(data) > MAX_ROWS:
        errors.append(f"The file has {len(data)} rows; the limit is {MAX_ROWS}.")

    ids = data["candidate_id"]
    bad_ids = ids[~ids.str.fullmatch(ID_PATTERN)]
    if not bad_ids.empty:
        errors.append(
            "Candidate IDs must be anonymous and look like C-001. "
            f"Invalid at row(s) {_preview(bad_ids.index + 2)}."
        )
    dupes = ids[ids.duplicated()].unique()
    if len(dupes):
        errors.append(f"Duplicate candidate ID(s): {_preview(dupes)}.")

    years = pd.to_numeric(data["experience_years"], errors="coerce")
    bad_years = years.isna() | (years < 0) | (years > MAX_EXPERIENCE_YEARS)
    if bad_years.any():
        errors.append(
            f"experience_years must be a number between 0 and {MAX_EXPERIENCE_YEARS}. "
            f"Invalid at row(s) {_preview(data.index[bad_years] + 2)}."
        )

    blank_degree = data["degree"] == ""
    if blank_degree.any():
        errors.append(f"degree is blank at row(s) {_preview(data.index[blank_degree] + 2)}.")

    for col in TEXT_COLUMNS:
        too_long = data[col].str.len() > MAX_FIELD_CHARS
        if too_long.any():
            errors.append(
                f"{col} is longer than {MAX_FIELD_CHARS} characters at row(s) "
                f"{_preview(data.index[too_long] + 2)}."
            )
    return errors


def filter_candidates(df, min_experience, degree):
    """Hard filters applied in Pandas BEFORE any AI scoring."""
    mask = df["experience_years"] >= min_experience
    if degree != "Any":
        mask &= df["degree"].str.casefold() == degree.casefold()
    return df[mask].copy()


# --------------------------------------------------------------------------- #
# Groq calls and AI-response validation
# --------------------------------------------------------------------------- #
def call_model(client, model, system_prompt, payload):
    """Send one JSON request to Groq and return the parsed JSON object."""
    try:
        response = client.chat.completions.create(
            model=model,
            temperature=0,
            max_tokens=700,
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": system_prompt},
                # json.dumps escapes the untrusted text so it is sent as data.
                {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
            ],
        )
    except groq.AuthenticationError as exc:
        raise FatalAPIError("Groq rejected the API key. Check GROQ_API_KEY.") from exc
    except groq.APIError as exc:
        status = getattr(exc, "status_code", None)
        detail = str(getattr(exc, "message", "") or "")[:200]
        label = f"{type(exc).__name__}" + (f" ({status})" if status else "")
        raise APICallError(f"Groq API request failed: {label}. {detail}".strip()) from exc

    choices = getattr(response, "choices", None)
    content = choices[0].message.content if choices else None
    if not content or not content.strip():
        raise AIResponseError("The AI returned an empty response.")
    try:
        data = json.loads(content)
    except json.JSONDecodeError as exc:
        raise AIResponseError("The AI response was not valid JSON.") from exc
    if not isinstance(data, dict):
        raise AIResponseError("The AI response was not a JSON object.")
    return data


def _clean_skill_list(value, key):
    if not isinstance(value, list):
        raise AIResponseError(f"'{key}' must be a list.")
    cleaned, seen = [], set()
    for item in value:
        if not isinstance(item, str):
            raise AIResponseError(f"'{key}' must contain only text items.")
        skill = " ".join(item.split())
        if not skill:
            continue
        if len(skill) > MAX_SKILL_CHARS:
            raise AIResponseError(f"'{key}' contains an overly long skill name.")
        if skill.casefold() not in seen:
            seen.add(skill.casefold())
            cleaned.append(skill)
    if len(cleaned) > MAX_SKILLS_PER_GROUP:
        raise AIResponseError(
            f"'{key}' has more than {MAX_SKILLS_PER_GROUP} skills. Shorten the job description."
        )
    return cleaned


def validate_requirements(data):
    """Validate skill-extraction JSON. Returns {'must_have_skills': [...], 'nice_to_have_skills': [...]}."""
    if "must_have_skills" not in data or "nice_to_have_skills" not in data:
        raise AIResponseError("The skill extraction is missing a required key.")
    must = _clean_skill_list(data["must_have_skills"], "must_have_skills")
    nice = _clean_skill_list(data["nice_to_have_skills"], "nice_to_have_skills")
    must_keys = {s.casefold() for s in must}
    nice = [s for s in nice if s.casefold() not in must_keys]  # a skill sits in one group only
    return {"must_have_skills": must, "nice_to_have_skills": nice}


def extract_skills(client, model, job_description):
    system_prompt = read_prompt(SKILL_PROMPT_FILE)
    data = call_model(client, model, system_prompt, {"job_description": job_description})
    return validate_requirements(data)


def _canonical_skills(value, key, lookup):
    if not isinstance(value, list):
        raise AIResponseError(f"'{key}' must be a list.")
    result = []
    for item in value:
        if not isinstance(item, str):
            raise AIResponseError(f"'{key}' must contain only text items.")
        canonical = lookup.get(" ".join(item.split()).casefold())
        if canonical is None:
            raise AIResponseError(f"'{key}' contains a skill that is not in the requirements.")
        if canonical not in result:
            result.append(canonical)
    return result


def validate_evaluation(data, requirements):
    """Validate one scoring response. Returns a normalised dict or raises AIResponseError."""
    for key in ("score", "matched_skills", "missing_skills", "justification"):
        if key not in data:
            raise AIResponseError(f"Missing key '{key}'.")

    score = data["score"]
    if isinstance(score, bool) or not isinstance(score, (int, float)):
        raise AIResponseError("Score is not a number.")
    if score != score or not 0 <= score <= 100:  # NaN or out of range
        raise AIResponseError("Score is outside 0-100.")
    score = int(score) if float(score).is_integer() else round(float(score), 1)

    all_skills = requirements["must_have_skills"] + requirements["nice_to_have_skills"]
    lookup = {s.casefold(): s for s in all_skills}
    matched = _canonical_skills(data["matched_skills"], "matched_skills", lookup)
    missing = _canonical_skills(data["missing_skills"], "missing_skills", lookup)
    if set(matched) & set(missing):
        raise AIResponseError("A skill is listed as both matched and missing.")
    if set(matched) | set(missing) != set(all_skills):
        raise AIResponseError("Matched and missing skills do not cover all required skills.")

    just = data["justification"]
    if not isinstance(just, list) or len(just) != 2:
        raise AIResponseError("Justification must be exactly two sentences.")
    just = [" ".join(j.split()) if isinstance(j, str) else "" for j in just]
    if any(not j or len(j) > MAX_JUSTIFICATION_CHARS for j in just):
        raise AIResponseError("Justification lines must be non-empty and concise.")

    return {
        "score": score,
        "matched_skills": matched,
        "missing_skills": missing,
        "justification": just,
    }


def rubric_estimate(matched, requirements):
    """Python re-calculation of the 80/20 rubric from the AI's matched skills (review aid)."""
    must, nice = requirements["must_have_skills"], requirements["nice_to_have_skills"]
    must_hit = sum(1 for s in must if s in matched)
    nice_hit = sum(1 for s in nice if s in matched)
    if must and nice:
        value = 80 * must_hit / len(must) + 20 * nice_hit / len(nice)
    elif must:
        value = 100 * must_hit / len(must)
    elif nice:
        value = 100 * nice_hit / len(nice)
    else:
        value = 0
    return round(value, 1)


def score_candidate(client, model, system_prompt, requirements, row):
    """Evaluate one profile. Only skills, experience, projects and certifications are sent."""
    payload = {
        "required_skills": requirements,
        "candidate_profile": {
            "skills": row.skills,
            "experience_years": float(row.experience_years),
            "projects": row.projects,
            "certifications": row.certifications,
        },
    }
    data = call_model(client, model, system_prompt, payload)
    return validate_evaluation(data, requirements)


def run_pipeline(client, model, system_prompt, requirements, eligible, on_progress=None):
    """Score every eligible profile. Returns (results DataFrame, failures list, cache hits)."""
    records, failures, cache, cache_hits = [], [], {}, 0
    total = len(eligible)
    for done, row in enumerate(eligible.itertuples(index=False), start=1):
        key = (row.skills, float(row.experience_years), row.projects, row.certifications)
        try:
            if key in cache:
                evaluation, cache_hits = cache[key], cache_hits + 1
            else:
                evaluation = score_candidate(client, model, system_prompt, requirements, row)
                cache[key] = evaluation
            records.append(
                {
                    "candidate_id": row.candidate_id,  # attached locally, never sent to the AI
                    **evaluation,
                    "rubric_estimate": rubric_estimate(evaluation["matched_skills"], requirements),
                }
            )
        except (AIResponseError, APICallError) as exc:
            failures.append({"candidate_id": row.candidate_id, "reason": str(exc)})
        if on_progress:
            on_progress(done, total)

    return rank_results(records), failures, cache_hits


def rank_results(records):
    """Sort by score (high to low); ties are ordered by ID for stable display only."""
    columns = [
        "candidate_id", "score", "rubric_estimate",
        "matched_skills", "missing_skills", "justification",
    ]
    if not records:
        return pd.DataFrame(columns=["rank"] + columns)
    results = pd.DataFrame(records)[columns]
    results = results.sort_values(["score", "candidate_id"], ascending=[False, True])
    results = results.reset_index(drop=True)
    results.insert(0, "rank", results["score"].rank(method="min", ascending=False).astype(int))
    return results


def build_display_table(results):
    table = results.copy()
    table["matched_skills"] = table["matched_skills"].apply("; ".join)
    table["missing_skills"] = table["missing_skills"].apply("; ".join)
    table["justification"] = table["justification"].apply(" ".join)
    return table.rename(
        columns={
            "candidate_id": "Candidate",
            "rank": "Rank",
            "score": "AI score",
            "rubric_estimate": "Rubric check (Python)",
            "matched_skills": "Matched skills",
            "missing_skills": "Missing skills",
            "justification": "Justification",
        }
    )


# --------------------------------------------------------------------------- #
# Streamlit UI
# --------------------------------------------------------------------------- #
def execute_run(jd, eligible, total_count, api_key, model, prompt_name, confirmed):
    """Validate inputs, call Groq and store results in session state."""
    if not jd.strip():
        st.warning("Please enter a job description.")
        return
    if len(jd) > MAX_JD_CHARS:
        st.warning(f"The job description is longer than {MAX_JD_CHARS} characters. Please shorten it.")
        return
    if eligible.empty:
        st.warning("No candidates passed the filters, so there is nothing to evaluate.")
        return
    if not confirmed:
        st.warning("Please confirm that the data contains no personal or confidential information.")
        return
    if not api_key:
        st.error(
            "GROQ_API_KEY is not configured. Add it to a local `.env` file or to "
            "Streamlit Secrets, then reload the app."
        )
        return

    client = Groq(api_key=api_key)

    try:
        with st.spinner("Extracting skills from the job description..."):
            requirements = extract_skills(client, model, jd)
    except (FatalAPIError, APICallError, AIResponseError) as exc:
        st.error(f"Skill extraction failed: {exc}")
        return
    if not requirements["must_have_skills"] and not requirements["nice_to_have_skills"]:
        st.warning(
            "No clear skills were found in the job description. "
            "Add explicit required and preferred skills and try again."
        )
        return

    progress = st.progress(0.0, text="Evaluating candidates...")

    def on_progress(done, total):
        progress.progress(done / total, text=f"Evaluated {done} of {total} candidates")

    try:
        results, failures, cache_hits = run_pipeline(
            client, model, read_prompt(prompt_name), requirements, eligible, on_progress
        )
    except FatalAPIError as exc:
        progress.empty()
        st.error(str(exc))
        return
    progress.empty()

    if results.empty:
        st.error("No candidate could be evaluated successfully, so no ranking is shown.")
        if failures:
            st.dataframe(pd.DataFrame(failures), hide_index=True)
        return

    st.session_state["results"] = {
        "requirements": requirements,
        "results": results,
        "failures": failures,
        "cache_hits": cache_hits,
        "total_count": total_count,
        "eligible_count": len(eligible),
        "profiles": eligible.set_index("candidate_id"),
        "prompt_name": prompt_name,
        "model": model,
    }


def render_candidate(column, record, profile):
    with column:
        st.subheader(record["candidate_id"])
        st.metric("AI score", record["score"])
        st.write(f"**Rubric check (Python):** {record['rubric_estimate']}")
        st.write(f"**Experience:** {profile['experience_years']:g} years")
        st.write("**Matched skills:** " + ("; ".join(record["matched_skills"]) or "none"))
        st.write("**Missing skills:** " + ("; ".join(record["missing_skills"]) or "none"))
        st.write("**Justification**")
        for line in record["justification"]:
            st.write(f"- {line}")
        with st.expander("Profile evidence sent for scoring"):
            st.write(f"**Skills:** {profile['skills']}")
            st.write(f"**Projects:** {profile['projects']}")
            st.write(f"**Certifications:** {profile['certifications']}")


def show_results(state):
    results = state["results"]
    requirements = state["requirements"]
    failures = state["failures"]

    st.header("4. Ranked shortlist")
    st.caption(f"Model `{state['model']}` · scoring prompt `{state['prompt_name']}`")

    left, right = st.columns(2)
    left.write("**Must-have skills:** " + ("; ".join(requirements["must_have_skills"]) or "none"))
    right.write(
        "**Nice-to-have skills:** " + ("; ".join(requirements["nice_to_have_skills"]) or "none")
    )

    # All counts and averages are calculated in Python / Pandas.
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Candidates in file", state["total_count"])
    c2.metric("Eligible after filters", state["eligible_count"])
    c3.metric("Evaluated", len(results))
    c4.metric("Failed", len(failures))
    c5.metric("Average score", f"{results['score'].mean():.1f}")

    if failures:
        st.warning(f"{len(failures)} evaluation(s) failed and are excluded from the ranking.")
        with st.expander("Failed evaluations"):
            st.dataframe(pd.DataFrame(failures), hide_index=True)
    if state["cache_hits"]:
        st.info(
            f"{state['cache_hits']} identical profile(s) reused an earlier evaluation in this run."
        )

    st.dataframe(build_display_table(results), hide_index=True)
    st.caption(
        "Candidates with the same score share a rank and are listed by ID for stable display only. "
        "AI output can contain errors: check every claim against the source profile."
    )

    st.header("5. Compare two candidates")
    ids = list(results["candidate_id"])
    if len(ids) < 2:
        st.info("At least two evaluated candidates are needed for a comparison.")
        return
    a_col, b_col = st.columns(2)
    first = a_col.selectbox("First candidate", ids, index=0, key="compare_a")
    second = b_col.selectbox("Second candidate", ids, index=1, key="compare_b")
    if first == second:
        st.warning("Select two different candidates to compare.")
        return
    by_id = results.set_index("candidate_id")
    for column, cid in zip(st.columns(2), (first, second)):
        record = {"candidate_id": cid, **by_id.loc[cid].to_dict()}
        render_candidate(column, record, state["profiles"].loc[cid])

    st.caption("Decision support only. A human recruiter makes the final hiring decision.")


def main():
    load_dotenv()
    st.set_page_config(page_title="Resume Shortlisting Assistant", page_icon="📋", layout="wide")
    st.title("📋 Resume Shortlisting Assistant")
    st.caption(
        "Ranks anonymous candidate profiles against a job description and explains each match. "
        "Final hiring decisions stay with humans."
    )

    api_key, model = get_api_key(), get_model()
    scoring_prompts = list_scoring_prompts()
    if not scoring_prompts:
        st.error("No scoring prompt found in the prompts/ folder.")
        st.stop()

    with st.sidebar:
        st.header("Settings")
        st.write(f"Model: `{model}`")
        st.write("API key: " + ("✅ configured" if api_key else "❌ missing"))
        default_index = (
            scoring_prompts.index(DEFAULT_SCORING_PROMPT)
            if DEFAULT_SCORING_PROMPT in scoring_prompts
            else 0
        )
        prompt_name = st.selectbox(
            "Scoring prompt",
            scoring_prompts,
            index=default_index,
            help="Use the baseline prompt only to compare against the improved prompt when testing.",
        )
        st.caption(
            "Privacy: only skills, experience, projects and certifications are sent for scoring. "
            "Degree and candidate ID are never sent, and the whole CSV is never sent."
        )

    # ---- Step 1: data ---------------------------------------------------- #
    st.header("1. Candidate data")
    source = st.radio(
        "Data source",
        ["Synthetic sample (40 candidates)", "Upload my own CSV"],
        horizontal=True,
    )
    if source.startswith("Synthetic"):
        if not SAMPLE_PATH.exists():
            st.error("data/candidates.csv was not found.")
            st.stop()
        raw, source_key = SAMPLE_PATH.read_bytes(), "sample"
    else:
        uploaded = st.file_uploader("Upload a candidates CSV", type=["csv"])
        st.caption("Required columns: " + ", ".join(REQUIRED_COLUMNS))
        if uploaded is None:
            st.info("Upload a CSV file to continue.")
            st.stop()
        raw = uploaded.getvalue()
        source_key = ("upload", uploaded.name, len(raw))

    if st.session_state.get("source_key") != source_key:
        st.session_state["source_key"] = source_key
        st.session_state.pop("results", None)

    df, errors = load_candidates(raw)
    if errors:
        for message in errors:
            st.error(message)
        st.stop()
    st.success(f"File accepted: {len(df)} candidates.")
    st.dataframe(df, hide_index=True)

    # ---- Step 2: job description and filters ----------------------------- #
    st.header("2. Job description and filters")
    jd = st.text_area(
        "Job description",
        height=200,
        placeholder=(
            "Example: We need a data analyst. Must have Python and SQL. "
            "Tableau and Power BI are a plus."
        ),
    )
    col_exp, col_degree = st.columns(2)
    min_exp = col_exp.number_input(
        "Minimum experience (years)", min_value=0.0, max_value=float(MAX_EXPERIENCE_YEARS),
        value=0.0, step=0.5,
    )
    degrees = ["Any"] + sorted(df["degree"].unique(), key=str.casefold)
    degree = col_degree.selectbox("Required degree (exact match)", degrees)

    eligible = filter_candidates(df, min_exp, degree)
    m1, m2, m3 = st.columns(3)
    m1.metric("Candidates in file", len(df))
    m2.metric("Eligible after filters", len(eligible))
    m3.metric("Excluded by filters", len(df) - len(eligible))
    if eligible.empty:
        st.warning("No candidates match the degree and experience filters.")

    # ---- Step 3: run ----------------------------------------------------- #
    st.header("3. Run shortlisting")
    confirmed = st.checkbox(
        "I confirm the job description and candidate text contain no personal or "
        "confidential information."
    )
    if st.button("Rank candidates", type="primary"):
        st.session_state.pop("results", None)
        execute_run(jd, eligible, len(df), api_key, model, prompt_name, confirmed)

    if "results" in st.session_state:
        show_results(st.session_state["results"])


if __name__ == "__main__":
    main()
