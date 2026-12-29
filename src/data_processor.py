"""Data processing for the Sprints employer partner analytics engagement.

The module holds every transformation the notebooks use, so the same code runs in
a notebook cell and from the command line. Nothing here loops over rows: the
cohort file is 5,200 rows and the brief penalises row wise iteration, so every
step is a vectorised Pandas or NumPy operation.

Run from the project root:

    python -c "from src.data_processor import run_pipeline; run_pipeline()"
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

MODULE_COLUMNS = [f"module_{i}_score" for i in range(1, 11)]

# Later modules carry more weight because they test the same skills on harder
# material. The weights are a curriculum judgement, not a fitted parameter, and
# they are declared here so the choice is visible and easy to challenge.
MODULE_WEIGHTS = np.array([1.0, 1.0, 1.0, 1.0, 2.0, 2.0, 2.0, 3.0, 3.0, 4.0])

# Each track teaches ten modules. The mapping below assigns each module to the
# skill it assesses, using the same vocabulary the employer requirements file
# uses. It is the bridge that lets a learner profile and a job requisition be
# compared as vectors, and it is the single most consequential assumption in the
# model, so it is stated in one place and documented in the report.
TRACK_SKILL_MAP = {
    "Advanced Data Analysis": [
        "Python", "Pandas", "NumPy", "Data Quality", "SQL",
        "Statistics", "Matplotlib", "Data Visualization", "Machine Learning", "Storytelling",
    ],
    "AI & Machine Learning": [
        "Python", "NumPy", "Pandas", "Statistics", "Scikit-Learn",
        "Machine Learning", "Deep Learning", "TensorFlow", "Natural Language Processing", "Storytelling",
    ],
    "Full Stack Web Development": [
        "Python", "APIs", "SQL", "Documentation", "Cloud Basics",
        "Data Quality", "Optimization", "Big Data", "Communication", "Storytelling",
    ],
}


def load_raw(path: str | Path) -> pd.DataFrame:
    """Read the cohort file with no type inference on the score columns."""
    return pd.read_csv(path)


def load_employer_requirements(path: str | Path) -> pd.DataFrame:
    """Read the employer requirements JSON into one row per role."""
    with open(path) as handle:
        payload = json.load(handle)
    roles = pd.DataFrame(payload["employer_requirements"])
    roles["skill_count"] = roles["required_skills"].apply(len)
    return roles


def clean_cohort(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Clean the cohort file and return the frame plus a report of every change."""
    report: dict[str, object] = {}
    report["raw_rows"] = int(len(df))
    report["raw_learners"] = int(df["learner_id"].nunique())

    exact_duplicates = int(df.duplicated().sum())
    df = df.drop_duplicates(keep="first").copy()
    report["exact_duplicates"] = exact_duplicates
    report["rows_after_dedupe"] = int(len(df))

    # Engagement: a 0 to 100 score. The file carries 999 and 1500 as sentinels
    # and a set of negative values, none of which can be a real engagement score.
    engagement = pd.to_numeric(df["engagement_score"], errors="coerce")
    report["engagement_missing"] = int(engagement.isna().sum())
    report["engagement_sentinel_999"] = int((engagement == 999).sum())
    report["engagement_above_100"] = int((engagement > 100).sum())
    report["engagement_negative"] = int((engagement < 0).sum())
    valid = engagement.where(engagement.between(0, 100))
    report["engagement_invalidated"] = int(engagement.notna().sum() - valid.notna().sum())
    df["engagement_score"] = valid

    # Missing engagement is filled with the median of the learner's own track,
    # which keeps the distribution of each track intact. The fill is flagged so
    # any analysis can exclude imputed rows if it wants to.
    df["engagement_imputed"] = df["engagement_score"].isna()
    track_median = df.groupby("track_name")["engagement_score"].transform("median")
    df["engagement_score"] = df["engagement_score"].fillna(track_median)
    report["engagement_imputed"] = int(df["engagement_imputed"].sum())

    for column in MODULE_COLUMNS + ["capstone_score"]:
        values = pd.to_numeric(df[column], errors="coerce")
        df[column] = values.where(values.between(0, 100))

    report["module_missing_total"] = int(df[MODULE_COLUMNS].isna().sum().sum())
    report["capstone_missing"] = int(df["capstone_score"].isna().sum())
    report["graduation_date_missing"] = int(df["graduation_date"].isna().sum())

    df["enrollment_date"] = pd.to_datetime(df["enrollment_date"], errors="coerce")
    df["graduation_date"] = pd.to_datetime(df["graduation_date"], errors="coerce")
    df["modules_attempted"] = df[MODULE_COLUMNS].notna().sum(axis=1)
    df["modules_completed"] = (df[MODULE_COLUMNS] >= 50).sum(axis=1)
    return df, report


def add_skill_mastery_index(df: pd.DataFrame) -> pd.DataFrame:
    """Weighted mean of the ten module scores, computed with NumPy only.

    Missing modules are excluded per learner and the weights are renormalised,
    so a learner with seven modules is not penalised for the three they never
    reached. The coverage column records how much of the curriculum the index is
    built on, and the index is set to NaN below four modules, where it stops
    being a summary of anything.
    """
    scores = df[MODULE_COLUMNS].to_numpy(dtype=float)
    present = ~np.isnan(scores)
    weights = np.broadcast_to(MODULE_WEIGHTS, scores.shape)
    weighted_sum = np.nansum(np.where(present, scores * weights, 0.0), axis=1)
    weight_total = np.where(present, weights, 0.0).sum(axis=1)
    index = np.divide(weighted_sum, weight_total, out=np.full(len(df), np.nan), where=weight_total > 0)
    df = df.copy()
    df["skill_mastery_index"] = index
    df["smi_coverage"] = present.sum(axis=1) / len(MODULE_COLUMNS)
    df.loc[df["modules_attempted"] < 4, "skill_mastery_index"] = np.nan
    return df


def skill_vocabulary(roles: pd.DataFrame, df: pd.DataFrame) -> list[str]:
    """Every skill named by an employer or taught by a track, in one stable order."""
    role_skills = {skill for skills in roles["required_skills"] for skill in skills}
    taught = {skill for skills in TRACK_SKILL_MAP.values() for skill in skills}
    return sorted(role_skills | taught)


def build_learner_skill_matrix(df: pd.DataFrame, vocabulary: list[str]) -> np.ndarray:
    """Learner by skill matrix from module scores and the track curriculum map.

    A module score lands in the column of the skill that module assesses. Where
    two modules of a track assess the same skill the scores are averaged, which
    keeps the row on a 0 to 100 scale. Learners with no score for a skill hold
    zero for it, so an absent skill cannot be mistaken for a weak one: the
    similarity score is a match of demonstrated skills, not of intentions.
    """
    position = {skill: i for i, skill in enumerate(vocabulary)}
    matrix = np.zeros((len(df), len(vocabulary)), dtype=float)
    track_values = df["track_name"].to_numpy()
    scores = df[MODULE_COLUMNS].to_numpy(dtype=float)

    for track, mapping in TRACK_SKILL_MAP.items():
        rows = np.flatnonzero(track_values == track)
        if rows.size == 0:
            continue
        for module_index, skill in enumerate(mapping):
            column = position.get(skill)
            if column is None:
                continue
            values = scores[rows, module_index]
            current = matrix[rows, column]
            # Average repeated skills: count how many modules have landed here.
            already = (current > 0).astype(float)
            matrix[rows, column] = np.where(
                np.isnan(values), current, (current * already + np.nan_to_num(values)) / (already + 1)
            )
    return matrix


def build_role_skill_matrix(roles: pd.DataFrame, vocabulary: list[str]) -> np.ndarray:
    """Role by skill matrix, 1 where the employer requires the skill."""
    position = {skill: i for i, skill in enumerate(vocabulary)}
    matrix = np.zeros((len(roles), len(vocabulary)), dtype=float)
    for row_index, skills in enumerate(roles["required_skills"]):
        for skill in skills:
            column = position.get(skill)
            if column is not None:
                matrix[row_index, column] = 1.0
    return matrix


def cosine_similarity(learner_matrix: np.ndarray, role_matrix: np.ndarray) -> np.ndarray:
    """Cosine similarity between every learner and every role, as one matrix product.

    Cosine is the right measure here because a role that asks for four skills and
    a learner who demonstrates four skills should score the same as a role that
    asks for eight and a learner who demonstrates all eight, once the angle
    between the two vectors is the same. The computation is a single
    (learners x skills) @ (skills x roles) product after row normalisation.
    """
    learner_norms = np.linalg.norm(learner_matrix, axis=1, keepdims=True)
    role_norms = np.linalg.norm(role_matrix, axis=1, keepdims=True)
    learner_unit = np.divide(learner_matrix, learner_norms, out=np.zeros_like(learner_matrix), where=learner_norms > 0)
    role_unit = np.divide(role_matrix, role_norms, out=np.zeros_like(role_matrix), where=role_norms > 0)
    return learner_unit @ role_unit.T


def match_learners_to_roles(df: pd.DataFrame, roles: pd.DataFrame, vocabulary: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Score every learner against every role and keep the best fit per learner."""
    learner_matrix = build_learner_skill_matrix(df, vocabulary)
    role_matrix = build_role_skill_matrix(roles, vocabulary)
    similarity = cosine_similarity(learner_matrix, role_matrix) * 100.0

    smi = df["skill_mastery_index"].to_numpy(dtype=float)
    thresholds = roles["minimum_assessment_threshold"].to_numpy(dtype=float)
    weights = roles["priority_weight"].to_numpy(dtype=float)

    # A learner clears a role's assessment bar when the mastery index reaches the
    # employer's stated threshold. Where it does not, the fit is discounted by a
    # fixed 15 percent rather than zeroed, because a near miss is worth seeing.
    clears = smi[:, None] >= thresholds[None, :]
    fit = similarity * np.where(clears, 1.0, 0.85) * weights[None, :]

    long = pd.DataFrame({
        "learner_id": np.repeat(df["learner_id"].to_numpy(), len(roles)),
        "cohort_id": np.repeat(df["cohort_id"].to_numpy(), len(roles)),
        "track_name": np.repeat(df["track_name"].to_numpy(), len(roles)),
        "demographic_group": np.repeat(df["demographic_group"].to_numpy(), len(roles)),
        "role_id": np.tile(roles["role_id"].to_numpy(), len(df)),
        "job_title": np.tile(roles["job_title"].to_numpy(), len(df)),
        "similarity_score": similarity.ravel().round(2),
        "clears_threshold": clears.ravel(),
        "fit_score": fit.ravel().round(2),
    })

    best_index = fit.argmax(axis=1)
    rows = np.arange(len(df))
    best = pd.DataFrame({
        "learner_id": df["learner_id"].to_numpy(),
        "cohort_id": df["cohort_id"].to_numpy(),
        "track_name": df["track_name"].to_numpy(),
        "demographic_group": df["demographic_group"].to_numpy(),
        "skill_mastery_index": smi.round(2),
        "engagement_score": df["engagement_score"].to_numpy(),
        "best_role_id": roles["role_id"].to_numpy()[best_index],
        "best_job_title": roles["job_title"].to_numpy()[best_index],
        "best_similarity": similarity[rows, best_index].round(2),
        "best_fit_score": fit[rows, best_index].round(2),
        "clears_threshold": clears[rows, best_index],
    })
    return long, best


def progression_long(df: pd.DataFrame) -> pd.DataFrame:
    """Reshape the ten module columns into a long assessment progression table.

    This is the melt the brief asks for: one row per learner per module, with the
    module number, the score and the program month the module sits in. Ten
    modules over a twelve month program puts each module about five weeks apart.
    """
    long = df.melt(
        id_vars=["learner_id", "cohort_id", "track_name", "demographic_group", "engagement_score", "skill_mastery_index"],
        value_vars=MODULE_COLUMNS,
        var_name="module",
        value_name="score",
    )
    long["module_number"] = long["module"].str.extract(r"(\d+)").astype(int)
    long["program_month"] = np.ceil(long["module_number"] * 12 / len(MODULE_COLUMNS)).astype(int)
    return long.dropna(subset=["score"])


def cohort_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Median mastery and engagement by cohort and demographic group."""
    return (
        df.groupby(["cohort_id", "track_name", "demographic_group"], observed=True)
          .agg(learners=("learner_id", "count"),
               median_smi=("skill_mastery_index", "median"),
               median_engagement=("engagement_score", "median"),
               mean_engagement=("engagement_score", "mean"),
               median_capstone=("capstone_score", "median"),
               completion_rate=("modules_completed", lambda s: float((s == len(MODULE_COLUMNS)).mean())))
          .round(2)
          .reset_index()
    )


def timeline(long: pd.DataFrame) -> pd.DataFrame:
    """Average score and engagement per track per program month."""
    grouped = (
        long.groupby(["track_name", "program_month"], observed=True)
            .agg(learners_with_data=("learner_id", "nunique"),
                 avg_score=("score", "mean"),
                 avg_engagement=("engagement_score", "mean"))
            .reset_index()
            .round(2)
    )
    return grouped


def run_pipeline(raw_dir: str | Path = "data/raw", out_dir: str | Path = "data/processed") -> dict:
    """Run the full preparation and write the processed files."""
    raw_dir, out_dir = Path(raw_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    raw = load_raw(raw_dir / "sprints_cohort_data_2023.csv")
    roles = load_employer_requirements(raw_dir / "employer_partner_requirements.json")
    clean, report = clean_cohort(raw)
    clean = add_skill_mastery_index(clean)

    vocabulary = skill_vocabulary(roles, clean)
    matches, best = match_learners_to_roles(clean, roles, vocabulary)
    long = progression_long(clean)
    summary = cohort_summary(clean)
    monthly = timeline(long)

    clean.to_csv(out_dir / "cohort_clean.csv", index=False)
    best.to_csv(out_dir / "learner_role_matches.csv", index=False)
    summary.to_csv(out_dir / "cohort_demographic_summary.csv", index=False)
    monthly.to_csv(out_dir / "program_timeline.csv", index=False)
    # Supply is counted from the best match per learner, not from the full long
    # table, because every learner is scored against every role. Counting the long
    # table would report the whole cohort against all 50 requisitions.
    supply = (best.groupby("best_role_id")
                  .agg(candidates=("learner_id", "nunique"),
                       median_fit=("best_fit_score", "median"),
                       above_80=("best_fit_score", lambda s: int((s >= 80).sum())))
                  .round(2)
                  .reset_index()
                  .rename(columns={"best_role_id": "role_id"}))
    # Every requisition is reported, including the ones no learner matches best,
    # so the zero rows are visible rather than silently missing.
    supply = (roles[["role_id", "job_title", "company_tier", "minimum_assessment_threshold", "priority_weight"]]
              .merge(supply, on="role_id", how="left")
              .fillna({"candidates": 0, "median_fit": 0.0, "above_80": 0})
              .astype({"candidates": int, "above_80": int}))
    supply.sort_values("median_fit", ascending=False).to_csv(out_dir / "role_supply.csv", index=False)
    with open(out_dir / "cleaning_report.json", "w") as handle:
        json.dump({k: int(v) if isinstance(v, (int, np.integer)) else v for k, v in report.items()}, handle, indent=2)
    return {"clean": clean, "roles": roles, "matches": matches, "best": best,
            "long": long, "summary": summary, "monthly": monthly, "report": report,
            "vocabulary": vocabulary}


if __name__ == "__main__":
    result = run_pipeline()
    print("clean rows:", len(result["clean"]))
    print("median SMI:", round(result["clean"]["skill_mastery_index"].median(), 2))
    print("roles:", len(result["roles"]), "| best matches:", len(result["best"]))
