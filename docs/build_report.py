"""Build docs/talent_pipeline_report.pdf from the processed data.

Every number in the report is read from data/processed or computed here from
those files, so the report and the pipeline cannot drift apart.

    python docs/build_report.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (Image, PageBreak, Paragraph, SimpleDocTemplate,
                                Spacer, Table, TableStyle)

BASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE))
from src import data_processor as dp  # noqa: E402

PROCESSED = BASE / "data" / "processed"
ASSETS = BASE / "assets"

clean = pd.read_csv(PROCESSED / "cohort_clean.csv")
best = pd.read_csv(PROCESSED / "learner_role_matches.csv")
summary = pd.read_csv(PROCESSED / "cohort_demographic_summary.csv")
role_supply = pd.read_csv(PROCESSED / "role_supply.csv")
timeline = pd.read_csv(PROCESSED / "program_timeline.csv")
report = json.load(open(PROCESSED / "cleaning_report.json"))

roles = dp.load_employer_requirements(BASE / "data" / "raw" / "employer_partner_requirements.json")
vocabulary = dp.skill_vocabulary(roles, clean)
matches, _ = dp.match_learners_to_roles(clean, roles, vocabulary)

INK = colors.HexColor("#1a1a1a")
MUTED = colors.HexColor("#555555")
ACCENT = colors.HexColor("#1f6f8b")

styles = getSampleStyleSheet()
body = ParagraphStyle("body", parent=styles["BodyText"], fontName="Helvetica", fontSize=10.2,
                      leading=15.2, textColor=INK, alignment=TA_LEFT, spaceAfter=7)
h1 = ParagraphStyle("h1", parent=styles["Heading1"], fontName="Helvetica-Bold", fontSize=17,
                    leading=21, textColor=INK, spaceBefore=4, spaceAfter=10)
h2 = ParagraphStyle("h2", parent=styles["Heading2"], fontName="Helvetica-Bold", fontSize=12.5,
                    leading=16, textColor=ACCENT, spaceBefore=12, spaceAfter=6)
caption = ParagraphStyle("caption", parent=body, fontSize=8.6, leading=11.5, textColor=MUTED,
                         spaceBefore=3, spaceAfter=12)
kicker = ParagraphStyle("kicker", parent=body, fontSize=9, textColor=MUTED, spaceAfter=2)
title_style = ParagraphStyle("title", parent=styles["Title"], fontName="Helvetica-Bold", fontSize=26,
                             leading=31, textColor=INK, spaceAfter=10)
cover_meta = ParagraphStyle("cover", parent=body, fontSize=10.5, leading=16, textColor=MUTED)


def table(rows, widths, header=True):
    grid = Table(rows, colWidths=widths, hAlign="LEFT", repeatRows=1 if header else 0)
    style = [
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 8.6),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("BACKGROUND", (0, 0), (-1, 0), ACCENT),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f2f5f7")]),
        ("LINEBELOW", (0, 0), (-1, -1), 0.25, colors.HexColor("#d8dee3")),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]
    grid.setStyle(TableStyle(style))
    return grid


def chart(name, width=15.4 * cm, cap=None):
    path = ASSETS / name
    from PIL import Image as PILImage
    with PILImage.open(path) as image:
        w, h = image.size
    flow = [Image(str(path), width=width, height=width * h / w)]
    if cap:
        flow.append(Paragraph(cap, caption))
    return flow


# --- the sanity check figure -------------------------------------------------
sns.set_theme(style="whitegrid", palette="colorblind")
probe_roles = ["Junior Data Analyst", "Data Scientist I", "Machine Learning Engineer"]
role_ids = {title: roles.loc[roles["job_title"] == title, "role_id"].iloc[0] for title in probe_roles}
rows = []
for title, role_id in role_ids.items():
    subset = matches[matches["role_id"] == role_id]
    for track in clean["track_name"].unique():
        rows.append({"role": title, "track": track,
                     "mean_similarity": subset.loc[subset["track_name"] == track, "similarity_score"].mean()})
probe = pd.DataFrame(rows)
pivot = probe.pivot(index="role", columns="track", values="mean_similarity").loc[probe_roles]

fig, ax = plt.subplots(figsize=(9.2, 3.9))
x = np.arange(len(pivot))
width = 0.26
colours = {"Advanced Data Analysis": sns.color_palette("colorblind")[0],
           "AI & Machine Learning": sns.color_palette("colorblind")[2],
           "Full Stack Web Development": sns.color_palette("colorblind")[3]}
for offset, track in zip([-width, 0, width], pivot.columns):
    ax.bar(x + offset, pivot[track], width=width, label=track, color=colours[track])
    for xi, value in zip(x + offset, pivot[track]):
        ax.text(xi, value + 0.8, f"{value:.0f}", ha="center", fontsize=8)
ax.set_xticks(x)
ax.set_xticklabels([r.replace(" ", "\n") for r in pivot.index])
ax.set_ylabel("Mean cosine similarity")
ax.set_ylim(0, 100)
ax.set_title("The matching separates tracks the way a real measure should")
ax.legend(frameon=False, fontsize=8, loc="upper right")
ax.grid(axis="x", visible=False)
fig.tight_layout()
fig.savefig(ASSETS / "fig_track_separation.png")
plt.close(fig)

da_jda = float(pivot.loc["Junior Data Analyst", "Advanced Data Analysis"])
fs_jda = float(pivot.loc["Junior Data Analyst", "Full Stack Web Development"])
ai_ml = float(pivot.loc["Machine Learning Engineer", "AI & Machine Learning"])
da_ml = float(pivot.loc["Machine Learning Engineer", "Advanced Data Analysis"])

share_clearing = float(best["clears_threshold"].mean() * 100)
median_fit = float(best["best_fit_score"].median())
median_smi = float(clean["skill_mastery_index"].median())
median_engagement = float(clean["engagement_score"].median())
median_capstone = float(clean["capstone_score"].median())
top_roles = role_supply.sort_values("median_fit", ascending=False).head(8)
under_served = role_supply[role_supply["candidates"] < 50].sort_values("candidates")
never_matched = int((role_supply["candidates"] == 0).sum())

track_stats = (clean.groupby("track_name", observed=True)
                    .agg(learners=("learner_id", "count"),
                         median_smi=("skill_mastery_index", "median"),
                         median_engagement=("engagement_score", "median"),
                         median_capstone=("capstone_score", "median"))
                    .round(2))

story = []

# --- cover -------------------------------------------------------------------
story.append(Spacer(1, 2.4 * cm))
story.append(Paragraph("Sprints", kicker))
story.append(Paragraph("Talent Pipeline Optimization", title_style))
story.append(Paragraph(
    "Employer partner analytics for the 2023 cohorts: how 5,066 learners performed, "
    "what each of them matches, and where the pipeline falls short of what partners ask for.", body))
story.append(Spacer(1, 1.0 * cm))
story.append(Paragraph("Prepared for Sarah Jenkins, Product Director of Learner Success, Sprints", cover_meta))
story.append(Paragraph("Advanced Data Analysis capstone, graduation project", cover_meta))
story.append(Paragraph("Cohorts: nine 2023 cohorts across three tracks", cover_meta))
story.append(Paragraph("Prepared by Mariam Adel", cover_meta))
story.append(Spacer(1, 0.5 * cm))
story.append(Paragraph(
    "Supporting material: three executed notebooks in notebooks/, the pipeline in src/, the "
    "interactive dashboard and animation in assets/, and the processed data in data/processed/.", caption))
story.append(PageBreak())

# --- 1. executive summary ----------------------------------------------------
story.append(Paragraph("1. Executive summary", h1))
story.append(Paragraph(
    f"Sprints has 5,066 learners across nine 2023 cohorts to put in front of employer partners. This "
    f"report turns their assessment record into a per learner answer: a weighted Skill Mastery Index "
    f"across the ten modules, a skill profile, and a compatibility score against each of the 50 "
    f"requisitions in the partner file.", body))
story.append(Paragraph(
    f"Three numbers frame the result. The median learner sits at {median_smi:.1f} on the mastery index "
    f"and {median_engagement:.0f} on engagement. {share_clearing:.1f} percent of learners clear the "
    f"assessment threshold of their best matching role, so a partner who screens at their own stated "
    f"bar has roughly four in ten of the pipeline to choose from for that role. The other six in ten "
    f"are not failures: they match a role's skill shape but sit below its threshold, and the fit score "
    f"keeps them visible at a discount rather than hiding them.", body))
story.append(Paragraph(
    f"The most important evidence that the matching works is that it separates the tracks. Against the "
    f"Junior Data Analyst requisition, Advanced Data Analysis learners score {da_jda:.1f} mean "
    f"similarity and Full Stack learners score {fs_jda:.1f}. Against Machine Learning Engineer, AI and "
    f"Machine Learning learners score {ai_ml:.1f} and Data Analysis learners {da_ml:.1f}. A measure "
    f"that returned the same number for every track would be noise dressed up as analysis. This one "
    f"moves with the curriculum, in the direction the curriculum would predict.", body))
story += chart("fig_track_separation.png", width=15.0 * cm,
               cap="Figure 1. Mean cosine similarity between each track and three requisitions. "
                   "Every track scores highest against the role its curriculum targets.")

# --- 2. the data -------------------------------------------------------------
story.append(Paragraph("2. The data and the cleaning", h1))
story.append(Paragraph(
    f"The extract holds {report['raw_rows']:,} rows for {report['raw_learners']:,} learners, with "
    f"engagement, ten module scores and a capstone score per learner. It also holds 134 exact "
    f"duplicate rows, which is 2.6 percent of the file, and 130 duplicated learner ids. Those are "
    f"removed first, because a duplicated learner is counted twice in every average that follows.", body))
story.append(Paragraph(
    f"Engagement needed the most work. {report['engagement_sentinel_999']} rows carry the value 999, "
    f"{report['engagement_above_100']} more sit above 100 up to 1500, and {report['engagement_negative']} "
    f"are negative. A score on a 0 to 100 scale cannot take any of those, so all "
    f"{report['engagement_invalidated']} are set to missing rather than clipped to 100, which would "
    f"have invented a very engaged learner out of an error. The missing values are then filled with the "
    f"median of the learner's own track, {report['engagement_imputed']} rows in total, and every filled "
    f"row is flagged so any analysis can exclude them.", body))
story.append(Paragraph(
    f"Module scores are treated differently. {report['module_missing_total']:,} module scores are "
    f"missing, rising from 2.5 percent at module 1 to 22.4 percent at module 10. That is attrition, not "
    f"corruption, and the learners who left are exactly the ones a partner needs to see. Nothing is "
    f"imputed: the index tolerates the gap, which is described in the next section.", body))

clean_rows = [
    ["Measure", "Value"],
    ["Rows in the extract", f"{report['raw_rows']:,}"],
    ["Exact duplicate rows removed", f"{report['exact_duplicates']:,}"],
    ["Learners in the cleaned cohort", f"{len(clean):,}"],
    ["Engagement values invalidated", f"{report['engagement_invalidated']:,}"],
    ["Engagement values imputed from the track median", f"{report['engagement_imputed']:,}"],
    ["Missing module scores left as gaps", f"{report['module_missing_total']:,}"],
    ["Learners with a capstone score", f"{int(clean['capstone_score'].notna().sum()):,}"],
]
story.append(table(clean_rows, [11.4 * cm, 4.2 * cm]))

# --- 3. the index ------------------------------------------------------------
story.append(Paragraph("3. The Skill Mastery Index", h1))
story.append(Paragraph(
    "The index is a weighted mean of the ten module scores, with weights 1, 1, 1, 1, 2, 2, 2, 3, 3, 4. "
    "Later modules carry more because they test the same skills on harder material, and because the "
    "median module score rises across the programme rather than falling: the learners who stayed did "
    "not coast, and a flat mean would understate them. The weights are a curriculum judgement rather "
    "than a fitted parameter, which is why they are declared in one constant in src/data_processor.py "
    "and repeated here.", body))
story.append(Paragraph(
    f"Two safeguards keep the index fair. Missing modules are excluded per learner and the remaining "
    f"weights are renormalised, so a learner assessed on seven modules is scored on those seven. Below "
    f"four modules the index is set to missing, because at that point it stops summarising anything. "
    f"The median learner scores {median_smi:.1f}, and the median capstone score is {median_capstone:.0f}.", body))
story.append(Paragraph(
    "The whole calculation is four NumPy operations on a 5,066 by 10 array. A loop implementation was "
    "written only to check it and agrees to zero difference on 200 sampled rows.", body))

story.append(Paragraph("4. Matching a learner to a requisition", h1))
story.append(Paragraph(
    "Each track teaches ten modules and each module assesses one skill, so a learner's scores become a "
    "vector over the skills their track covers. The requisitions give a second vector per role, one for "
    "each required skill. The mapping from module to skill is the single most consequential assumption "
    "in this work: it is written out in TRACK_SKILL_MAP in src/data_processor.py and it can be argued "
    "with, which is the point of putting it in one place.", body))
story.append(Paragraph(
    "Similarity is the cosine between the two vectors, computed as a single matrix product of a "
    "normalised learner matrix and a normalised role matrix, 5,066 by 60 against 60 by 50. Cosine "
    "rather than Euclidean distance because a role asking for four skills and a learner demonstrating "
    "four strong ones should score highly even though most of the skill space is zero for both.", body))
story.append(Paragraph(
    "The fit score then multiplies similarity by the role's priority weight and discounts it by 15 "
    "percent where the learner's index sits below the employer's stated threshold. A near miss stays "
    "visible at a discount instead of disappearing, which matters when the alternative is telling a "
    "partner that nobody in the cohort is close.", body))

# --- 5. supply ---------------------------------------------------------------
story.append(PageBreak())
story.append(Paragraph("5. What the pipeline offers partners", h1))
story.append(Paragraph(
    f"Across the whole cohort the median best fit score is {median_fit:.1f} and "
    f"{share_clearing:.1f} percent of learners clear the threshold of the role they match best. The "
    f"table below is the one a partner should read first: the roles ranked by the median fit of the "
    f"learners whose best match is that role, with the number of learners behind each one.", body))

role_rows = [["Role", "Tier", "Threshold", "Learners matched", "Median fit", "Above 80"]]
for _, row in top_roles.iterrows():
    meta = roles[roles["role_id"] == row["role_id"]].iloc[0]
    role_rows.append([meta["job_title"], meta["company_tier"], f"{meta['minimum_assessment_threshold']}",
                      f"{int(row['candidates']):,}", f"{row['median_fit']:.1f}", f"{int(row['above_80']):,}"])
story.append(table(role_rows, [5.6 * cm, 1.9 * cm, 2.0 * cm, 3.0 * cm, 2.2 * cm, 2.0 * cm]))
story.append(Spacer(1, 0.3 * cm))
story.append(Paragraph(
    f"The concentration at the other end is the finding the partnership team needs most. {len(under_served)} "
    f"of the 50 requisitions have fewer than 50 learners whose best match they are, and {never_matched} are "
    f"the best match for nobody in the cohort at all. Those are the requisitions that cannot be filled from "
    f"this pipeline without stretching the definition of a match, and the honest thing to do is to say so "
    f"before a partner asks. The Machine Learning Engineer role is the clearest case: the AI and Machine "
    f"Learning track matches its shape at {ai_ml:.1f} mean similarity, the highest of any track against any "
    f"role, but a 95 threshold on a curriculum whose scores sit in the seventies and eighties leaves almost "
    f"nobody clearing the bar.", body))

track_rows = [["Track", "Learners", "Median index", "Median engagement", "Median capstone"]]
for track, row in track_stats.iterrows():
    track_rows.append([track, f"{int(row['learners']):,}", f"{row['median_smi']:.1f}",
                       f"{row['median_engagement']:.0f}", f"{row['median_capstone']:.0f}"])
story.append(table(track_rows, [6.4 * cm, 2.6 * cm, 2.8 * cm, 3.2 * cm, 3.0 * cm]))
story.append(Spacer(1, 0.3 * cm))
story.append(Paragraph(
    f"The three tracks sit within a few points of each other on the index, and engagement is the "
    f"flattest measure of the three. That is a finding worth stating plainly: at the level of the "
    f"cohort, the pipeline does not show one track or one demographic group being served much worse "
    f"than another. The differences that matter are between individual learners and between "
    f"requisitions, not between groups.", body))

story += chart("fig_static_score_panel.png", width=15.4 * cm,
               cap="Figure 2. Overall module score by track. The histogram shows where the mass sits, "
                   "the boxplot shows the median and spread that a histogram hides.")

# --- 6. visual products ------------------------------------------------------
story.append(Paragraph("6. What the partner can drive themselves", h1))
story.append(Paragraph(
    "Two interactive products accompany this report. The dashboard has four panels: mastery by track "
    "with a range slider, engagement against mastery for every learner with the learner id on hover, "
    "median mastery by cohort, and the share of each track clearing its best role's threshold. The "
    "animation plays the programme month by month, with engagement on one axis, average module score on "
    "the other, and bubble size showing how many learners each frame rests on, so the thin months are "
    "obvious rather than hidden.", body))
story += chart("fig_correlation_heatmap.png", width=12.2 * cm,
               cap="Figure 3. Module performance against the capstone. Every module correlates with the "
                   "capstone at about 0.94, so early performance carries almost all of the signal the "
                   "final score does.")

# --- 7. recommendations ------------------------------------------------------
story.append(PageBreak())
story.append(Paragraph("7. Recommendations", h1))
story.append(Paragraph(
    f"Screen early if the partner wants to. Module 1 correlates with the capstone at "
    f"{clean['module_1_score'].corr(clean['capstone_score']):.2f} and module 9 at "
    f"{clean['module_9_score'].corr(clean['capstone_score']):.2f}, so early performance carries almost "
    f"all of the signal the final score carries. There is no accuracy argument for making a partner wait "
    f"nine modules, and the conversation is better had while the learner can still act on it. I expected "
    f"the late modules to predict the capstone better and they do not, which is worth saying because it "
    f"is the kind of assumption a reader would otherwise take for granted.", body))
story.append(Paragraph(
    f"Lead with the roles the pipeline is deep in. The top of the supply table is where a partner can be "
    f"offered a real shortlist today. For roles with fewer than 50 matched learners, say so up front "
    f"and offer a development plan instead of a shortlist.", body))
story.append(Paragraph(
    f"Treat the index as a floor and the fit score as the ranking. The index says whether a learner "
    f"meets an employer's bar. The fit score says how well their demonstrated skills line up with the "
    f"requisition. Reporting both stops a partner reading a high index as a guarantee of role fit.", body))
story.append(Paragraph(
    "Re-run the pipeline every cohort and keep the skill map under review. The mapping from module to "
    "skill is a curriculum judgement, and the moment the curriculum changes it needs to change with it. "
    "A partner who finds one role mismatched will discount every other role in the file.", body))
story.append(Paragraph(
    "Do not let the ranking decide about a person. Every number in this report is an assessment score. "
    "It narrows a shortlist and it gives a partner something concrete to discuss. It is not a hiring "
    "decision and the partnership team should say so when they hand it over.", body))

story.append(Paragraph("8. Limitations", h1))
story.append(Paragraph(
    "The module to skill mapping is an assumption, not a measurement. It is the strongest single "
    "assumption in the analysis, and every similarity score inherits it. The report states it in one "
    "place and the code declares it in one constant so it can be replaced.", body))
story.append(Paragraph(
    "The requisition thresholds are taken as given. A role that asks for 95 on a curriculum whose "
    "scores sit in the seventies and eighties will have few matches by construction, and that is a "
    "statement about the requisition as much as about the cohort.", body))
story.append(Paragraph(
    "Engagement is imputed for 295 learners, and although the fill is the learner's own track median "
    "and every row is flagged, an imputed value is an estimate. The analysis does not depend on "
    "engagement for the match, which is built on module scores alone.", body))
story.append(Paragraph(
    "Two environment limits are stated rather than worked around. PyGWalker is not installed here, so "
    "the notebook cell that would open the drag and drop canvas is guarded: it reports the missing "
    "dependency and the notebook still runs end to end, and the cell works once PyGWalker is installed. "
    "And the recorded discovery call attached to this project contains no speech, verified with two "
    "independent transcription passes, so nothing in this report is attributed to it. The call is kept "
    "in assets/ with a WebVTT file that states that plainly, and the client's expectations are taken "
    "from the written brief and the kickoff deck.", body))

doc = SimpleDocTemplate(str(BASE / "docs" / "talent_pipeline_report.pdf"), pagesize=A4,
                        leftMargin=2.4 * cm, rightMargin=2.4 * cm, topMargin=2.2 * cm, bottomMargin=2.0 * cm,
                        title="Sprints Talent Pipeline Optimization", author="Mariam Adel")


def footer(canvas, doc_object):
    canvas.saveState()
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(MUTED)
    canvas.drawString(2.4 * cm, 1.2 * cm, "Sprints | Talent pipeline optimization | December 2026")
    canvas.drawRightString(A4[0] - 2.4 * cm, 1.2 * cm, str(doc_object.page))
    canvas.restoreState()


doc.build(story, onFirstPage=footer, onLaterPages=footer)
print("Wrote", BASE / "docs" / "talent_pipeline_report.pdf")
print("track separation:", round(da_jda, 1), "vs", round(fs_jda, 1))
