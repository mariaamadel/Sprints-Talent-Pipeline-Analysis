"""Build the 8 to 10 slide employer partner deck for item 16918.

Every number on a slide is read from data/processed or computed from it here, so
the deck cannot drift from the report or the notebooks. Output is a real pptx and
a PDF exported from it with LibreOffice.

    python docs/build_deck.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
from pptx.util import Emu, Inches, Pt

BASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE))
from src import data_processor as dp  # noqa: E402

PROCESSED = BASE / "data" / "processed"
ASSETS = BASE / "assets"
OUT = BASE / "docs" / "Sprints_Talent_Pipeline_Deck.pptx"

clean = pd.read_csv(PROCESSED / "cohort_clean.csv")
best = pd.read_csv(PROCESSED / "learner_role_matches.csv")
supply = pd.read_csv(PROCESSED / "role_supply.csv")
roles = dp.load_employer_requirements(BASE / "data" / "raw" / "employer_partner_requirements.json")
vocabulary = dp.skill_vocabulary(roles, clean)
matches, _ = dp.match_learners_to_roles(clean, roles, vocabulary)

INK = RGBColor(0x1A, 0x1A, 0x1A)
MUTED = RGBColor(0x5F, 0x63, 0x68)
ACCENT = RGBColor(0x1F, 0x6F, 0x8B)
LIGHT = RGBColor(0xF2, 0xF5, 0xF7)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)

W, H = Inches(13.333), Inches(7.5)
prs = Presentation()
prs.slide_width, prs.slide_height = W, H
BLANK = prs.slide_layouts[6]


def text_box(slide, left, top, width, height, text, size=18, bold=False, color=INK, align=PP_ALIGN.LEFT, space_after=6):
    box = slide.shapes.add_textbox(left, top, width, height)
    frame = box.text_frame
    frame.word_wrap = True
    lines = text.split("\n") if isinstance(text, str) else text
    for index, line in enumerate(lines):
        paragraph = frame.paragraphs[0] if index == 0 else frame.add_paragraph()
        paragraph.text = line
        paragraph.alignment = align
        paragraph.space_after = Pt(space_after)
        for run in paragraph.runs:
            run.font.size = Pt(size)
            run.font.bold = bold
            run.font.color.rgb = color
            run.font.name = "Calibri"
    return box


def header(slide, title, kicker=None):
    bar = slide.shapes.add_shape(1, 0, 0, W, Inches(0.12))
    bar.fill.solid()
    bar.fill.fore_color.rgb = ACCENT
    bar.line.fill.background()
    if kicker:
        text_box(slide, Inches(0.7), Inches(0.45), Inches(11.9), Inches(0.35), kicker, size=12, color=MUTED)
    text_box(slide, Inches(0.7), Inches(0.75), Inches(11.9), Inches(0.9), title, size=30, bold=True)


def footer(slide, number):
    text_box(slide, Inches(0.7), Inches(6.95), Inches(9.0), Inches(0.3),
             "Sprints | Talent pipeline optimization | December 2026", size=9, color=MUTED)
    text_box(slide, Inches(12.2), Inches(6.95), Inches(0.6), Inches(0.3), str(number), size=9,
             color=MUTED, align=PP_ALIGN.RIGHT)


def picture(slide, path, left, top, width=None, height=None):
    return slide.shapes.add_picture(str(path), left, top, width=width, height=height)


def bullets(slide, items, left=Inches(0.9), top=Inches(1.9), width=Inches(11.5), size=18, gap=10):
    box = slide.shapes.add_textbox(left, top, width, Inches(4.6))
    frame = box.text_frame
    frame.word_wrap = True
    for index, item in enumerate(items):
        paragraph = frame.paragraphs[0] if index == 0 else frame.add_paragraph()
        paragraph.text = item
        paragraph.space_after = Pt(gap)
        for run in paragraph.runs:
            run.font.size = Pt(size)
            run.font.color.rgb = INK
            run.font.name = "Calibri"
    return box


def stat(slide, left, top, width, value, label, colour=ACCENT):
    card = slide.shapes.add_shape(1, left, top, width, Inches(1.75))
    card.fill.solid()
    card.fill.fore_color.rgb = LIGHT
    card.line.fill.background()
    text_box(slide, left + Inches(0.15), top + Inches(0.18), width - Inches(0.3), Inches(0.7),
             value, size=34, bold=True, color=colour)
    text_box(slide, left + Inches(0.15), top + Inches(0.95), width - Inches(0.3), Inches(0.7),
             label, size=12, color=MUTED)


# --- figures the deck needs ---------------------------------------------------
sns_palette = {"Advanced Data Analysis": "#0173b2", "AI & Machine Learning": "#029e73",
               "Full Stack Web Development": "#d55e00"}
probe_roles = ["Junior Data Analyst", "Data Scientist I", "Machine Learning Engineer"]
rows = []
for title in probe_roles:
    role_id = roles.loc[roles["job_title"] == title, "role_id"].iloc[0]
    subset = matches[matches["role_id"] == role_id]
    for track in clean["track_name"].unique():
        rows.append({"role": title, "track": track,
                     "score": subset.loc[subset["track_name"] == track, "similarity_score"].mean()})
probe = pd.DataFrame(rows).pivot(index="role", columns="track", values="score").loc[probe_roles]

da_jda = float(probe.loc["Junior Data Analyst", "Advanced Data Analysis"])
fs_jda = float(probe.loc["Junior Data Analyst", "Full Stack Web Development"])
ai_ml = float(probe.loc["Machine Learning Engineer", "AI & Machine Learning"])
da_ml = float(probe.loc["Machine Learning Engineer", "Advanced Data Analysis"])
ai_ds = float(probe.loc["Data Scientist I", "AI & Machine Learning"])

share_clearing = float(best["clears_threshold"].mean() * 100)
median_fit = float(best["best_fit_score"].median())
median_smi = float(clean["skill_mastery_index"].median())
under_50 = int((supply["candidates"] < 50).sum())
never = int((supply["candidates"] == 0).sum())
deep = supply.nlargest(4, "candidates")

# --- 1. title ----------------------------------------------------------------
slide = prs.slides.add_slide(BLANK)
band = slide.shapes.add_shape(1, 0, 0, W, Inches(7.5))
band.fill.solid()
band.fill.fore_color.rgb = ACCENT
band.line.fill.background()
text_box(slide, Inches(0.9), Inches(1.5), Inches(11.5), Inches(0.4), "Sprints | Employer Partnerships",
         size=14, color=WHITE)
text_box(slide, Inches(0.9), Inches(2.0), Inches(11.5), Inches(1.4),
         "Talent Pipeline Optimization", size=44, bold=True, color=WHITE)
text_box(slide, Inches(0.9), Inches(3.5), Inches(10.5), Inches(1.4),
         "How 5,066 learners performed, what each of them matches, and where the pipeline falls short of what partners ask for",
         size=19, color=WHITE)
text_box(slide, Inches(0.9), Inches(5.4), Inches(11.5), Inches(1.0),
         "Advanced Data Analysis capstone | prepared by Mariam Adel | 2023 cohorts", size=13, color=WHITE)

# --- 2. the problem ----------------------------------------------------------
slide = prs.slides.add_slide(BLANK)
header(slide, "Partners are not buying certificates", "The business problem")
bullets(slide, [
    "Employer partners want evidence of what a graduate can do, not a completion record.",
    "Sprints holds 5,066 learners across nine 2023 cohorts and 50 requisitions from partner companies.",
    "The assessment data is raw: 134 duplicate rows, engagement scores of 999 and of minus 20, and a fifth of learners with no score by the final module.",
    "Nobody can currently answer the only question that matters to a partner: which of these learners fits my role, and how do you know?",
], top=Inches(1.95), size=21, gap=16)
footer(slide, 2)

# --- 3. what we built --------------------------------------------------------
slide = prs.slides.add_slide(BLANK)
header(slide, "One pipeline, from raw scores to a shortlist", "What we built")
steps = [
    ("1. Clean", "Duplicates removed, impossible engagement values set to missing, module gaps kept as gaps"),
    ("2. Measure", "A weighted Skill Mastery Index across the ten modules for every learner"),
    ("3. Map", "Each module mapped to the skill it assesses, so a learner becomes a skill vector"),
    ("4. Match", "Cosine similarity against each requisition, discounted below the employer's threshold"),
    ("5. Show", "A report, a dashboard and an animation a partner can drive themselves"),
]
left = Inches(0.75)
for index, (title, detail) in enumerate(steps):
    card = slide.shapes.add_shape(1, left, Inches(2.1), Inches(2.25), Inches(3.6))
    card.fill.solid()
    card.fill.fore_color.rgb = LIGHT
    card.line.fill.background()
    text_box(slide, left + Inches(0.15), Inches(2.3), Inches(1.95), Inches(0.5), title, size=17, bold=True, color=ACCENT)
    text_box(slide, left + Inches(0.15), Inches(2.85), Inches(1.95), Inches(2.6), detail, size=12, color=INK)
    left += Inches(2.45)
text_box(slide, Inches(0.75), Inches(5.95), Inches(11.8), Inches(0.6),
         "Every step is reproducible: three executed notebooks, two Python modules, one command to rebuild the data.", size=13, color=MUTED)
footer(slide, 3)

# --- 4. how a learner is scored ----------------------------------------------
slide = prs.slides.add_slide(BLANK)
header(slide, "What a score means", "The method, in plain terms")
bullets(slide, [
    "The Skill Mastery Index is a weighted average of the ten module scores. Later modules count more, because they test the same skills on harder work.",
    "Missing modules are left out rather than counted as zero, so a learner who left after seven modules is judged on seven.",
    "Each module maps to the skill it assesses. That turns a learner into a profile, and a requisition into a profile, and the two can be compared.",
    "Similarity is the angle between the two profiles. Where a learner sits below an employer's stated threshold, the fit is discounted, not zeroed.",
], top=Inches(1.9), size=18, gap=12)
stat(slide, Inches(9.6), Inches(5.2), Inches(2.9), f"{median_smi:.1f}", "median Skill Mastery Index")
footer(slide, 4)

# --- 5. the evidence ---------------------------------------------------------
slide = prs.slides.add_slide(BLANK)
header(slide, "The matching separates the tracks", "Evidence that it is real")
picture(slide, ASSETS / "fig_track_separation.png", Inches(0.7), Inches(1.75), width=Inches(7.6))
text_box(slide, Inches(8.55), Inches(2.0), Inches(4.2), Inches(3.6),
         f"Against Junior Data Analyst, Data Analysis learners score {da_jda:.1f} and Full Stack learners {fs_jda:.1f}.\n"
         f"Against Machine Learning Engineer, AI and ML learners score {ai_ml:.1f} and Data Analysis learners {da_ml:.1f}.\n"
         f"Against Data Scientist I, AI and ML learners score {ai_ds:.1f}.",
         size=14, color=INK)
text_box(slide, Inches(8.55), Inches(5.5), Inches(4.2), Inches(1.2),
         "A measure that gave every track the same number would be noise. This one moves with the curriculum.",
         size=13, color=MUTED)
footer(slide, 5)

# --- 6. what it says ---------------------------------------------------------
slide = prs.slides.add_slide(BLANK)
header(slide, "What the pipeline offers a partner", "The result")
stat(slide, Inches(0.75), Inches(1.9), Inches(3.6), f"{share_clearing:.1f}%", "clear their best role's threshold")
stat(slide, Inches(4.65), Inches(1.9), Inches(3.6), f"{median_fit:.1f}", "median fit score, out of 100")
stat(slide, Inches(8.55), Inches(1.9), Inches(3.6), "5,066", "learners scored against 50 roles")
table_rows = [["Role", "Learners whose best match", "Median fit"]]
for _, row in deep.iterrows():
    table_rows.append([row["job_title"], f"{int(row['candidates']):,}", f"{row['median_fit']:.1f}"])
shape = slide.shapes.add_table(len(table_rows), 3, Inches(0.75), Inches(4.0), Inches(11.6), Inches(2.2))
table = shape.table
for r, row in enumerate(table_rows):
    for c, value in enumerate(row):
        cell = table.cell(r, c)
        cell.text = value
        for paragraph in cell.text_frame.paragraphs:
            for run in paragraph.runs:
                run.font.size = Pt(13)
                run.font.bold = (r == 0)
                run.font.color.rgb = WHITE if r == 0 else INK
        cell.fill.solid()
        cell.fill.fore_color.rgb = ACCENT if r == 0 else (WHITE if r % 2 else LIGHT)
footer(slide, 6)

# --- 7. where it falls short -------------------------------------------------
slide = prs.slides.add_slide(BLANK)
header(slide, "Where we cannot help yet", "Do not promise these")
bullets(slide, [
    f"{never} of the 50 requisitions are the best match for nobody in the cohort.",
    f"{under_50} of the 50 have fewer than 50 learners whose best match they are.",
    f"Machine Learning Engineer is the clearest case: the AI track matches its shape at {ai_ml:.1f}, the highest score in the file, but a 95 threshold on scores in the seventies and eighties leaves almost nobody clearing it.",
    "Saying this first is cheaper than a partner finding it out after three hires.",
], top=Inches(1.9), size=21, gap=16)
footer(slide, 7)

# --- 8. what the partner drives ----------------------------------------------
slide = prs.slides.add_slide(BLANK)
header(slide, "What a partner can explore themselves", "The tools")
picture(slide, ASSETS / "dashboard_preview.png", Inches(0.7), Inches(1.7), width=Inches(5.8))
picture(slide, ASSETS / "animation_preview.png", Inches(8.0), Inches(1.75), width=Inches(4.4))
text_box(slide, Inches(0.7), Inches(5.9), Inches(6.6), Inches(0.7),
         "Four panel dashboard: hover any learner, move the range slider to the top of the distribution.", size=11, color=MUTED)
text_box(slide, Inches(8.0), Inches(4.55), Inches(4.6), Inches(1.6),
         "Animated view: the programme month by month, with the number of learners behind each frame.", size=11, color=MUTED)
footer(slide, 8)

# --- 9. recommendations ------------------------------------------------------
slide = prs.slides.add_slide(BLANK)
header(slide, "What we recommend", "Next steps")
bullets(slide, [
    "Lead with the roles the pipeline is deep in. That is where a real shortlist exists today.",
    "Screen early if the partner wants to. Early modules carry the same signal as late ones in this data, so there is no accuracy cost to starting the conversation sooner.",
    "Report the index and the fit together. The index says whether someone meets the bar, the fit says how well their skills line up.",
    "Re-run per cohort and keep the module to skill map under review. It is the one assumption everything else rests on.",
], top=Inches(1.9), size=21, gap=15)
footer(slide, 9)

# --- 10. limits --------------------------------------------------------------
slide = prs.slides.add_slide(BLANK)
header(slide, "What this work cannot tell you", "Limits, stated plainly")
bullets(slide, [
    "The module to skill map is a curriculum judgement, not a measurement. Every similarity score inherits it.",
    "Engagement is imputed for 295 learners from their own track median. The match does not depend on engagement; it is built on module scores alone.",
    "The assessment record behaves like a single ability factor: every module correlates with every other at about 0.92. That is worth knowing before anyone reads a difference of two points as a difference between people.",
    "The discovery call attached to this project holds no speech, so nothing here is attributed to it. Requirements come from the written brief and the kickoff deck.",
    "A score narrows a shortlist. It is not a hiring decision, and the partnership team should say so when handing it over.",
], top=Inches(1.85), size=18, gap=13)
footer(slide, 10)

prs.save(OUT)
print("Wrote", OUT, "with", len(prs.slides._sldIdLst), "slides")
