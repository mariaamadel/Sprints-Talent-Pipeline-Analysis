# Sprints Talent Pipeline Optimization

Employer partner analytics for the 2023 cohorts. The project takes the raw assessment extract, cleans it, builds a weighted Skill Mastery Index per learner, and scores every learner against the 50 requisitions in the partner file using NumPy linear algebra. It was built as the Advanced Data Analysis graduation project for Sprints, and it draws on all three sprints of the bundle: the decision workflow from Intro to Data Science, the cleaning and feature engineering from Data Analysis with Python, and the static and interactive visualisation from Data Visualization with Python.

Prepared by Mariam Adel.

## Structure

```
sprints_talent_analytics/
  data/
    raw/
      sprints_cohort_data_2023.csv         the 5,200 row extract, as delivered
      employer_partner_requirements.json   the 50 requisitions, as delivered
      client_kickoff_deck.pptx             the client deck, as delivered
    processed/
      cohort_clean.csv                     cleaned cohort with the Skill Mastery Index
      learner_role_matches.csv             best matching role per learner
      cohort_demographic_summary.csv       median index and engagement by cohort and group
      role_supply.csv                      how many learners match each role
      program_timeline.csv                 average score and engagement by track and month
      cleaning_report.json                 every cleaning count
  notebooks/
    01_data_cleaning_and_eda.ipynb         workflow, cleaning, Matplotlib panel, Seaborn heatmap
    02_feature_engineering_numpy.ipynb     index, melt, similarity matrix, summary table
    03_visualization_dashboard.ipynb       Plotly dashboard, animation, PyGWalker
  src/
    data_processor.py                      every transformation, vectorised
    visualizer.py                          the two static figures and the two interactive products
  docs/
    talent_pipeline_report.pdf             the analytical report
    build_report.py                        rebuilds the report from the processed data
    client_kickoff_deck.pdf                the client deck as PDF
  assets/
    fig_static_score_panel.png             Matplotlib panel, histogram and boxplot
    fig_correlation_heatmap.png            annotated Seaborn heatmap
    fig_track_separation.png               similarity by track, the validation figure
    talent_dashboard.html                  four panel Plotly dashboard
    progression_animation.html             animated Plotly Express scatter
    client_discovery_call.mp3              the recorded discovery call, as delivered
    client_discovery_call.vtt              WebVTT stating that the recording holds no speech
```

## How to run it

```
pip install -r requirements.txt
jupyter notebook notebooks/01_data_cleaning_and_eda.ipynb
```

Run the notebooks in order. Notebook 02 writes `data/processed/`; notebooks 01 and 03 read what is there. The whole pipeline also runs without a notebook:

```
python -m src.data_processor
python docs/build_report.py
```

Paths are relative to the project root and the notebooks also work when Jupyter is started inside `notebooks/`. Every notebook executes end to end in a few seconds.

## The approach in one page

The decision this work supports is which learners Sprints presents to which partner, and how the partnership team describes cohort quality when it negotiates. The workflow runs from framing, through a measured audit of the data, to cleaning rules that are stated, applied and counted, to the two measures the decision needs, to a test of whether the result behaves sensibly, and finally to the report and the dashboards a partner can drive themselves.

The Skill Mastery Index is a weighted mean of the ten module scores with weights 1, 1, 1, 1, 2, 2, 2, 3, 3, 4. Later modules weigh more because they test the same skills on harder material, and because median module scores rise across the programme. Missing modules are excluded per learner and the remaining weights renormalised, so a learner who left after seven modules is scored on seven. Below four modules the index is left missing.

The match works because each track's ten modules map onto the skills that track teaches, which turns a learner into a vector over the same 60 skill vocabulary the requisitions use. Similarity is the cosine between the learner vector and the role vector, computed as one matrix product after row normalisation. The fit score multiplies that by the role's priority weight and discounts it by 15 percent where the learner sits below the employer's stated assessment threshold, so a near miss stays visible instead of disappearing.

The validation that matters: Advanced Data Analysis learners score 62.3 mean similarity against the Junior Data Analyst requisition while Full Stack learners score 32.2, and AI and Machine Learning learners score highest against Data Scientist I at 70.1 and Machine Learning Engineer at 61.9. A measure that returned the same number for every track would be noise.

## Key numbers

- 5,200 rows to 5,066 learners after removing 134 exact duplicates.
- 138 engagement values were impossible (18 at 999, 45 above 100, 75 negative) and were set to missing rather than clipped; 295 rows were then filled from their own track median, all flagged.
- 2,279 missing module scores were left as gaps rather than imputed.
- Median Skill Mastery Index 81.9, median engagement 78.0, median capstone 83.
- 40.9 percent of learners clear the assessment threshold of their best matching role; median best fit score 49.6.
- Mean similarity to Junior Data Analyst: Data Analysis 62.3, AI and ML 32.0, Full Stack 32.2. To Data Scientist I: AI and ML 70.1, Data Analysis 55.4, Full Stack 14.3. To Machine Learning Engineer: AI and ML 61.9, Data Analysis 31.9, Full Stack 16.0.

## Two environment limits, stated rather than worked around

PyGWalker is not installed in the environment this was built in, so the notebook cell that opens the drag and drop canvas is guarded: it reports the missing dependency and the notebook still executes end to end. Install it with `pip install pygwalker` and rerun that cell to get the canvas.

The recorded discovery call attached to this project contains no speech, verified with two independent transcription passes. Nothing in the analysis is attributed to it. The file is kept in `assets/` with a WebVTT sidecar that says so plainly, and the client's expectations are taken from the written brief and the kickoff deck.

## Environment

Python 3.10, pandas 2.3, numpy 2.2, matplotlib 3.10, seaborn 0.13, plotly 7.2, reportlab 3.6. No external BI tool and no machine learning framework, per the brief.
