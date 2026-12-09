# Pipeline Execution Order

1. `python code/s01_data.py` — Deterministic 43-variable preprocessing and survival outcome construction.
2. `python code/s02_nested_cv.py` — Repeated nested cross-validation (`5 × 5` outer, `3` inner folds) across 47 workflows + `AUTO` + full-cohort refit.
3. `python code/s03_simple_models.py` — External `ALBI`, parsimonious `ridge-Cox`, 2-variable score, and 39-variable pretreatment-only benchmarks.
4. `python code/s04_evaluate.py` — Out-of-fold C-index, IPCW tAUC, Brier score, calibration, and shared-bootstrap paired comparisons.
5. `python code/s05_final_shap.py` — Final refitted models (`OS: RFE-Cox + XGBoost-Cox`; `PFS: Extra survival trees`) and interventional probability `SHAP`.
6. `python code/s06_within_stage.py` — Exploratory within-stage (AJCC 8th-edition stages III and IV) stratification and 5-repeat consistency.
7. `python code/s07_landmark.py` — Fixed out-of-fold landmark sensitivity (`42`, `63`, and `90` days).
8. `python code/s09_table1.py` — Cohort baseline summary (`Table 1`).
9. `python code/s10_revision_analyses.py` — Risk-set refitted conditional landmark sensitivity models (`42/63/90` days), 25-fold predictor stability, molecular subsets, and bidirectional `LOCO` validation.
10. `python code/s08_figures.py` — Publication-ready main (`Fig1–Fig7`) and supplementary (`FigS1–FigS3`) figures.
