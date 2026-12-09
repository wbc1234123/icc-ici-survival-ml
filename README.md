# Machine Learning Survival Prediction in Advanced Intrahepatic Cholangiocarcinoma Treated with ICI-Based Therapy

This repository provides the complete reproducible analysis pipeline and de-identified final fitted survival models accompanying the manuscript:

> **Machine learning prediction of overall survival and progression free survival in advanced intrahepatic cholangiocarcinoma treated with immune checkpoint inhibitor based therapy**

---

## Repository Structure

- `models/` — **De-identified serialised final models (pure human-auditable JSON, containing zero patient-level records):**
  - `OS_RFECox_XGBoostCox_model.json`: Final refitted OS model (`RFE-Cox + XGBoost-Cox`, 14 retained predictors / 14 active split predictors), feature encoder rules, centering constant, Breslow cumulative baseline hazards at 12/18/24 months, and IPCW logit-recalibration parameters.
  - `PFS_ExtraSurvivalTrees_model.json`: Final refitted PFS model (`Extra survival trees`, 40/43 active predictors), feature encoder rules, decision tree split structures and leaf survival estimates at 12/18/24 months, and IPCW logit-recalibration parameters.
  - `inference.py`: Standalone Python inference module for predicting calibrated 12-, 18-, and 24-month OS and PFS cumulative event probabilities on new cases.
- `demo/` & `data/` — **Ready-to-run synthetic inference example:**
  - `synthetic_patients_demo.csv`: 10 synthetic illustrative patient profiles (containing no real patient data).
  - `predict_demo.py`: End-to-end demonstration script outputting calibrated 12-, 18-, and 24-month risk estimates.
- `code/` — **Complete reproducible model development and validation pipeline (TRIPOD+AI compliant):**
  - `s01_data.py` – `s10_revision_analyses.py`, `icc_*.py`, and `run_all.py` (execution sequence documented in `RUN_ORDER.md`).
- `docs/predictor_schema_43vars.csv` — Variable dictionary, units, coding rules, and deterministic transformations for all 43 candidate predictors (39 pretreatment + 4 early dynamic).

---

## Quick Start: Applying the Fitted Models to New Data

```bash
pip install -r requirements.txt
python demo/predict_demo.py
```

---

## Data Privacy & Ethics Note

In accordance with institutional ethics regulations and patient privacy protections, individual-level clinical and imaging patient datasets are not publicly posted in this repository. All serialised files in `models/` have been stripped of patient identifiers, individual event/censoring times, and training sample arrays, retaining exclusively mathematical model parameters required for out-of-sample risk estimation.
