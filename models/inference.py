# -*- coding: utf-8 -*-
"""Standalone, dependency-light inference module for the de-identified OS and PFS survival models.

Loads pure JSON model specifications (OS: RFE-Cox + XGBoost-Cox; PFS: Extra survival trees,
containing zero patient-level training records) and outputs calibrated 12-, 18-, and 24-month
cumulative event probabilities.
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.special import expit, logit

MODELS_DIR = Path(__file__).resolve().parent
OS_MODEL_FILE = "OS_RFECox_XGBoostCox_model.json"
PFS_MODEL_FILE = "PFS_ExtraSurvivalTrees_model.json"


def _as_cat(v):
    if pd.isna(v):
        return np.nan
    if isinstance(v, (float, int, np.number)) and float(v).is_integer():
        return str(int(v))
    return str(v).strip()


def preprocess_raw_43_dataframe(df_raw, spec):
    """Applies deterministic 43-variable transformations (log1p for skewed labs, signed log1p for % changes)."""
    X = pd.DataFrame(index=np.arange(len(df_raw)))
    cont = set(spec["continuous_fields"])
    log1p_set = set(spec["log1p_fields"])
    slog_set = set(spec["signed_log1p_fields"])
    for f in spec["fields_43_order"]:
        if f not in df_raw.columns:
            raise KeyError(f"Missing required input column: {f}")
        s = df_raw[f].copy()
        if f in cont:
            s = pd.to_numeric(s, errors="coerce").astype(float)
        if f in log1p_set:
            s = np.log1p(np.clip(s, 0.0, None))
        elif f in slog_set:
            s = np.sign(s) * np.log1p(np.abs(s))
        if f not in cont:
            s = s.map(_as_cat)
        X[f] = s
    return X


def encode_design_matrix(X_transformed, spec):
    enc = spec["encoder"]
    blocks = []
    for f in enc["cols"]:
        r = enc["rules"][f]
        s = X_transformed[f]
        if r["kind"] == "num":
            blocks.append(pd.to_numeric(s, errors="coerce").fillna(r["fill_median"]).to_numpy(float)[:, None])
        else:
            v = s.fillna("未知").astype(str)
            v = v.where(v.isin(r["common"]), "其他低频")
            blocks.append(np.column_stack([(v == z).astype(float) for z in r["levels"]]))
    z = np.column_stack(blocks)[:, np.asarray(enc["keep_mask"], bool)]
    if spec.get("scaled_input", False):
        mean = np.asarray(enc["scaler_mean"], float)
        scale = np.asarray(enc["scaler_scale"], float)
        z = (z - mean) / scale
    return z[:, np.asarray(spec["selected_mask"], bool)]


def _recalibrate(raw_prob, intercept, slope):
    return expit(intercept + slope * logit(np.clip(raw_prob, 1e-6, 1.0 - 1e-6)))


def predict_from_transformed(X_transformed, endpoint="OS", calibrated=True):
    """Predicts (n, 3) cumulative event probabilities at 12, 18, and 24 months from transformed 43 features."""
    fname = OS_MODEL_FILE if endpoint.upper() == "OS" else PFS_MODEL_FILE
    spec = json.loads((MODELS_DIR / fname).read_text(encoding="utf-8"))
    a = encode_design_matrix(X_transformed, spec)
    if endpoint.upper() == "OS":
        bst = xgb.Booster()
        bst.load_model(bytearray(json.dumps(spec["xgb_booster"]).encode("utf-8")))
        margin = bst.predict(xgb.DMatrix(a), output_margin=True)
        rr = np.exp(np.clip(margin - spec["xgb_center_margin"], -30.0, 30.0))
        base = np.asarray(spec["breslow_cumhaz_at_horizons"], float)
        raw_p = -np.expm1(-rr[:, None] * base[None, :])
    else:
        n = len(a)
        surv_sum = np.zeros((n, 3), float)
        for tr in spec["trees"]:
            ch_l = tr["children_left"]
            ch_r = tr["children_right"]
            feat = tr["feature"]
            thr = tr["threshold"]
            leaves = tr["leaf_survival_12_18_24m"]
            for i in range(n):
                node = 0
                while ch_l[node] != -1:
                    node = ch_l[node] if a[i, feat[node]] <= thr[node] else ch_r[node]
                surv_sum[i] += leaves[str(node)]
        raw_p = 1.0 - (surv_sum / len(spec["trees"]))
    if not calibrated:
        return raw_p
    return _recalibrate(raw_p, spec["recalibration_intercept"], spec["recalibration_slope"])


def predict_raw_patients(df_raw_43, calibrated=True):
    """End-to-end prediction from raw clinical/CT units for both OS and PFS at 12, 18, and 24 months."""
    os_spec = json.loads((MODELS_DIR / OS_MODEL_FILE).read_text(encoding="utf-8"))
    X_trans = preprocess_raw_43_dataframe(df_raw_43, os_spec)
    p_os = predict_from_transformed(X_trans, "OS", calibrated=calibrated)
    p_pfs = predict_from_transformed(X_trans, "PFS", calibrated=calibrated)
    out = pd.DataFrame(index=df_raw_43.index)
    for k, mo in enumerate([12, 18, 24]):
        out[f"OS_death_risk_{mo}m"] = np.round(p_os[:, k], 4)
    for k, mo in enumerate([12, 18, 24]):
        out[f"PFS_event_risk_{mo}m"] = np.round(p_pfs[:, k], 4)
    return out
