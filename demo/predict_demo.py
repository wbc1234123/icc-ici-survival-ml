# -*- coding: utf-8 -*-
"""Demonstration script: applies the de-identified final OS and PFS models to synthetic example patients."""
import sys
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "models"))
from inference import predict_raw_patients


def main():
    demo_csv = Path(__file__).resolve().parent / "synthetic_patients_demo.csv"
    df = pd.read_csv(demo_csv, encoding="utf-8-sig")
    preds = predict_raw_patients(df.drop(columns=["synthetic_id"]))
    result = pd.concat([df[["synthetic_id", "临床分期1，2，3，4", "ALB（< 35 g/L）", "边界清", "CA199_变化率"]], preds], axis=1)
    print("=== Calibrated 12-, 18-, and 24-month OS & PFS Event Risk Predictions (10 Synthetic Patients) ===")
    print(result.to_string(index=False))


if __name__ == "__main__":
    main()
