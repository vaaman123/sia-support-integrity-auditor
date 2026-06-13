"""
predict.py — Inference script for SIA (Support Integrity Auditor)
Accepts a CSV file and outputs predictions + Evidence Dossiers.

Usage:
    python predict.py --input tickets.csv --output results/
    python predict.py --input tickets.csv --output results/ --model models/sia_model.pkl
"""

import sys
import json
import pickle
import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from src.classifier import build_features
from src.dossier_generator import generate_dossier

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

PRIORITY_NUMERIC = {"Low": 1, "Medium": 2, "High": 3, "Critical": 4}
SEVERITY_LABELS = {1: "Low", 2: "Medium", 3: "High", 4: "Critical"}


def _infer_severity_from_score(score: float) -> str:
    if score < 0.25:   return "Low"
    elif score < 0.50: return "Medium"
    elif score < 0.75: return "High"
    else:              return "Critical"


def predict_csv(
    input_path: str,
    output_dir: str = "outputs",
    model_path: str = "models/sia_model.pkl",
):
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    # Load model
    logger.info(f"Loading model from {model_path} …")
    with open(model_path, "rb") as f:
        artefacts = pickle.load(f)
    clf = artefacts["clf"]
    tfidf_model = artefacts["tfidf_model"]

    # Load data
    logger.info(f"Loading tickets from {input_path} …")
    df = pd.read_csv(input_path)
    logger.info(f"Loaded {len(df):,} tickets")

    # Build features and predict
    X, _, _, _ = build_features(df, tfidf_model=tfidf_model, fit=False)
    preds = clf.predict(X)
    probs = clf.predict_proba(X)[:, 1]

    # Infer severity for dossier generation
    df = df.copy()
    df["mismatch_label"] = preds
    df["mismatch_confidence"] = probs

    # Compute inferred severity and delta for dossier
    scores = probs  # use confidence as a proxy for inferred severity score
    df["inferred_severity"] = [_infer_severity_from_score(s) for s in scores]
    assigned_numeric = df["Priority_Level"].map(PRIORITY_NUMERIC).fillna(2).astype(int)
    inferred_numeric = df["inferred_severity"].map({v: k for k, v in SEVERITY_LABELS.items()}).fillna(2).astype(int)
    df["severity_delta"] = inferred_numeric - assigned_numeric
    # For model-flagged mismatches with delta=0, classify as marginal Hidden Crisis
    df["mismatch_type"] = np.where(
        df["severity_delta"] > 0, "Hidden Crisis",
        np.where(df["severity_delta"] < 0, "False Alarm",
        np.where(df["mismatch_label"] == 1, "Hidden Crisis", "Consistent"))
    )

    # Build output summary CSV
    out_df = df[["Ticket_ID", "Priority_Level", "inferred_severity",
                 "mismatch_label", "mismatch_confidence", "mismatch_type", "severity_delta"]].copy()
    out_df.columns = ["ticket_id", "assigned_priority", "inferred_severity",
                      "is_mismatch", "confidence", "mismatch_type", "severity_delta"]
    out_csv = Path(output_dir) / "predictions.csv"
    out_df.to_csv(out_csv, index=False)
    logger.info(f"Predictions saved to {out_csv}")

    # Generate dossiers for mismatched tickets
    dossiers = []
    mismatch_mask = df["mismatch_label"] == 1
    mismatch_rows = df[mismatch_mask].reset_index(drop=True)
    mismatch_probs = probs[mismatch_mask.values]
    for i, (_, row) in enumerate(mismatch_rows.iterrows()):
        conf = float(mismatch_probs[i])
        dossier = generate_dossier(row, conf)
        dossiers.append(dossier)

    out_json = Path(output_dir) / "dossiers.json"
    with open(out_json, "w") as f:
        json.dump(dossiers, f, indent=2)
    logger.info(f"Dossiers saved to {out_json} ({len(dossiers)} mismatched tickets)")

    # Summary — all counts derived from model predictions for consistency
    total = len(df)
    n_mismatch = int(preds.sum())
    # mismatch_type for flagged tickets only
    flagged_types = df.loc[df["mismatch_label"] == 1, "mismatch_type"]
    n_hidden = int((flagged_types == "Hidden Crisis").sum())
    n_false  = int((flagged_types == "False Alarm").sum())

    summary = {
        "total_tickets": total,
        "mismatched": n_mismatch,
        "mismatch_rate_pct": round(n_mismatch / total * 100, 2),
        "hidden_crisis": n_hidden,
        "false_alarm": n_false,
        "avg_confidence": round(float(probs[preds == 1].mean()), 4) if n_mismatch > 0 else 0.0,
    }
    out_summary = Path(output_dir) / "summary.json"
    with open(out_summary, "w") as f:
        json.dump(summary, f, indent=2)

    logger.info(f"\n{'='*50}")
    logger.info("PREDICTION SUMMARY")
    logger.info(f"{'='*50}")
    for k, v in summary.items():
        logger.info(f"  {k}: {v}")

    return out_df, dossiers, summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="SIA Inference Script")
    parser.add_argument("--input",  required=True, help="Path to input CSV file")
    parser.add_argument("--output", default="outputs", help="Output directory")
    parser.add_argument("--model",  default="models/sia_model.pkl", help="Path to trained model")
    args = parser.parse_args()
    predict_csv(args.input, args.output, args.model)
