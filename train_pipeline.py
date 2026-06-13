"""
train_pipeline.py — Standalone training script for SIA
Runs the full pipeline: pseudo-labeling → feature engineering → classifier training → dossier generation
"""

import sys
import json
import pickle
import logging
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

# Allow running from project root
sys.path.insert(0, str(Path(__file__).parent))
from src.pseudo_labeler import generate_pseudo_labels
from src.classifier import train_classifier, build_features
from src.dossier_generator import generate_all_dossiers, save_dossiers

import os
os.makedirs("outputs", exist_ok=True)
os.makedirs("models", exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    handlers=[logging.StreamHandler(), logging.FileHandler("outputs/train.log")]
)
logger = logging.getLogger(__name__)


def main(data_path: str = "data/customer_support_tickets.csv",
         model_dir: str = "models",
         output_dir: str = "outputs"):

    Path(model_dir).mkdir(exist_ok=True)
    Path(output_dir).mkdir(exist_ok=True)

    # ── Load Data ─────────────────────────────────────────────────────────────
    logger.info(f"Loading dataset from {data_path} …")
    df = pd.read_csv(data_path)
    logger.info(f"Loaded {len(df):,} tickets. Columns: {list(df.columns)}")

    # ── Stage 1: Pseudo-Label Generation ─────────────────────────────────────
    logger.info("\n" + "="*60)
    logger.info("STAGE 1: PSEUDO-LABEL GENERATION")
    logger.info("="*60)
    df_labeled, pseudo_artefacts = generate_pseudo_labels(df)

    # Save pseudo-labeled data
    df_labeled.to_csv(f"{output_dir}/pseudo_labeled_data.csv", index=False)
    logger.info(f"Pseudo-labeled data saved to {output_dir}/pseudo_labeled_data.csv")

    # Save pseudo-label artefacts
    with open(f"{model_dir}/pseudo_artefacts.pkl", "wb") as f:
        pickle.dump(pseudo_artefacts, f)

    # ── Stage 2: Classifier Training ─────────────────────────────────────────
    logger.info("\n" + "="*60)
    logger.info("STAGE 2: CLASSIFIER TRAINING")
    logger.info("="*60)
    clf, tfidf_model, scaler, metrics, X_test, y_test, y_pred, y_prob = \
        train_classifier(df_labeled, model_dir=model_dir)

    # Save metrics (convert numpy types to native Python for JSON)
    metrics_out = {}
    for k, v in metrics.items():
        if k == "classification_report":
            continue
        elif k == "thresholds_met":
            metrics_out[k] = {tk: bool(tv) for tk, tv in v.items()}
        elif k == "confusion_matrix":
            metrics_out[k] = [[int(x) for x in row] for row in v]
        elif isinstance(v, (np.integer,)):
            metrics_out[k] = int(v)
        elif isinstance(v, (np.floating,)):
            metrics_out[k] = float(v)
        elif isinstance(v, (np.bool_,)):
            metrics_out[k] = bool(v)
        else:
            metrics_out[k] = v
    metrics_out["signal_agreement"] = float(pseudo_artefacts["signal_agreement"])
    with open(f"{output_dir}/metrics.json", "w") as f:
        json.dump(metrics_out, f, indent=2)
    logger.info(f"Metrics saved to {output_dir}/metrics.json")

    # Print final metrics table
    logger.info("\n" + "="*60)
    logger.info("FINAL METRICS SUMMARY")
    logger.info("="*60)
    logger.info(f"  Binary Accuracy    : {metrics['accuracy']*100:.2f}%  (threshold ≥83%)")
    logger.info(f"  Macro F1 Score     : {metrics['macro_f1']:.4f}  (threshold ≥0.82)")
    logger.info(f"  Recall Consistent  : {metrics['recall_consistent']:.4f}  (threshold ≥0.78)")
    logger.info(f"  Recall Mismatch    : {metrics['recall_mismatch']:.4f}  (threshold ≥0.78)")
    logger.info(f"  Signal Agreement   : {pseudo_artefacts['signal_agreement']:.4f}")
    logger.info(f"  All Thresholds Met : {all(metrics['thresholds_met'].values())}")

    # ── Stage 3: Evidence Dossier Generation ─────────────────────────────────
    logger.info("\n" + "="*60)
    logger.info("STAGE 3: DOSSIER GENERATION")
    logger.info("="*60)

    # Load model and predict on full dataset
    with open(f"{model_dir}/sia_model.pkl", "rb") as f:
        artefacts = pickle.load(f)

    X_all, _, _, _ = build_features(df_labeled, tfidf_model=artefacts["tfidf_model"], fit=False)
    all_probs = artefacts["clf"].predict_proba(X_all)[:, 1]
    # Keep pseudo-labels as ground truth; use model probs for dossier confidence
    dossiers = generate_all_dossiers(df_labeled, all_probs)
    save_dossiers(dossiers, f"{output_dir}/dossiers.json")

    # Save a sample of 20 dossiers for quick review
    sample_dossiers = dossiers[:20]
    with open(f"{output_dir}/sample_dossiers.json", "w") as f:
        json.dump(sample_dossiers, f, indent=2)

    logger.info(f"\nTraining complete! Outputs in {output_dir}/")
    logger.info(f"  - pseudo_labeled_data.csv")
    logger.info(f"  - metrics.json")
    logger.info(f"  - dossiers.json ({len(dossiers)} dossiers)")
    logger.info(f"  - sample_dossiers.json (first 20)")

    return metrics, dossiers


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train SIA pipeline")
    parser.add_argument("--data", default="data/customer_support_tickets.csv", help="Path to CSV data")
    parser.add_argument("--model-dir", default="models", help="Model output directory")
    parser.add_argument("--output-dir", default="outputs", help="Output directory")
    args = parser.parse_args()
    main(args.data, args.model_dir, args.output_dir)
