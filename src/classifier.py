"""
Stage 2: Feature Engineering + XGBoost Classifier Training
Uses pseudo-labels from Stage 1 to train a binary mismatch detector.
"""

import numpy as np
import pandas as pd
import pickle
import logging
import re
from pathlib import Path

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import LabelEncoder, MinMaxScaler
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (accuracy_score, f1_score, classification_report,
                              confusion_matrix, recall_score)
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from imblearn.over_sampling import SMOTE
from imblearn.combine import SMOTETomek
import xgboost as xgb
from scipy.sparse import hstack, csr_matrix

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

PRIORITY_NUMERIC = {"Low": 1, "Medium": 2, "High": 3, "Critical": 4}
CHANNEL_MAP = {"Chat": 0, "Email": 1, "Web Form": 2}
CATEGORY_MAP = {"Technical": 4, "Billing": 3, "Account": 2, "General Inquiry": 1, "Fraud": 5}


def build_features(df: pd.DataFrame, tfidf_model=None, fit=True):
    """
    Builds feature matrix combining:
    - TF-IDF on subject+description (text)
    - Structured metadata: channel, category, resolution time, assigned priority
    - NLP signals (keyword counts, escalation flags)
    """
    text = (df["Ticket_Subject"].fillna("") + " " + df["Ticket_Description"].fillna(""))

    # TF-IDF
    if fit or tfidf_model is None:
        tfidf_model = TfidfVectorizer(max_features=5000, ngram_range=(1, 2),
                                       sublinear_tf=True, min_df=2)
        X_text = tfidf_model.fit_transform(text)
    else:
        X_text = tfidf_model.transform(text)

    # Structured features
    meta = pd.DataFrame()
    meta["priority_numeric"] = df["Priority_Level"].map(PRIORITY_NUMERIC).fillna(2)
    meta["channel_enc"] = df["Ticket_Channel"].map(CHANNEL_MAP).fillna(1)
    meta["category_enc"] = df["Issue_Category"].map(CATEGORY_MAP).fillna(1)
    meta["resolution_time"] = df["Resolution_Time_Hours"].fillna(
        df["Resolution_Time_Hours"].median() if "Resolution_Time_Hours" in df.columns else 30
    )
    meta["log_resolution"] = np.log1p(meta["resolution_time"])

    # Text-derived features
    meta["text_length"] = text.apply(len)
    meta["exclamation_count"] = text.apply(lambda t: t.count("!"))
    meta["caps_word_count"] = text.apply(lambda t: len(re.findall(r"\b[A-Z]{3,}\b", t)))
    meta["question_count"] = text.apply(lambda t: t.count("?"))

    CRITICAL_KW = ["urgent", "critical", "emergency", "crash", "outage", "fraud",
                   "unauthorized", "breach", "down", "data loss", "not working",
                   "escalate", "lawsuit", "immediately", "asap"]
    HIGH_KW = ["problem", "issue", "wrong", "missing", "delayed", "slow",
               "frustrated", "cannot", "unable", "won't"]
    ESCALATION = ["still not resolved", "nobody helping", "cancel", "social media",
                  "third time", "second time", "worst experience"]

    tl = text.str.lower()
    meta["critical_kw_count"] = sum(tl.str.contains(kw, regex=False).astype(int) for kw in CRITICAL_KW)
    meta["high_kw_count"] = sum(tl.str.contains(kw, regex=False).astype(int) for kw in HIGH_KW)
    meta["escalation_flag"] = sum(tl.str.contains(ph, regex=False).astype(int) for ph in ESCALATION).clip(0, 1)

    scaler = MinMaxScaler()
    X_meta = scaler.fit_transform(meta.values)

    X_combined = hstack([X_text, csr_matrix(X_meta)])
    return X_combined, tfidf_model, scaler, meta.columns.tolist()


def train_classifier(df_labeled: pd.DataFrame, model_dir: str = "models"):
    """
    Trains XGBoost binary classifier on pseudo-labeled data.
    Returns evaluation metrics and saves model artefacts.
    """
    Path(model_dir).mkdir(exist_ok=True)

    logger.info("Building feature matrix …")
    X, tfidf_model, scaler, feature_names = build_features(df_labeled, fit=True)
    y = df_labeled["mismatch_label"].values

    logger.info(f"Class distribution: {np.bincount(y)}")

    # Train / test split (stratified)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=42
    )

    # Address class imbalance with SMOTE
    logger.info("Applying SMOTETomek to balance classes …")
    try:
        smote = SMOTETomek(random_state=42)
        X_train_res, y_train_res = smote.fit_resample(X_train, y_train)
        logger.info(f"After resampling: {np.bincount(y_train_res)}")
    except Exception as e:
        logger.warning(f"SMOTETomek failed ({e}), using plain SMOTE")
        smote = SMOTE(random_state=42)
        X_train_res, y_train_res = smote.fit_resample(X_train, y_train)

    # XGBoost with scale_pos_weight as additional safeguard
    neg, pos = np.bincount(y_train_res)
    scale_pos = neg / pos if pos > 0 else 1.0

    logger.info("Training XGBoost classifier …")
    clf = xgb.XGBClassifier(
        n_estimators=100,
        max_depth=6,
        learning_rate=0.08,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=scale_pos,
        use_label_encoder=False,
        eval_metric="logloss",
        random_state=42,
        tree_method="hist",
        n_jobs=-1,
    )
    clf.fit(
        X_train_res, y_train_res,
        eval_set=[(X_test, y_test)],
        verbose=20,
    )

    # Evaluation
    y_pred = clf.predict(X_test)
    y_prob = clf.predict_proba(X_test)[:, 1]

    acc = accuracy_score(y_test, y_pred)
    f1  = f1_score(y_test, y_pred, average="macro")
    recall_per_class = recall_score(y_test, y_pred, average=None, labels=[0, 1])
    report = classification_report(y_test, y_pred, target_names=["Consistent", "Mismatched"])
    cm = confusion_matrix(y_test, y_pred)

    logger.info(f"\n{'='*50}\nEVALUATION RESULTS\n{'='*50}")
    logger.info(f"Binary Accuracy    : {acc*100:.2f}%")
    logger.info(f"Macro F1 Score     : {f1:.4f}")
    logger.info(f"Per-Class Recall   : Consistent={recall_per_class[0]:.4f}, Mismatch={recall_per_class[1]:.4f}")
    logger.info(f"\n{report}")

    # Check thresholds
    thresholds_met = {
        "accuracy_≥83%": acc >= 0.83,
        "macro_f1_≥0.82": f1 >= 0.82,
        "recall_consistent_≥0.78": recall_per_class[0] >= 0.78,
        "recall_mismatch_≥0.78": recall_per_class[1] >= 0.78,
    }
    logger.info(f"Threshold checks: {thresholds_met}")

    metrics = {
        "accuracy": float(acc),
        "macro_f1": float(f1),
        "recall_consistent": float(recall_per_class[0]),
        "recall_mismatch": float(recall_per_class[1]),
        "classification_report": report,
        "confusion_matrix": cm.tolist(),
        "thresholds_met": thresholds_met,
    }

    # Save artefacts
    artefacts = {
        "clf": clf,
        "tfidf_model": tfidf_model,
        "scaler": scaler,
        "feature_names": feature_names,
        "metrics": metrics,
    }
    with open(f"{model_dir}/sia_model.pkl", "wb") as f:
        pickle.dump(artefacts, f)
    logger.info(f"Model saved to {model_dir}/sia_model.pkl")

    return clf, tfidf_model, scaler, metrics, X_test, y_test, y_pred, y_prob


def load_model(model_path: str = "models/sia_model.pkl"):
    with open(model_path, "rb") as f:
        return pickle.load(f)


def predict_single(ticket: dict, artefacts: dict) -> dict:
    """Predict mismatch for a single ticket dict."""
    df = pd.DataFrame([ticket])
    X, _, _, _ = build_features(df, tfidf_model=artefacts["tfidf_model"], fit=False)
    clf = artefacts["clf"]
    pred = clf.predict(X)[0]
    prob = clf.predict_proba(X)[0][1]
    return {"mismatch": int(pred), "confidence": float(prob)}


def predict_batch(df: pd.DataFrame, artefacts: dict) -> pd.DataFrame:
    """Predict mismatch for a DataFrame of tickets."""
    X, _, _, _ = build_features(df, tfidf_model=artefacts["tfidf_model"], fit=False)
    clf = artefacts["clf"]
    preds = clf.predict(X)
    probs = clf.predict_proba(X)[:, 1]
    df = df.copy()
    df["mismatch_pred"] = preds
    df["mismatch_confidence"] = probs
    return df
