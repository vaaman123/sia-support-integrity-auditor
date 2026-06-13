"""
Stage 1: Pseudo-Label Generation (Self-Supervised)
Fuses 3 independent signals to infer true ticket severity:
  1. Rule-based NLP (keyword density, escalation phrases, negation)
  2. Resolution-time regression (severity proxy)
  3. Embedding-based clustering (semantic urgency grouping via TF-IDF + cosine)
"""

import numpy as np
import pandas as pd
import re
import pickle
import logging
from sklearn.preprocessing import MinMaxScaler
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from scipy.sparse import hstack

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

# ── Signal 1: Rule-based NLP ─────────────────────────────────────────────────

CRITICAL_KEYWORDS = [
    "urgent", "critical", "emergency", "asap", "immediately", "severe",
    "broken", "crash", "crashing", "down", "outage", "data loss",
    "fraud", "unauthorized", "breach", "hacked", "stolen", "compromised",
    "cannot login", "can't login", "locked out", "access denied",
    "refund", "charged twice", "overcharged", "double charge",
    "not working", "failed", "failure", "error", "unacceptable",
    "legal", "lawsuit", "lawyer", "escalate", "supervisor", "manager",
    "losing money", "financial loss", "business impact", "production",
    "system down", "service unavailable", "corrupted", "deleted",
]

HIGH_KEYWORDS = [
    "problem", "issue", "wrong", "incorrect", "missing", "delayed",
    "slow", "freezing", "freezes", "timeout", "not responding",
    "confused", "frustrated", "disappointed", "unhappy", "annoyed",
    "cannot", "unable", "won't", "doesn't work", "still not",
    "waiting", "long time", "days", "weeks",
]

ESCALATION_PHRASES = [
    "please help", "still not resolved", "nobody helping", "ignored",
    "terrible service", "worst experience", "never again", "cancel",
    "switching provider", "going elsewhere", "social media", "review",
    "already contacted", "third time", "second time", "follow up",
]

NEGATION_INTENSIFIERS = ["not", "never", "no longer", "failed to", "unable to", "can't", "cannot"]


def _keyword_score(text: str) -> float:
    """Returns a 0-1 severity score based on keyword presence."""
    text_lower = text.lower()
    score = 0.0
    for kw in CRITICAL_KEYWORDS:
        if kw in text_lower:
            score += 3.0
    for kw in HIGH_KEYWORDS:
        if kw in text_lower:
            score += 1.5
    for ph in ESCALATION_PHRASES:
        if ph in text_lower:
            score += 2.0
    for neg in NEGATION_INTENSIFIERS:
        if neg in text_lower:
            score += 1.0
    # Exclamation marks / ALL CAPS as frustration signals
    exclamations = text.count("!")
    score += min(exclamations * 0.5, 2.0)
    caps_words = len(re.findall(r"\b[A-Z]{3,}\b", text))
    score += min(caps_words * 0.5, 2.0)
    return score


def signal_nlp(df: pd.DataFrame) -> np.ndarray:
    """Signal 1: Rule-based NLP severity score (normalised 0-1)."""
    logger.info("Computing NLP rule-based signal …")
    combined = (df["Ticket_Subject"].fillna("") + " " + df["Ticket_Description"].fillna(""))
    scores = combined.apply(_keyword_score).values.astype(float)
    scaler = MinMaxScaler()
    return scaler.fit_transform(scores.reshape(-1, 1)).flatten()


# ── Signal 2: Resolution-Time Regression ─────────────────────────────────────

def signal_resolution_time(df: pd.DataFrame) -> np.ndarray:
    """
    Signal 2: Resolution-time as severity proxy.
    We train a Ridge regression to predict resolution time from text,
    then use the RESIDUAL (actual - predicted) as the surprise signal.
    High actual vs. low predicted → underprioritised → higher severity.
    """
    logger.info("Computing resolution-time signal …")
    text = (df["Ticket_Subject"].fillna("") + " " + df["Ticket_Description"].fillna(""))
    tfidf = TfidfVectorizer(max_features=3000, ngram_range=(1, 2), sublinear_tf=True)
    X_text = tfidf.fit_transform(text)

    # Encode channel as one-hot
    channel_dummies = pd.get_dummies(df["Ticket_Channel"].fillna("Unknown"), prefix="ch")
    cat_dummies = pd.get_dummies(df["Issue_Category"].fillna("Unknown"), prefix="cat")
    from scipy.sparse import csr_matrix
    X_meta = csr_matrix(
        np.hstack([channel_dummies.values, cat_dummies.values]).astype(float)
    )
    X = hstack([X_text, X_meta])

    y = df["Resolution_Time_Hours"].fillna(df["Resolution_Time_Hours"].median()).values
    model = Ridge(alpha=1.0)
    model.fit(X, y)
    y_pred = model.predict(X)
    residual = y - y_pred  # positive = took longer than expected → mismatch candidate

    scaler = MinMaxScaler()
    return scaler.fit_transform(residual.reshape(-1, 1)).flatten(), tfidf, model, channel_dummies.columns.tolist(), cat_dummies.columns.tolist()


# ── Signal 3: Embedding-based Clustering ─────────────────────────────────────

def signal_embedding_cluster(df: pd.DataFrame, n_clusters: int = 6) -> np.ndarray:
    """
    Signal 3: TF-IDF + KMeans semantic urgency clustering.
    Clusters are ranked by their average resolution time to assign
    a severity tier (0=low … 1=critical).
    """
    logger.info("Computing embedding cluster signal …")
    text = (df["Ticket_Subject"].fillna("") + " " + df["Ticket_Description"].fillna(""))
    tfidf = TfidfVectorizer(max_features=5000, ngram_range=(1, 2), sublinear_tf=True)
    X = tfidf.fit_transform(text)
    km = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    labels = km.fit_predict(X)

    # Rank clusters by mean resolution time
    cluster_df = pd.DataFrame({"cluster": labels, "res_time": df["Resolution_Time_Hours"].values})
    cluster_rank = cluster_df.groupby("cluster")["res_time"].mean().rank(pct=True)
    severity_from_cluster = np.array([cluster_rank[c] for c in labels])
    return severity_from_cluster, km, tfidf


# ── Fusion & Pseudo-Label Generation ─────────────────────────────────────────

SIGNAL_WEIGHTS = {"nlp": 0.45, "resolution": 0.30, "cluster": 0.25}

PRIORITY_NUMERIC = {"Low": 1, "Medium": 2, "High": 3, "Critical": 4}
SEVERITY_NUMERIC = {0: 1, 1: 2, 2: 3, 3: 4}   # bins → numeric
SEVERITY_LABELS  = {1: "Low", 2: "Medium", 3: "High", 4: "Critical"}


def generate_pseudo_labels(df: pd.DataFrame):
    """
    Full pseudo-label generation pipeline.
    Returns df with new columns: inferred_severity_score, inferred_severity,
    assigned_numeric, mismatch_label, mismatch_type.
    Also returns artefacts dict for saving.
    """
    s_nlp = signal_nlp(df)
    s_res_tuple = signal_resolution_time(df)
    s_res, tfidf_res, ridge_model, ch_cols, cat_cols = s_res_tuple
    s_clust_tuple = signal_embedding_cluster(df)
    s_clust, km_model, tfidf_clust = s_clust_tuple

    # Fused score
    fused = (
        SIGNAL_WEIGHTS["nlp"] * s_nlp +
        SIGNAL_WEIGHTS["resolution"] * s_res +
        SIGNAL_WEIGHTS["cluster"] * s_clust
    )

    # Bin into 4 severity tiers
    bins = [0, 0.25, 0.50, 0.75, 1.01]
    labels = [1, 2, 3, 4]
    inferred_numeric = pd.cut(fused, bins=bins, labels=labels).astype(int)
    inferred_label = pd.Series(inferred_numeric).map(SEVERITY_LABELS)

    # Mismatch label
    assigned_numeric = df["Priority_Level"].map(PRIORITY_NUMERIC).fillna(2).astype(int)
    delta = inferred_numeric - assigned_numeric
    mismatch = (delta.abs() >= 1).astype(int)
    mismatch_type = np.where(
        delta > 0, "Hidden Crisis",
        np.where(delta < 0, "False Alarm", "Consistent")
    )

    df = df.copy()
    df["nlp_signal"] = s_nlp
    df["resolution_signal"] = s_res
    df["cluster_signal"] = s_clust
    df["fused_severity_score"] = fused
    df["inferred_severity_numeric"] = inferred_numeric
    df["inferred_severity"] = inferred_label
    df["assigned_numeric"] = assigned_numeric
    df["severity_delta"] = delta.values
    df["mismatch_label"] = mismatch
    df["mismatch_type"] = mismatch_type

    # Pairwise agreement between nlp and resolution signals
    nlp_bin = (s_nlp > 0.5).astype(int)
    res_bin = (s_res > 0.5).astype(int)
    agreement = (nlp_bin == res_bin).mean()
    logger.info(f"Signal pairwise agreement (NLP vs Resolution): {agreement:.4f}")

    artefacts = {
        "tfidf_res": tfidf_res,
        "ridge_model": ridge_model,
        "ch_cols": ch_cols,
        "cat_cols": cat_cols,
        "km_model": km_model,
        "tfidf_clust": tfidf_clust,
        "signal_agreement": agreement,
    }

    logger.info(f"Mismatch rate: {mismatch.mean()*100:.1f}%")
    logger.info(f"Breakdown: {pd.Series(mismatch_type).value_counts().to_dict()}")
    return df, artefacts
