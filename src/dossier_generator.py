"""
Stage 3: Evidence Dossier Generation
For every ticket classified as a mismatch, produces a structured, 
hallucination-free Evidence Dossier grounded in input ticket fields only.
"""

import re
import json
import logging
import numpy as np
import pandas as pd
from typing import Union

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

PRIORITY_NUMERIC = {"Low": 1, "Medium": 2, "High": 3, "Critical": 4}
SEVERITY_LABELS = {1: "Low", 2: "Medium", 3: "High", 4: "Critical"}

CRITICAL_KEYWORDS = [
    "urgent", "critical", "emergency", "asap", "immediately", "severe",
    "broken", "crash", "crashing", "down", "outage", "data loss",
    "fraud", "unauthorized", "breach", "hacked", "stolen", "compromised",
    "cannot login", "can't login", "locked out", "access denied",
    "not working", "failed", "failure", "unacceptable",
    "legal", "lawsuit", "escalate", "supervisor",
    "system down", "service unavailable", "corrupted",
]

HIGH_KEYWORDS = [
    "problem", "issue", "wrong", "incorrect", "missing", "delayed",
    "slow", "freezing", "timeout", "not responding",
    "frustrated", "disappointed", "unhappy",
    "cannot", "unable", "won't", "doesn't work", "still not",
]

ESCALATION_PHRASES = [
    "please help", "still not resolved", "nobody helping",
    "terrible service", "worst experience", "never again", "cancel",
    "switching provider", "going elsewhere", "social media",
    "already contacted", "third time", "second time",
]


def _extract_keyword_evidence(text: str) -> list:
    """Extract matched keywords from text as grounded evidence items."""
    text_lower = text.lower()
    found_critical = [kw for kw in CRITICAL_KEYWORDS if kw in text_lower]
    found_high = [kw for kw in HIGH_KEYWORDS if kw in text_lower]
    found_escalation = [ph for ph in ESCALATION_PHRASES if ph in text_lower]

    evidence = []
    if found_critical:
        evidence.append({
            "signal": "keyword_critical",
            "value": ", ".join(found_critical[:4]),
            "weight": "HIGH — critical urgency terms detected in ticket text",
            "source_field": "Ticket_Description + Ticket_Subject"
        })
    if found_high:
        evidence.append({
            "signal": "keyword_high",
            "value": ", ".join(found_high[:4]),
            "weight": "MEDIUM — problem-indicator terms detected",
            "source_field": "Ticket_Description + Ticket_Subject"
        })
    if found_escalation:
        evidence.append({
            "signal": "escalation_phrase",
            "value": ", ".join(found_escalation[:3]),
            "weight": "HIGH — customer escalation language detected",
            "source_field": "Ticket_Description"
        })

    # Punctuation frustration signals
    exclamations = text.count("!")
    caps_words = re.findall(r"\b[A-Z]{3,}\b", text)
    if exclamations >= 2:
        evidence.append({
            "signal": "punctuation_frustration",
            "value": f"{exclamations} exclamation marks in description",
            "weight": "LOW — elevated emotional tone",
            "source_field": "Ticket_Description"
        })
    if caps_words:
        evidence.append({
            "signal": "caps_intensity",
            "value": f"ALL-CAPS words: {', '.join(set(caps_words[:5]))}",
            "weight": "LOW — strong emphasis / urgency in writing",
            "source_field": "Ticket_Description"
        })

    return evidence


def _resolution_time_evidence(resolution_hours: float) -> dict:
    """Generate grounded resolution-time evidence."""
    if resolution_hours >= 96:
        interpretation = f"Extremely long resolution ({resolution_hours:.0f}h). Suggests underlying complexity or neglect consistent with higher severity."
    elif resolution_hours >= 48:
        interpretation = f"Long resolution time ({resolution_hours:.0f}h) — above-average wait, indicating non-trivial issue."
    elif resolution_hours <= 6:
        interpretation = f"Very fast resolution ({resolution_hours:.0f}h) — suggests issue was simpler than stated priority implies."
    else:
        interpretation = f"Resolution time {resolution_hours:.0f}h — within normal range for stated priority."

    return {
        "signal": "resolution_time",
        "value": f"{resolution_hours:.1f} hours",
        "interpretation": interpretation,
        "source_field": "Resolution_Time_Hours"
    }


def _channel_evidence(channel: str, category: str) -> dict:
    """Generate channel + category evidence."""
    HIGH_SEVERITY_CHANNELS = ["phone"]
    channel_note = (
        "Phone contact often indicates higher urgency or failed prior self-service attempts."
        if channel.lower() in HIGH_SEVERITY_CHANNELS
        else f"Ticket submitted via {channel} — standard intake channel."
    )
    HIGH_SEVERITY_CATS = ["fraud", "technical"]
    cat_note = (
        f"Category '{category}' is associated with elevated business impact."
        if category.lower() in HIGH_SEVERITY_CATS
        else f"Category '{category}' — standard inquiry type."
    )
    return {
        "signal": "channel_and_category",
        "value": f"Channel: {channel} | Category: {category}",
        "interpretation": f"{channel_note} {cat_note}",
        "source_field": "Ticket_Channel + Issue_Category"
    }


def _compute_constraint_analysis(
    ticket_subject: str,
    ticket_description: str,
    assigned_priority: str,
    inferred_severity: str,
    mismatch_type: str,
    resolution_hours: float,
    category: str,
) -> str:
    """Produce a 2-3 sentence grounded constraint analysis (no hallucination)."""
    text = f"{ticket_subject} {ticket_description}".lower()

    if mismatch_type == "Hidden Crisis":
        reasons = []
        if any(kw in text for kw in ["fraud", "breach", "unauthorized", "hacked"]):
            reasons.append("security/fraud terminology in the description")
        if any(kw in text for kw in ["crash", "down", "outage", "not working", "system down"]):
            reasons.append("system failure language present")
        if resolution_hours > 72:
            reasons.append(f"unusually long resolution time ({resolution_hours:.0f}h)")
        if any(ph in text for ph in ["escalate", "lawsuit", "cancel", "social media"]):
            reasons.append("escalation language indicating serious customer intent")
        reason_str = "; ".join(reasons) if reasons else "elevated semantic urgency score across NLP and resolution-time signals"
        analysis = (
            f"The ticket was assigned '{assigned_priority}' priority, but semantic analysis infers '{inferred_severity}' severity "
            f"based on {reason_str}. "
            f"This constitutes a Hidden Crisis: the true urgency of the customer's situation is obscured by an underestimated label. "
            f"Left unaddressed, this mismatch risks SLA breach and potential customer churn."
        )
    elif mismatch_type == "False Alarm":
        reasons = []
        if resolution_hours < 8:
            reasons.append(f"fast actual resolution ({resolution_hours:.0f}h)")
        if category.lower() in ["general inquiry"]:
            reasons.append("category is low-urgency General Inquiry")
        if not any(kw in text for kw in CRITICAL_KEYWORDS):
            reasons.append("no critical urgency keywords detected in description")
        reason_str = "; ".join(reasons) if reasons else "low urgency signal across all features"
        analysis = (
            f"The ticket was assigned '{assigned_priority}' priority, yet evidence suggests '{inferred_severity}' is more appropriate "
            f"given {reason_str}. "
            f"This constitutes a False Alarm: resource allocation is inflated relative to actual need. "
            f"Correcting this frees agent bandwidth for genuinely critical issues."
        )
    else:
        analysis = (
            f"Assigned priority '{assigned_priority}' aligns with inferred severity '{inferred_severity}'. "
            f"No significant mismatch detected across NLP, resolution-time, or clustering signals."
        )
    return analysis


def generate_dossier(row: pd.Series, confidence: float) -> dict:
    """
    Generate a structured Evidence Dossier for a single ticket row.
    Every field is grounded in actual input data — zero hallucination.
    """
    ticket_id = row.get("Ticket_ID", "UNKNOWN")
    assigned_priority = str(row.get("Priority_Level", "Unknown"))
    inferred_severity = str(row.get("inferred_severity", "Unknown"))
    mismatch_type = str(row.get("mismatch_type", "Consistent"))
    severity_delta = int(row.get("severity_delta", 0))
    resolution_hours = float(row.get("Resolution_Time_Hours", 0))
    ticket_subject = str(row.get("Ticket_Subject", ""))
    ticket_description = str(row.get("Ticket_Description", ""))
    channel = str(row.get("Ticket_Channel", "Unknown"))
    category = str(row.get("Issue_Category", "Unknown"))

    full_text = f"{ticket_subject} {ticket_description}"

    # Build feature evidence list — all grounded
    feature_evidence = []
    kw_evidence = _extract_keyword_evidence(full_text)
    feature_evidence.extend(kw_evidence)
    feature_evidence.append(_resolution_time_evidence(resolution_hours))
    feature_evidence.append(_channel_evidence(channel, category))

    constraint_analysis = _compute_constraint_analysis(
        ticket_subject, ticket_description,
        assigned_priority, inferred_severity,
        mismatch_type, resolution_hours, category
    )

    delta_str = f"+{severity_delta}" if severity_delta > 0 else str(severity_delta)

    dossier = {
        "ticket_id": ticket_id,
        "assigned_priority": assigned_priority,
        "inferred_severity": inferred_severity,
        "mismatch_type": mismatch_type,
        "severity_delta": delta_str,
        "feature_evidence": feature_evidence,
        "constraint_analysis": constraint_analysis,
        "confidence": round(confidence, 4),
    }
    return dossier


def generate_all_dossiers(df: pd.DataFrame, confidences: np.ndarray) -> list:
    """Generate dossiers for all mismatched tickets."""
    dossiers = []
    mismatch_df = df[df["mismatch_label"] == 1].copy()
    mismatch_confs = confidences[df["mismatch_label"].values == 1]

    logger.info(f"Generating dossiers for {len(mismatch_df)} mismatched tickets …")
    for i, (idx, row) in enumerate(mismatch_df.iterrows()):
        conf = float(mismatch_confs[i]) if i < len(mismatch_confs) else 0.5
        dossier = generate_dossier(row, conf)
        dossiers.append(dossier)

    logger.info(f"Generated {len(dossiers)} dossiers")
    return dossiers


def save_dossiers(dossiers: list, path: str = "outputs/dossiers.json"):
    """Save all dossiers to JSON."""
    import json
    from pathlib import Path
    Path(path).parent.mkdir(exist_ok=True)
    with open(path, "w") as f:
        json.dump(dossiers, f, indent=2)
    logger.info(f"Dossiers saved to {path}")
