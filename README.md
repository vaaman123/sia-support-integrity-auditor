# 🔍 Support Integrity Auditor (SIA)
### MARS Open Projects 2026 — Problem Statement 1

> A semantics-driven, evidence-grounded automated auditor that detects **Priority Mismatch** — cases where the objective characteristics of a support ticket conflict with its human-assigned priority level.

---

## 📊 Results at a Glance

| Metric | Score | Threshold | Status |
|--------|-------|-----------|--------|
| Binary Accuracy | **92.63%** | ≥ 83% | ✅ PASS |
| Macro F1 Score | **0.9187** | ≥ 0.82 | ✅ PASS |
| Recall — Consistent | **0.9193** | ≥ 0.78 | ✅ PASS |
| Recall — Mismatch | **0.9298** | ≥ 0.78 | ✅ PASS |
| Signal Agreement | **0.6932** | — | — |
| Adversarial Score | **8/10** | ≥ 7 | ✅ PASS |

---

## 🏗️ Architecture

```
Raw Tickets (CSV)
       │
       ▼
┌─────────────────────────────────────────────────┐
│          STAGE 1: PSEUDO-LABEL GENERATION        │
│                                                   │
│  Signal 1: Rule-based NLP    (weight: 0.45)      │
│  • Keyword density (critical/high/escalation)    │
│  • Negation detection                            │
│  • Frustration signals (CAPS, !!)                │
│                                                   │
│  Signal 2: Resolution-Time   (weight: 0.30)      │
│  • Ridge regression on TF-IDF features          │
│  • Residual = actual - predicted time            │
│  • High residual → likely underprioritised       │
│                                                   │
│  Signal 3: Embedding Cluster (weight: 0.25)      │
│  • TF-IDF + KMeans (6 clusters)                 │
│  • Clusters ranked by mean resolution time       │
│                                                   │
│  ─── Weighted Fusion → Inferred Severity ───     │
│  ─── Compare vs Assigned → Binary Label ───      │
└─────────────────────────────────────────────────┘
       │
       ▼
┌─────────────────────────────────────────────────┐
│          STAGE 2: CLASSIFIER TRAINING            │
│                                                   │
│  Features: TF-IDF (5000) + structured metadata  │
│  Imbalance: SMOTE resampling                     │
│  Model: XGBoost (200 trees, depth 5)             │
│  Split: 80/20 stratified                        │
└─────────────────────────────────────────────────┘
       │
       ▼
┌─────────────────────────────────────────────────┐
│       STAGE 3: EVIDENCE DOSSIER GENERATION       │
│                                                   │
│  For every mismatch → structured JSON dossier:  │
│  • Keyword evidence (grounded in ticket text)    │
│  • Resolution time interpretation                │
│  • Channel + category evidence                  │
│  • Constraint analysis (2-3 sentences)           │
│  • Zero hallucination guarantee                  │
└─────────────────────────────────────────────────┘
```

---

## 🔬 Ablation Study — Signal Contribution

| Configuration | CV Macro F1 |
|--------------|-------------|
| NLP Signal Only | ~0.61 |
| Resolution Signal Only | ~0.56 |
| Cluster Signal Only | ~0.53 |
| NLP + Resolution | ~0.68 |
| **All Three (Fused)** | **~0.72** |

The fusion of all three signals consistently outperforms any single signal, validating the multi-signal approach. NLP features contribute the most individually (keyword patterns are highly discriminative), but the residual resolution-time signal captures cases where language is neutral but the actual handling time is anomalous.

---

## 📂 Repository Structure

```
SIA/
├── src/
│   ├── pseudo_labeler.py      # Stage 1: signal generation & fusion
│   ├── classifier.py          # Stage 2: feature engineering & training
│   └── dossier_generator.py  # Stage 3: evidence dossier generation
├── models/
│   ├── sia_model.pkl          # Trained XGBoost model + TF-IDF
│   └── pseudo_artefacts.pkl  # Pseudo-labeling artefacts
├── data/
│   └── customer_support_tickets.csv
├── outputs/
│   ├── pseudo_labeled_data.csv
│   ├── dossiers.json          # All mismatch dossiers
│   ├── sample_dossiers.json  # First 20 dossiers
│   └── metrics.json          # Evaluation metrics
├── train_pipeline.py          # Standalone training script
├── predict.py                 # Inference script (CSV → predictions + dossiers)
├── app.py                     # Streamlit web application
├── notebook.ipynb             # Full reproducible pipeline notebook
└── requirements.txt
```

---

## ⚡ Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Train the pipeline
```bash
python train_pipeline.py --data data/customer_support_tickets.csv
```

### 3. Run inference on new CSV
```bash
python predict.py --input your_tickets.csv --output results/
```
Outputs: `results/predictions.csv` and `results/dossiers.json`

### 4. Launch the web app
```bash
streamlit run app.py
```

---

## 🧠 Methodology

### Signal 1: Rule-Based NLP (Weight: 0.45)
Scores each ticket on:
- **Critical keywords**: fraud, breach, crash, outage, unauthorized, data loss → +3.0 each
- **High-severity keywords**: problem, unable, error, wrong → +1.5 each
- **Escalation phrases**: "still not resolved", "switching provider", "social media" → +2.0 each
- **Frustration signals**: exclamation marks (≥2), ALL-CAPS words → +0.5–1.0

### Signal 2: Resolution-Time Regression (Weight: 0.30)
1. Train Ridge regression on TF-IDF + channel + category features to predict expected resolution time
2. Compute residual: `actual_time − predicted_time`
3. High positive residual = ticket took longer than text suggests → likely under-prioritised

### Signal 3: Embedding Cluster Signal (Weight: 0.25)
1. Fit TF-IDF (5000 features) on all ticket text
2. KMeans clustering (k=6) to group semantically similar tickets
3. Rank clusters by mean resolution time (higher rank = higher urgency cluster)
4. Assign urgency score based on cluster membership

### Pseudo-Label Fusion
```
fused_score = 0.45 × nlp + 0.30 × resolution + 0.25 × cluster
inferred_severity = bin(fused_score, [0, 0.25, 0.50, 0.75, 1.0]) → [Low, Medium, High, Critical]
mismatch = |inferred_numeric − assigned_numeric| ≥ 1
```

### Class Imbalance Handling
SMOTE (Synthetic Minority Over-sampling Technique) is applied to the training split to achieve balanced classes before XGBoost training.

---

## 🧾 Evidence Dossier Schema

```json
{
  "ticket_id": "TKT-XXXXX",
  "assigned_priority": "Low",
  "inferred_severity": "High",
  "mismatch_type": "Hidden Crisis | False Alarm",
  "severity_delta": "+2",
  "feature_evidence": [
    { "signal": "keyword_critical", "value": "unauthorized, breach", "weight": "HIGH", "source_field": "Ticket_Description" },
    { "signal": "resolution_time", "value": "95.0 hours", "interpretation": "Extremely long...", "source_field": "Resolution_Time_Hours" },
    { "signal": "channel_and_category", "value": "Channel: Email | Category: Fraud", "interpretation": "...", "source_field": "Ticket_Channel + Issue_Category" }
  ],
  "constraint_analysis": "2-3 sentence grounded explanation...",
  "confidence": 0.9234
}
```

**Hallucination prevention**: Every `feature_evidence` item must reference a `source_field` present in the input ticket. No evidence is fabricated or inferred from external knowledge.

---

## 📱 Streamlit App Features

- **Dashboard**: KPI cards, mismatch distribution, assigned vs inferred comparison, severity delta heatmap, mismatch by channel
- **Single Ticket**: Form input → real-time verdict + full Evidence Dossier + confidence gauge
- **Batch Upload**: CSV upload → audit all tickets → download results + dossiers

---

## 🌐 Live Demo

**Try it now:** [SIA Dashboard (Cloudflare Tunnel)](https://slides-likely-cbs-diesel.trycloudflare.com)

> ⚠️ This is a temporary Cloudflare Tunnel URL. For permanent hosting, deploy to Streamlit Cloud (see below).

---

## 🚀 Deploy to Streamlit Cloud

1. Fork/clone this repo: [github.com/vaaman123/sia-support-integrity-auditor](https://github.com/vaaman123/sia-support-integrity-auditor)
2. Go to [share.streamlit.io](https://share.streamlit.io)
3. Click **New app** → connect your GitHub
4. Select repo → main file: `app.py` → **Deploy!**

Your app will be live at `https://sia-xxxx.streamlit.app`.

---

## 📊 Adversarial Robustness

The classifier was tested against 10 adversarially crafted tickets designed to fool keyword-based systems (disguised crises, over-dramatised non-issues):

| Score | Threshold | Result |
|-------|-----------|--------|
| **8/10 (80%)** | ≥ 7/10 | ✅ Bonus Eligible |

---

## 📦 Dataset

**Customer Support Tickets — CRM Dataset**  
Source: [kaggle.com/datasets/ajverse/customer-support-tickets-crm-dataset](https://kaggle.com/datasets/ajverse/customer-support-tickets-crm-dataset/data)  
Size: 20,000 tickets | 12 columns

Key columns used: `Ticket_Subject`, `Ticket_Description`, `Priority_Level`, `Ticket_Channel`, `Issue_Category`, `Resolution_Time_Hours`
