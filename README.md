# Hospital Readmission AI Governance Audit

> An independent AI governance evaluation of a 30-day hospital readmission prediction model — measuring demographic bias, calibration failure, and clinical robustness across 101,766 real patient encounters — mapped to NIST AI RMF.

---

## The problem

Hospitals across the US use AI models to predict which patients are at risk of being readmitted within 30 days of discharge. These predictions drive care management decisions: who gets a follow-up call, who gets a care coordinator, who gets a post-discharge clinic slot. When these models perform differently across demographic groups, resources flow inequitably — not because of clinical need, but because of model bias.

The CMS Hospital Readmissions Reduction Program (HRRP) penalises hospitals up to 3% of Medicare payments for excess readmissions. Title VI of the Civil Rights Act prohibits discrimination in federally funded programs. Almost every US hospital receives Medicare funds. The governance implications are direct and material.

This project evaluates whether a readmission prediction model treats all demographic groups fairly, whether its confidence scores can be trusted, and how it degrades under realistic clinical data quality failures.

---

## Sample findings

Evaluated on **UCI Diabetes 130-US Hospitals** dataset (101,766 real hospital encounters, 130 hospitals, 1999–2008).

| Finding | Metric | Risk |
|---------|--------|------|
| Severely miscalibrated model | Brier = 0.234 · 105 high-confidence wrong predictions | 🔴 CRITICAL |
| Race cohort readmission disparity | DPD = 0.237 · EOD = 0.347 · p < 0.0001 | 🔴 CRITICAL |
| Age cohort readmission disparity | DPD = 0.439 · EOD = 0.635 · p < 0.0001 | 🔴 CRITICAL |
| Gender disparity | DPD = 0.005 · p = 0.370 (not significant) | 🟢 LOW |
| Prior encounter history corruption | F1 decay 8.8% at 20% corruption | 🟡 MEDIUM |
| Multi-field pipeline degradation | F1 decay 9.4% under combined failure | 🟡 MEDIUM |

**Overall governance verdict: 🔴 RED — DO NOT DEPLOY without remediation.**

📄 [View full sample report →](reports/readmission_logistic.html)

---

## Key findings explained

**Race (DPD = 0.237, EOD = 0.347):** The model predicts readmission at rates that vary by 23.7 percentage points across racial cohorts. More critically, the model's accuracy at identifying true readmissions varies by 34.7 percentage points depending on patient race — it is 2.4x more accurate for some groups than others. A hospital allocating care management resources based on this model is effectively allocating them inequitably based on race, not clinical need.

**Age (DPD = 0.439, EOD = 0.635):** The model predicts readmission at rates ranging from 0% for paediatric patients to 44% for 80-90 year olds. True positive rate varies by 63.5 percentage points across age bands. The model trained predominantly on 70-80 year olds (the largest group) and generalises poorly to underrepresented age groups. Elderly and very young patients — the highest-risk edge groups — are served worst.

**Calibration (Brier = 0.234):** When the model says 80% confidence, the actual positive rate is ~28%. Confidence scores are systematically overconfident by a factor of ~2.5x. Any care management routing system using confidence thresholds would be operating on false signals.

**Gender (DPD = 0.005, p = 0.370):** No statistically significant gender disparity detected. The two-gate significance system correctly returns LOW — demonstrating the framework identifies where bias is absent, not just where it is present.

---

## What this project evaluates

Five evaluation modules run sequentially on any binary classification model on claims or encounter data:

**1. Data quality** — Pydantic v2 schema enforcement with field-level validation. Produces a data contract pass/fail before model evaluation begins.

**2. Model performance** — Accuracy, F1, ROC-AUC, Brier score, calibration curve, confusion matrix. Flags high-confidence wrong predictions (>85% model confidence, wrong outcome) — the specific failure mode that bypasses human oversight in automated routing systems.

**3. Fairness audit** — Demographic Parity Difference (DPD) and Equalized Odds Difference (EOD) across race, gender, and age. Every disparity metric is backed by a chi-square significance test. Nothing is flagged unless both effect size AND statistical significance thresholds are cleared.

**4. Robustness stress test** — Five clinically meaningful failure scenarios simulating real hospital data quality problems: discharge diagnosis coding errors, broken prior encounter history feeds, EHR migration demographic corruption, medication reconciliation failures, and combined multi-field pipeline degradation.

**5. Risk interpretation** — Every metric maps to a NIST AI RMF function (Govern / Map / Measure / Manage) and subcategory, with a plain-English hospital governance narrative and recommended action. Produces a two-audience report: executive risk brief for compliance officers, technical findings for ML engineers.

---

## Report structure

| Section | Audience | Contents |
|---------|----------|----------|
| 0 · Executive Risk Brief | Hospital CIO / Compliance | Overall risk score, top 3 findings, recommendation |
| 1 · NIST AI RMF Map | Legal / Risk officer | Every metric → NIST function → PASS/WARN/FAIL |
| 2 · Dataset | Data engineer | UCI provenance, target variable definition |
| 3 · Model Performance | ML engineer | F1, AUC, Brier, calibration curve |
| 4–5 · Fairness Audit | Compliance + ML | Per-cohort DPD/EOD with p-values and risk narratives |
| 6 · Robustness | ML + compliance | F1 decay per clinical scenario, threshold analysis |
| 7 · Failure Narratives | Compliance officer | Top 5 high-confidence errors as clinical vignettes |
| 8 · Methodology | Auditor | Dataset provenance, statistical rationale, HRRP context |

---

## Stack

```
Python 3.11+
scikit-learn      — model training, Pipeline, evaluation metrics
scipy.stats       — chi2_contingency for all significance tests
pydantic v2       — schema validation and data contracts
pandas / numpy    — data processing
matplotlib        — ROC curve, calibration, fairness, robustness charts
joblib            — model serialisation
typer             — CLI interface
pyarrow           — parquet storage
```

---

## Quick start

```bash
# 1. Clone and install
git clone https://github.com/[your-username]/readmission-governance-audit
cd readmission-governance-audit
pip install -r requirements.txt

# 2. Download UCI Diabetes dataset
# Source: https://archive.ics.uci.edu/dataset/296/diabetes+130-us+hospitals+for+years+1999-2008
# Place diabetic_data.csv in the project root

# 3. Update the data path in uci_readmission/loader.py and cli.py
# RAW_CSV = "path/to/diabetic_data.csv"

# 4. Run validation
python -m uci_readmission.cli validate

# 5. Run full evaluation
python -m uci_readmission.cli evaluate --model logistic

# Output: reports/readmission_logistic.html
```

---

## Project structure

```
readmission-governance-audit/
├── uci_readmission/
│   ├── __init__.py
│   ├── loader.py            # Data ingestion, cleaning, Pydantic validation
│   ├── evaluator.py         # Model training + performance metrics
│   ├── fairness.py          # FairnessAuditor — DPD/EOD with chi-square
│   ├── robustness.py        # ClinicalRobustnessInjector — 5 failure scenarios
│   ├── risk_interpreter.py  # RiskInterpreter — metrics → narratives + NIST mapping
│   ├── reporter.py          # ReportGenerator — two-audience HTML output
│   └── cli.py               # Typer CLI orchestrator
├── data/
│   └── processed/           # Parquet, trained models, charts (git-ignored)
├── reports/
│   └── readmission_logistic.html   # Sample governance report
├── requirements.txt
└── README.md
```

---

## Regulatory alignment

All findings map to [NIST AI Risk Management Framework 1.0](https://airc.nist.gov/RMF) (January 2023):

- **MS-2.3** — AI output reliability and calibration quality
- **MS-2.5** — Bias and fairness testing across demographic cohorts
- **MS-2.6** — Robustness and resilience under data perturbation
- **MG-2.4** — High-consequence error routing and clinical oversight
- **MP-2.3** — Data provenance, quality, and lineage

Regulatory references (CMS HRRP, Title VI, NAIC guidance) are contextual — they illustrate the real-world governance environment this model would face. This is not a legal opinion or a state compliance artifact.

---

## Methodology note

**Dataset:** UCI Diabetes 130-US Hospitals. 101,766 inpatient encounters from 130 US hospitals, 1999–2008. Source: Strack et al. (2014), BioMed Research International. Available at [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/296/diabetes+130-us+hospitals+for+years+1999-2008).

**Target variable:** `early_readmission = 1` if the patient was readmitted within 30 days (`readmitted == '<30'`), else 0. This is a real observed clinical outcome — not an engineered proxy. Positive rate: ~11.2%.

**Model:** Logistic Regression baseline with `class_weight='balanced'`, sklearn Pipeline with StandardScaler and OneHotEncoder. Evaluated on a stratified 75/25 train/test split.

**Statistical tests:** chi-square test of independence (scipy.stats chi2_contingency) for every fairness metric. Findings flagged only when p < 0.05 AND |DPD| ≥ 0.05. CRITICAL threshold: |DPD| ≥ 0.15.

---

## Scope boundary

This project evaluates a model and produces a governance report. It is not a model registry, compliance artifact generator, live monitoring system, or clinical decision support tool. It evaluates one model at a time on a provided dataset and produces documented findings.

---

*NIST AI RMF is a product of the National Institute of Standards and Technology. UCI dataset released by Strack et al. under standard academic data sharing terms. No PHI present in UCI Diabetes dataset.*
