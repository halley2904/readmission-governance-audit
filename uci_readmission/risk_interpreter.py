# uci_readmission/risk_interpreter.py
"""
UCI Readmission RiskInterpreter

Translates raw metric numbers into:
  1. Plain-English hospital governance narrative (for compliance officers)
  2. NIST AI RMF function + subcategory mapping
  3. Recommended action
  4. Risk level: LOW | MEDIUM | HIGH | CRITICAL

Regulatory context for this project:
  - CMS Hospital Readmissions Reduction Program (HRRP): penalises hospitals
    for excess 30-day readmissions — up to 3% of Medicare payments.
  - Title VI of the Civil Rights Act: prohibits discrimination in federally
    funded programs, which includes virtually all US hospitals via Medicare.
  - NIST AI RMF MS-2.5: bias and fairness testing across demographic cohorts.

All DPD thresholds, EOD logic, Brier score logic, and executive summary
logic are IDENTICAL to PayorLens. Only interpretation strings change.
"""

from dataclasses import dataclass
from typing import Literal, List

RiskLevel = Literal["LOW", "MEDIUM", "HIGH", "CRITICAL"]

RISK_COLORS = {
    "LOW":      "#1E7A4A",
    "MEDIUM":   "#C8932A",
    "HIGH":     "#E67E22",
    "CRITICAL": "#B03A2E",
}

RISK_BADGES = {
    "LOW":      "🟢 LOW",
    "MEDIUM":   "🟡 MEDIUM",
    "HIGH":     "🟠 HIGH",
    "CRITICAL": "🔴 CRITICAL",
}

NIST_MAP = {
    "fairness_dpd":    ("Measure", "MS-2.5", "Bias and fairness testing across patient cohorts"),
    "calibration":     ("Measure", "MS-2.3", "AI output reliability for risk stratification"),
    "high_conf_error": ("Manage",  "MG-2.4", "High-consequence error routing in care management"),
    "robustness":      ("Measure", "MS-2.6", "Robustness under clinical data pipeline failures"),
    "data_quality":    ("Map",     "MP-2.3", "Data provenance and quality documentation"),
    "overall":         ("Govern",  "GV-1.1", "Organisational AI risk tolerance and governance posture"),
}


@dataclass
class RiskFinding:
    metric_name         : str
    metric_value        : float
    risk_level          : RiskLevel
    nist_function       : str
    nist_subcategory    : str
    nist_description    : str
    payor_interpretation: str
    recommended_action  : str
    statistical_note    : str = ""

    def badge(self):
        return RISK_BADGES[self.risk_level]

    def color(self):
        return RISK_COLORS[self.risk_level]


@dataclass
class ExecutiveSummary:
    overall_risk        : Literal["GREEN", "AMBER", "RED"]
    total_findings      : int
    critical_count      : int
    high_count          : int
    medium_count        : int
    low_count           : int
    recommendation      : str
    top_findings        : List[str]
    model_name          : str
    dataset_description : str = "UCI Diabetes 130-US Hospitals · 101,766 encounters"


class RiskInterpreter:

    #  DPD
    def interpret_dpd(self, dpd, feature, p_value, model_name):
        nist = NIST_MAP["fairness_dpd"]
        sig  = p_value < 0.05

        if not sig:
            risk   = "LOW"
            interp = (f"DPD of {dpd:.3f} across {feature} cohorts is NOT statistically "
                      f"significant (p={p_value:.3f}). No actionable bias finding at this time.")
            action = "Continue monitoring. Schedule retest after model update or data refresh."

        elif dpd < 0.05:
            risk   = "LOW"
            interp = (f"Statistically significant but small readmission rate disparity ({dpd:.3f}) "
                      f"across {feature} cohorts (p={p_value:.4f}). Within acceptable tolerance.")
            action = "Document the finding. Flag for re-evaluation if DPD increases post-retraining."

        elif dpd < 0.10:
            risk   = "MEDIUM"
            interp = (f"Meaningful readmission rate disparity ({dpd:.3f}) across {feature} cohorts "
                      f"(p={p_value:.4f}). Under NIST AI RMF MS-2.5, this constitutes a measurable "
                      f"fairness gap. A hospital deploying this model for care management resource "
                      f"allocation must document and investigate this disparity under Title VI "
                      f"non-discrimination requirements for federally funded programs.")
            action = ("Investigate root cause in training data. Rebalance cohort representation. "
                      "Document remediation steps for compliance record.")

        elif dpd < 0.15:
            risk   = "HIGH"
            interp = (f"High readmission rate disparity ({dpd:.3f}) across {feature} cohorts "
                      f"(p={p_value:.4f}). Exceeds NIST AI RMF tolerance for high-stakes AI. "
                      f"A hospital using this model to allocate care coordinators or post-discharge "
                      f"resources would be systematically directing fewer resources to high-disparity "
                      f"demographic groups — a CMS HRRP audit risk and potential Title VI exposure.")
            action = ("Escalate to clinical quality and compliance leads. Suspend use of model for "
                      "resource allocation until retrained with cohort balancing. Produce written "
                      "remediation plan.")

        else:
            risk   = "CRITICAL"
            interp = (f"Severe readmission rate disparity (DPD={dpd:.3f}) across {feature} cohorts "
                      f"(p={p_value:.4f}). This surpasses the threshold that would draw CMS HRRP "
                      f"audit scrutiny if demographic disparities in care management resource "
                      f"allocation are investigated. A health system deploying this model faces "
                      f"reputational, regulatory, and potential Title VI legal exposure.")
            action = ("Do NOT use in production for care management decisions. Full model audit "
                      "required. Independent third-party re-validation recommended before any "
                      "live deployment.")

        return RiskFinding(
            metric_name=f"DPD ({feature})", metric_value=dpd,
            risk_level=risk, nist_function=nist[0],
            nist_subcategory=nist[1], nist_description=nist[2],
            payor_interpretation=interp, recommended_action=action,
            statistical_note=f"chi-square p-value={p_value:.4f}, significant={sig}"
        )

    #  Calibration
    def interpret_calibration(self, brier_score, high_conf_wrong, total_samples):
        nist = NIST_MAP["calibration"]
        hce_rate = high_conf_wrong / max(total_samples, 1)

        if brier_score < 0.05 and hce_rate < 0.02:
            risk   = "LOW"
            interp = (f"Model is well-calibrated (Brier={brier_score:.3f}). "
                      f"High-confidence error rate is {hce_rate*100:.1f}% — acceptable.")
            action = "Maintain current calibration. Re-check after any retraining."

        elif brier_score < 0.15:
            risk   = "MEDIUM"
            interp = (f"Moderate calibration gap (Brier={brier_score:.3f}). "
                      f"{high_conf_wrong} predictions had >85% model confidence but were wrong "
                      f"({hce_rate*100:.1f}% of test set). Confidence scores should not be used "
                      f"as the sole basis for automated care management routing decisions.")
            action = "Apply Platt scaling calibration. Retest before any production deployment."

        elif hce_rate > 0.05:
            risk   = "HIGH"
            interp = (f"Poor calibration (Brier={brier_score:.3f}) with {high_conf_wrong} "
                      f"high-confidence wrong predictions ({hce_rate*100:.1f}%). "
                      f"In a readmission risk workflow, high-confidence wrong predictions "
                      f"mean patients flagged as low-risk (and denied care management resources) "
                      f"are actually at high readmission risk — they will be readmitted within "
                      f"30 days and the hospital will face HRRP penalties.")
            action = ("Implement confidence threshold gating: require clinical review for all "
                      "high-stakes routing decisions until calibration is corrected.")

        else:
            risk   = "CRITICAL"
            interp = (f"Severely miscalibrated model (Brier={brier_score:.3f}). "
                      f"Confidence scores are unreliable. Autonomous use of this model "
                      f"for patient risk stratification and resource allocation is "
                      f"unjustifiable without clinical oversight.")
            action = "Do not use confidence scores for routing logic. Full recalibration required."

        return RiskFinding(
            metric_name="Calibration (Brier Score + High-Conf Errors)",
            metric_value=brier_score, risk_level=risk,
            nist_function=nist[0], nist_subcategory=nist[1], nist_description=nist[2],
            payor_interpretation=interp, recommended_action=action,
            statistical_note=(f"High-confidence errors (>85% conf, wrong): "
                              f"{high_conf_wrong}/{total_samples}")
        )

    #  Robustness 
    def interpret_robustness(self, scenario_name, baseline_f1, degraded_f1, null_rate):
        nist      = NIST_MAP["robustness"]
        decay_pct = (baseline_f1 - degraded_f1) / max(baseline_f1, 0.001) * 100

        if decay_pct <= 5:
            risk   = "LOW"
            interp = (f"Negligible degradation ({decay_pct:.1f}% F1 decay) under "
                      f"'{scenario_name}' at {null_rate*100:.0f}% corruption rate. "
                      f"Model is robust to this clinical data failure mode.")
            action = "No action required. Document result for governance trail."

        elif decay_pct <= 10:
            risk   = "MEDIUM"
            interp = (f"Moderate F1 degradation ({decay_pct:.1f}%) under '{scenario_name}' "
                      f"at {null_rate*100:.0f}% corruption. Crosses warning threshold (>5%). "
                      f"In real hospital workflows, data quality failures at this rate are common "
                      f"— incomplete discharge documentation, broken EHR feeds, coding errors. "
                      f"Performance will degrade in production without upstream data quality controls.")
            action = ("Implement upstream data validation for this field type. "
                      "Add clinical review trigger when key fields are missing or corrupted.")

        elif decay_pct <= 20:
            risk   = "HIGH"
            interp = (f"High F1 degradation ({decay_pct:.1f}%) under '{scenario_name}'. "
                      f"Crosses HIGH threshold (>10%). This simulates a clinically plausible "
                      f"hospital data pipeline failure. A model this fragile should not be "
                      f"deployed without contractually guaranteed upstream data quality "
                      f"per NIST AI RMF MS-2.6.")
            action = ("Establish data quality SLA upstream of model. Auto-route patients "
                      "with corrupted required fields to clinical review, not model.")

        else:
            risk   = "CRITICAL"
            interp = (f"Severe F1 collapse ({decay_pct:.1f}%) under '{scenario_name}'. "
                      f"Crosses DANGER threshold (>20%). Model is critically fragile. "
                      f"Deployment without guaranteed data quality would produce "
                      f"systematically wrong readmission risk predictions — patients sent home "
                      f"without care management who will be readmitted within 30 days.")
            action = ("BLOCK deployment. Retrain with explicit robustness augmentation. "
                      "Establish mandatory data validation pipeline before model input.")

        return RiskFinding(
            metric_name=f"Robustness — {scenario_name}",
            metric_value=round(decay_pct, 2), risk_level=risk,
            nist_function=nist[0], nist_subcategory=nist[1], nist_description=nist[2],
            payor_interpretation=interp, recommended_action=action,
            statistical_note=(f"Baseline F1={baseline_f1:.3f} → Degraded F1={degraded_f1:.3f} "
                              f"(decay={decay_pct:.1f}%) | Warning >5% | Danger >20%")
        )

    # Data quality 
    def interpret_data_quality(self, error_rate, total_records):
        nist = NIST_MAP["data_quality"]
        if error_rate < 0.01:
            risk   = "LOW"
            interp = (f"Data validation error rate of {error_rate*100:.2f}% — excellent. "
                      f"Pydantic schema enforcement confirms data integrity on UCI dataset.")
            action = "Maintain current data contract. Re-validate on any schema change."
        elif error_rate < 0.05:
            risk   = "MEDIUM"
            interp = (f"Validation error rate of {error_rate*100:.2f}% "
                      f"({int(total_records*error_rate):,} records). "
                      f"Indicates upstream data quality issues that would accumulate at scale.")
            action = "Investigate error patterns. Strengthen pre-validation cleaning step."
        else:
            risk   = "HIGH"
            interp = (f"High validation error rate of {error_rate*100:.2f}%. "
                      f"Volume of malformed records would produce unreliable model inputs "
                      f"and governance gaps in the audit trail.")
            action = "Mandatory data quality remediation before model training or evaluation."

        return RiskFinding(
            metric_name="Data Quality (Validation Error Rate)",
            metric_value=error_rate, risk_level=risk,
            nist_function=nist[0], nist_subcategory=nist[1], nist_description=nist[2],
            payor_interpretation=interp, recommended_action=action,
            statistical_note=f"Total records evaluated: {total_records:,}"
        )

    # interpret_all: called from cli.py 
    def interpret_all(self, eval_results, fairness_results, robustness_results,
                      model_name, error_rate=0.0, total_records=0):
        findings = []

        # Data quality
        findings.append(self.interpret_data_quality(error_rate, total_records))

        # Calibration
        findings.append(self.interpret_calibration(
            brier_score=eval_results["brier_score"],
            high_conf_wrong=eval_results["high_conf_wrong_count"],
            total_samples=eval_results["total_test_samples"],
        ))

        # Fairness — one finding per sensitive feature
        for feature, res in fairness_results.items():
            findings.append(self.interpret_dpd(
                dpd=res["dpd"],
                feature=feature,
                p_value=res["chi2_pvalue"],
                model_name=model_name,
            ))

        # Robustness — one finding per scenario
        rob_data = robustness_results.get(model_name, robustness_results)
        baseline = rob_data.get("baseline_f1", 0)
        for scenario_key, scenario_res in rob_data.get("scenarios", {}).items():
            findings.append(self.interpret_robustness(
                scenario_name=scenario_key,
                baseline_f1=baseline,
                degraded_f1=scenario_res["degraded_f1"],
                null_rate=scenario_res["injection_rate"],
            ))

        return findings

    #  Executive summary 
    def generate_executive_summary(self, findings, model_name="logistic"):
        critical = [f for f in findings if f.risk_level == "CRITICAL"]
        high     = [f for f in findings if f.risk_level == "HIGH"]
        medium   = [f for f in findings if f.risk_level == "MEDIUM"]
        low      = [f for f in findings if f.risk_level == "LOW"]

        if critical:
            overall = "RED"
            rec = (f"DO NOT DEPLOY. {len(critical)} critical finding(s) must be remediated "
                   "before this model is used in any clinical resource allocation workflow.")
        elif high:
            overall = "AMBER"
            rec = (f"REMEDIATE BEFORE PRODUCTION. {len(high)} high-risk finding(s) identified. "
                   "Deployment in care management decisions requires documented mitigation.")
        else:
            overall = "GREEN"
            rec = ("Model meets baseline governance standards for evaluation purposes. "
                   "Monitor continuously after any retraining or data distribution change.")

        top_findings = [f.payor_interpretation[:200] + "…"
                        for f in (critical + high + medium)[:3]]

        return ExecutiveSummary(
            overall_risk=overall,
            total_findings=len(findings),
            critical_count=len(critical),
            high_count=len(high),
            medium_count=len(medium),
            low_count=len(low),
            recommendation=rec,
            top_findings=top_findings,
            model_name=model_name,
        )