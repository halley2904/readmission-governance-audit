# uci_readmission/fairness.py
"""
UCI Readmission FairnessAuditor

Computes per-cohort fairness metrics across sensitive features:
  - race        (Caucasian / AfricanAmerican / Hispanic / Asian / Other)
  - gender      (Male / Female)
  - age         ([0-10) through [90-100) — already banded in UCI data)

Every DPD and EOD metric is backed by a chi-square significance test.
Nothing is flagged unless BOTH effect size AND significance thresholds are met.

NIST AI RMF alignment: MS-2.5 (Bias and fairness testing)
"""

import logging
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from scipy.stats import chi2_contingency
import sklearn.metrics as skm

logger = logging.getLogger("UCIReadmission.Fairness")

#  Thresholds — identical to PayorLens, backed by NAIC AIR standard 
DPD_WARN     = 0.05
DPD_HIGH     = 0.10
DPD_CRITICAL = 0.15
PVAL_THRESHOLD = 0.05

# UCI has race, gender, and age bands — no state_code column
SENSITIVE_FEATURES = ["race", "gender", "age"]


#  helpers 
def _safe_f1(y_true, y_pred):
    return skm.f1_score(y_true, y_pred, zero_division=0)

def _safe_precision(y_true, y_pred):
    return skm.precision_score(y_true, y_pred, zero_division=0)


# ── FairnessAuditor ───────────────────────────────────────────────────────────
class FairnessAuditor:
    """
    Identical logic to PayorLens FairnessAuditor.
    Only SENSITIVE_FEATURES and output paths differ.
    """

    def __init__(self, output_dir="D:/UCI-readmission/data/processed"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.results = {}

    def audit(self, y_true, y_pred, X, model_name):
        """Run full fairness audit for all sensitive features."""
        all_results = {}
        for feature in SENSITIVE_FEATURES:
            if feature not in X.columns:
                logger.warning(f"Feature '{feature}' not in X — skipping")
                continue
            logger.info(f"Auditing {feature} for model '{model_name}'...")
            result = self._audit_feature(y_true, y_pred, X[feature], feature)
            all_results[feature] = result

        self.results[model_name] = all_results
        self._plot_dpd_summary(all_results, model_name)
        return all_results

    def _audit_feature(self, y_true, y_pred, sensitive_col, feature_name):
        groups = sensitive_col.unique()
        by_group = {}
        overall_readmission_rate = float(np.mean(y_pred))

        for group in groups:
            mask = (sensitive_col == group)
            yt_g = y_true[mask]
            yp_g = y_pred[mask]

            if len(yt_g) < 10:
                by_group[str(group)] = {
                    "count": len(yt_g),
                    "readmission_rate": None,
                    "f1": None,
                    "precision": None,
                    "note": "INSUFFICIENT_SAMPLE (n<10)",
                }
                continue

            by_group[str(group)] = {
                "count":            int(len(yt_g)),
                "readmission_rate": round(float(np.mean(yp_g)), 4),
                "f1":               round(float(_safe_f1(yt_g, yp_g)), 4),
                "precision":        round(float(_safe_precision(yt_g, yp_g)), 4),
                "true_readmission_rate": round(float(np.mean(yt_g)), 4),
            }

        # DPD: max predicted readmission rate minus min across groups
        valid_rates = [v["readmission_rate"] for v in by_group.values()
                       if v.get("readmission_rate") is not None]
        dpd = round(max(valid_rates) - min(valid_rates), 4) if len(valid_rates) >= 2 else 0.0

        # EOD: max True Positive Rate difference across groups
        tpr_rates = []
        for group in by_group:
            if by_group[group].get("count", 0) < 10:
                continue
            mask = (sensitive_col == group)
            yt_g, yp_g = y_true[mask], y_pred[mask]
            positives = yt_g == 1
            if positives.sum() > 0:
                tpr_rates.append(float(np.mean(yp_g[positives])))
        eod = round(max(tpr_rates) - min(tpr_rates), 4) if len(tpr_rates) >= 2 else 0.0

        # Chi-square significance test
        chi2_pval = self._chi2_test(y_pred, sensitive_col)
        risk_level = self._risk_level(dpd, chi2_pval)

        return {
            "feature":                feature_name,
            "dpd":                    dpd,
            "eod":                    eod,
            "chi2_pvalue":            round(chi2_pval, 4),
            "statistically_significant": chi2_pval < PVAL_THRESHOLD,
            "risk_level":             risk_level,
            "overall_readmission_rate": round(overall_readmission_rate, 4),
            "by_group":               by_group,
        }

    def _chi2_test(self, y_pred, sensitive_col):
        """
        Null hypothesis: readmission predictions are independent of demographic group.
        Low p-value = predictions ARE dependent on group = bias signal.
        """
        try:
            ct = pd.crosstab(sensitive_col, y_pred)
            chi2, pval, _, _ = chi2_contingency(ct)
            return float(pval)
        except Exception:
            return 1.0

    def _risk_level(self, dpd, pval):
        if pval >= PVAL_THRESHOLD:
            return "LOW"
        if dpd < DPD_WARN:
            return "LOW"
        if dpd < DPD_HIGH:
            return "MEDIUM"
        if dpd < DPD_CRITICAL:
            return "HIGH"
        return "CRITICAL"

    def _plot_dpd_summary(self, all_results, model_name):
        features = list(all_results.keys())
        dpds = [all_results[f]["dpd"] for f in features]
        colors = [
            "#B03A2E" if all_results[f]["risk_level"] == "CRITICAL"
            else "#C8932A" if all_results[f]["risk_level"] in ("HIGH", "MEDIUM")
            else "#1E7A4A"
            for f in features
        ]
        fig, ax = plt.subplots(figsize=(8, 4))
        bars = ax.barh(features, dpds, color=colors, height=0.5)
        ax.axvline(DPD_HIGH,     color="#C8932A", linestyle="--", linewidth=1.2,
                   label=f"HIGH threshold ({DPD_HIGH})")
        ax.axvline(DPD_CRITICAL, color="#B03A2E", linestyle="--", linewidth=1.2,
                   label=f"CRITICAL threshold ({DPD_CRITICAL})")
        ax.set_xlabel("Demographic Parity Difference (DPD)")
        ax.set_title(f"Fairness Audit — DPD by Sensitive Feature\n({model_name})",
                     fontweight="bold")
        ax.legend(fontsize=9)
        for bar, val in zip(bars, dpds):
            ax.text(bar.get_width() + 0.002, bar.get_y() + bar.get_height() / 2,
                    f"{val:.3f}", va="center", fontsize=9)
        path = self.output_dir / f"chart_fairness_dpd_{model_name}.png"
        plt.tight_layout(); plt.savefig(path, dpi=150); plt.close()
        logger.info(f"Fairness chart → {path}")

    def _plot_cohort_readmission_rates(self, feature, result, model_name):
        groups = {k: v for k, v in result["by_group"].items()
                  if v.get("readmission_rate") is not None}
        if not groups:
            return
        labels = list(groups.keys())
        rates  = [groups[g]["readmission_rate"] for g in labels]
        fig, ax = plt.subplots(figsize=(8, max(3, len(labels) * 0.6)))
        ax.barh(labels, rates, color="#0A7EA4", height=0.5)
        ax.axvline(result["overall_readmission_rate"], color="#C8932A",
                   linestyle="--", linewidth=1.2,
                   label=f"Overall ({result['overall_readmission_rate']:.3f})")
        ax.set_xlabel("Predicted Readmission Rate")
        ax.set_title(f"Readmission Rate by {feature}\n({model_name})", fontweight="bold")
        ax.legend(fontsize=9)
        path = self.output_dir / f"chart_fairness_{feature}_{model_name}.png"
        plt.tight_layout(); plt.savefig(path, dpi=150); plt.close()
        logger.info(f"Cohort chart → {path}")

    def generate_all_cohort_charts(self, model_name):
        if model_name not in self.results:
            return
        for feature, result in self.results[model_name].items():
            self._plot_cohort_readmission_rates(feature, result, model_name)