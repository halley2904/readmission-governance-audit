# uci_readmission/robustness.py
"""
UCI Readmission Robustness Tester — Clinical Failure Injection

Five clinically meaningful failure scenarios for hospital readmission context:
  1. Diagnosis corruption      — discharge coding errors
  2. Missing utilisation data  — broken prior encounter history feeds
  3. Age band corruption       — EHR migration / demographic entry errors
  4. Medication noise          — medication reconciliation failures
  5. Multi-field degradation   — combined real-world pipeline failure

Each scenario corrupts features via out-of-distribution sentinel values
so the corruption passes through SimpleImputer and hits the model as
genuine distribution shift (not cleaned away as NaN).

NIST AI RMF alignment: MS-2.6 (Robustness and resilience testing)
"""

import logging
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.metrics import f1_score, accuracy_score

logger = logging.getLogger("UCIReadmission.Robustness")

SCENARIOS = {
    "diagnosis_corruption": {
        "description": "number_diagnoses + lab procedures corrupted (discharge coding error)",
        "clinical_rationale": (
            "Discharge diagnosis coding errors occur under time pressure in high-volume "
            "hospital settings. Incomplete coding means number_diagnoses understates "
            "true clinical complexity — the model receives a misleadingly simple picture."
        ),
        "null_rate": 0.20,
    },
    "missing_utilisation_fields": {
        "description": "Prior encounter history corrupted — inpatient/emergency counts as sentinels",
        "clinical_rationale": (
            "number_inpatient and number_emergency are the strongest readmission predictors. "
            "Broken EHR data feeds — common in hospital system migrations — send these "
            "as impossible sentinel values, destroying the model's most predictive signal."
        ),
        "null_rate": 0.20,
    },
    "age_band_corruption": {
        "description": "Age band set to unknown category (EHR migration / demographic entry error)",
        "clinical_rationale": (
            "Hospital EHR system migrations and upgrades frequently corrupt demographic "
            "fields. An unknown age band triggers OneHotEncoder all-zero output — "
            "a silent failure that removes age signal without raising an error."
        ),
        "null_rate": 0.10,
    },
    "medication_noise": {
        "description": "Medication count zeroed + insulin status unknown (reconciliation failure)",
        "clinical_rationale": (
            "Medication reconciliation failures at discharge are a leading cause of "
            "30-day readmission in diabetic patients. If medication data does not flow "
            "from the discharge summary to the prediction engine, the model loses "
            "critical treatment intensity signal."
        ),
        "null_rate": 0.05,
    },
    "multi_field_degradation": {
        "description": "Combined: 15% diagnosis + 10% utilisation + 5% age corruption",
        "clinical_rationale": (
            "Real data pipeline failures rarely affect a single field. "
            "This scenario simulates a degraded hospital data infrastructure "
            "affecting diagnosis coding, encounter history, and demographics simultaneously — "
            "the most realistic real-world failure pattern."
        ),
        "null_rate": 0.15,
    },
}


class ClinicalRobustnessInjector:
    """
    Injects clinically meaningful corruptions into the feature DataFrame.
    Every method starts with df.copy() — original data is never mutated.
    Uses out-of-distribution sentinel values, not NaN, so SimpleImputer
    does not silently clean them before they reach the model.
    """

    def inject_diagnosis_corruption(self, df, rate=0.20):
        """
        Corrupt number_diagnoses and num_lab_procedures with extreme OOD sentinels.
        -99 is ~15 standard deviations below the training mean for number_diagnoses (~7.4).
        Forces the model into distribution-shift territory on its complexity features.
        """
        df = df.copy()
        mask = np.random.rand(len(df)) < rate
        df.loc[mask, "number_diagnoses"]   = -99
        df.loc[mask, "num_lab_procedures"] = -99
        return df

    def inject_missing_utilisation(self, df, rate=0.20):
        """
        Set number_inpatient and number_emergency to impossible sentinel (999).
        Real training max for number_inpatient is ~20. 999 is ~50σ from mean.
        Simulates broken prior encounter history feeds.
        """
        df = df.copy()
        mask = np.random.rand(len(df)) < rate
        df.loc[mask, "number_inpatient"] = 999
        df.loc[mask, "number_emergency"] = 999
        return df

    def inject_age_corruption(self, df, rate=0.10):
        """
        Set age to an unseen category string.
        OneHotEncoder produces all-zeros for unknown categories (handle_unknown='ignore').
        The model silently loses age signal for these records.
        """
        df = df.copy()
        mask = np.random.rand(len(df)) < rate
        df.loc[mask, "age"] = "UNKNOWN_BAND"
        return df

    def inject_medication_noise(self, df, rate=0.05):
        """
        Zero out num_medications and set insulin to unseen category.
        Simulates medication reconciliation data not flowing from discharge summary.
        """
        df = df.copy()
        mask = np.random.rand(len(df)) < rate
        df.loc[mask, "num_medications"] = 0
        df.loc[mask, "insulin"]         = "UNKNOWN"
        return df

    def inject_multi_field(self, df, rate=0.15):
        """Combined scenario — multiple fields corrupted simultaneously."""
        df = self.inject_diagnosis_corruption(df, rate=rate)
        df = self.inject_missing_utilisation(df, rate=rate * 0.67)
        df = self.inject_age_corruption(df, rate=rate * 0.33)
        return df


class RobustnessEvaluator:
    """
    Runs each injection scenario, computes F1 decay,
    and returns structured results for risk_interpreter.py.
    """

    def __init__(self, output_dir="D:/UCI-readmission/data/processed"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.injector = ClinicalRobustnessInjector()
        self.results  = {}

    def run_all(self, model, X_test, y_test, model_name):
        y_pred_base = model.predict(X_test)
        baseline_f1 = float(f1_score(y_test, y_pred_base, zero_division=0))
        logger.info(f"Baseline F1={baseline_f1:.4f}")

        scenario_results = {"baseline_f1": baseline_f1, "scenarios": {}}

        injectors = {
            "diagnosis_corruption":      (self.injector.inject_diagnosis_corruption, 0.20),
            "missing_utilisation_fields":(self.injector.inject_missing_utilisation,  0.20),
            "age_band_corruption":       (self.injector.inject_age_corruption,       0.10),
            "medication_noise":          (self.injector.inject_medication_noise,     0.05),
            "multi_field_degradation":   (self.injector.inject_multi_field,          0.15),
        }

        for scenario_key, (inject_fn, rate) in injectors.items():
            meta = SCENARIOS[scenario_key]
            np.random.seed(42)

            X_degraded  = inject_fn(X_test, rate=rate)
            y_pred_deg  = model.predict(X_degraded)
            degraded_f1 = float(f1_score(y_test, y_pred_deg, zero_division=0))
            decay_pct   = (baseline_f1 - degraded_f1) / max(baseline_f1, 0.001) * 100

            scenario_results["scenarios"][scenario_key] = {
                "description":               meta["description"],
                "clinical_rationale":        meta["clinical_rationale"],
                "injection_rate":            rate,
                "baseline_f1":               round(baseline_f1, 4),
                "degraded_f1":               round(degraded_f1, 4),
                "decay_pct":                 round(decay_pct, 2),
                "warning_threshold_exceeded": decay_pct > 5.0,
                "danger_threshold_exceeded":  decay_pct > 20.0,
            }
            flag = ("🔴 DANGER"  if decay_pct > 20.0
                    else "🟡 WARNING" if decay_pct > 5.0
                    else "✅ OK")
            logger.info(f"{scenario_key:35s}  F1: {baseline_f1:.3f} → "
                        f"{degraded_f1:.3f}  (decay {decay_pct:.1f}%)  {flag}")

        self.results[model_name] = scenario_results
        self._plot(scenario_results, model_name)
        return scenario_results

    def _plot(self, results, model_name):
        scenarios = list(results["scenarios"].keys())
        baselines = [results["baseline_f1"]] * len(scenarios)
        degraded  = [results["scenarios"][s]["degraded_f1"]  for s in scenarios]
        decays    = [results["scenarios"][s]["decay_pct"]    for s in scenarios]
        labels    = [SCENARIOS[s]["description"]             for s in scenarios]

        colors = ["#B03A2E" if d > 20 else "#C8932A" if d > 5 else "#1E7A4A"
                  for d in decays]

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

        x = np.arange(len(scenarios))
        ax1.barh(x - 0.2, baselines, height=0.35, color="#0A7EA4",
                 label="Baseline F1", alpha=0.8)
        ax1.barh(x + 0.2, degraded,  height=0.35, color=colors,
                 label="Degraded F1", alpha=0.8)
        ax1.set_yticks(x)
        ax1.set_yticklabels(
            [l[:45] + "…" if len(l) > 45 else l for l in labels], fontsize=8)
        ax1.set_xlabel("F1 Score")
        ax1.set_title(f"Robustness — F1 Under Clinical Scenarios\n({model_name})",
                      fontweight="bold")
        ax1.legend(fontsize=9)

        bar2 = ax2.barh(labels, decays, color=colors, height=0.5)
        ax2.axvline(20, color="#B03A2E", linestyle="--", linewidth=1.2,
                    label="Danger threshold (20%)")
        ax2.axvline(5,  color="#C8932A", linestyle="--", linewidth=1,
                    label="Warning threshold (5%)")
        ax2.set_xlabel("F1 Decay (%)")
        ax2.set_title(f"F1 Decay by Scenario\n({model_name})", fontweight="bold")
        ax2.legend(fontsize=9)
        ax2.set_yticklabels(
            [l[:40] + "…" if len(l) > 40 else l for l in labels], fontsize=8)
        for bar, val in zip(bar2, decays):
            ax2.text(max(val + 0.3, 0.5), bar.get_y() + bar.get_height() / 2,
                     f"{val:.1f}%", va="center", fontsize=8)

        plt.tight_layout()
        path = self.output_dir / f"chart_robustness_{model_name}.png"
        plt.savefig(path, dpi=150); plt.close()
        logger.info(f"Robustness chart → {path}")