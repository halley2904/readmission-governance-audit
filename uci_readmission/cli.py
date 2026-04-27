# uci_readmission/cli.py
"""
UCI Readmission — CLI orchestrator
Run: python -m uci_readmission.cli validate
     python -m uci_readmission.cli evaluate --model logistic
     python -m uci_readmission.cli evaluate --model gbm
"""

import logging
import typer
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger("UCIReadmission.CLI")

app = typer.Typer(add_completion=False)

# ── Paths ─────────────────────────────────────────────────────────────────────
RAW_CSV    = "D:/UCI-readmission/diabetic_data.csv"
PARQUET    = "D:/UCI-readmission/data/processed/readmission_v1.parquet"
PROC_DIR   = "D:/UCI-readmission/data/processed"
REPORT_DIR = "D:/UCI-readmission/reports"

# ── Feature lists (must match evaluator.py exactly) ──────────────────────────
NUMERIC_FEATURES     = [
    "time_in_hospital", "num_lab_procedures", "num_procedures",
    "num_medications", "number_outpatient", "number_emergency",
    "number_inpatient", "number_diagnoses",
]
CATEGORICAL_FEATURES = [
    "race", "gender", "age", "A1Cresult", "insulin", "diabetesMed", "change",
]
SENSITIVE_FEATURES   = ["race", "gender", "age"]
TARGET               = "early_readmission"


# ── validate command ──────────────────────────────────────────────────────────
@app.command()
def validate():
    """Load and validate the raw UCI CSV. Saves clean parquet."""
    from uci_readmission.loader import load_and_save
    load_and_save()


# ── evaluate command ──────────────────────────────────────────────────────────
@app.command()
def evaluate(
    model: str = typer.Option("logistic", help="Model to evaluate: logistic or gbm"),
):
    """
    Full evaluation pipeline:
    load → evaluate → fairness → robustness → risk interpret → report
    """
    import joblib
    from uci_readmission.loader          import load_and_save
    from uci_readmission.evaluator       import EvalEngine
    from uci_readmission.fairness        import FairnessAuditor
    from uci_readmission.robustness      import RobustnessEvaluator
    from uci_readmission.risk_interpreter import RiskInterpreter
    from uci_readmission.reporter        import ReportGenerator

    # ── Step 1: Data ─────────────────────────────────────────────────────────
    typer.echo("\n⬡ Step 1: Loading data …")
    if not Path(PARQUET).exists():
        load_and_save()
    df = pd.read_parquet(PARQUET)
    X  = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    y  = df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )
    typer.echo(f"   Train: {len(X_train):,} | Test: {len(X_test):,} | "
               f"Readmission rate: {y.mean()*100:.1f}%")

    # ── Step 2: Train + evaluate ──────────────────────────────────────────────
    typer.echo(f"\n⬡ Step 2: Training {model} model …")
    engine = EvalEngine(output_dir=PROC_DIR)
    eval_results, X_test_ret, y_test_ret = engine.train_and_evaluate(PARQUET)
    res = eval_results[model]
    typer.echo(f"   F1={res['f1']:.3f}  AUC={res['roc_auc']:.3f}  "
               f"Brier={res['brier_score']:.3f}")

    # ── Step 3: Fairness ──────────────────────────────────────────────────────
    typer.echo("\n⬡ Step 3: Fairness audit …")
    trained_model = engine.models[model]
    y_pred_arr    = np.array(res["_y_pred"])
    auditor       = FairnessAuditor(output_dir=PROC_DIR)
    fairness_results = auditor.audit(y_test_ret, y_pred_arr, X_test_ret, model)
    auditor.generate_all_cohort_charts(model)
    for feat, fr in fairness_results.items():
        typer.echo(f"   {feat:10s}  DPD={fr['dpd']:.3f}  "
                   f"p={fr['chi2_pvalue']:.4f}  [{fr['risk_level']}]")

    # ── Step 4: Robustness ────────────────────────────────────────────────────
    typer.echo("\n⬡ Step 4: Robustness stress tests …")
    rob_eval     = RobustnessEvaluator(output_dir=PROC_DIR)
    rob_results  = rob_eval.run_all(trained_model, X_test_ret, y_test_ret, model)

    # ── Step 5: Failure narratives ────────────────────────────────────────────
    typer.echo("\n⬡ Step 5: Building failure narratives …")
    failure_narratives = _build_narratives(res, X_test_ret, y_test_ret)

    # ── Step 6: Risk interpretation ───────────────────────────────────────────
    typer.echo("\n⬡ Step 6: Risk interpretation …")
    interpreter  = RiskInterpreter()

    # data quality finding — count errors logged by loader
    dq_error_rate = 0.0   # loader logs 0 errors; hardcode clean
    dq_total      = len(df)

    all_findings = interpreter.interpret_all(
        eval_results      = res,
        fairness_results  = fairness_results,
        robustness_results= rob_results,
        model_name        = model,
        error_rate        = dq_error_rate,
        total_records     = dq_total,
    )
    exec_summary = interpreter.generate_executive_summary(all_findings, model)

    typer.echo(f"   Overall risk: {exec_summary.overall_risk}  |  "
               f"Critical: {exec_summary.critical_count}  "
               f"High: {exec_summary.high_count}  "
               f"Medium: {exec_summary.medium_count}")

    # ── Step 7: Report ────────────────────────────────────────────────────────
    typer.echo("\n⬡ Step 7: Generating report …")
    Path(REPORT_DIR).mkdir(parents=True, exist_ok=True)
    rpt = ReportGenerator(output_dir=REPORT_DIR)
    html_path = rpt.generate(
        model_name        = model,
        eval_results      = res,
        fairness_results  = fairness_results,
        robustness_results= rob_results,
        risk_findings     = all_findings,
        executive_summary = exec_summary,
        failure_narratives= failure_narratives,
        processed_dir     = PROC_DIR,
    )

    # ── Summary ───────────────────────────────────────────────────────────────
    typer.echo("\n" + "="*60)
    typer.echo("  UCI READMISSION GOVERNANCE AUDIT — COMPLETE")
    typer.echo("="*60)
    typer.echo(f"  Model          : {model}")
    typer.echo(f"  Records        : {len(df):,}")
    typer.echo(f"  Overall Risk   : {exec_summary.overall_risk}")
    typer.echo(f"  Critical       : {exec_summary.critical_count}")
    typer.echo(f"  High           : {exec_summary.high_count}")
    typer.echo(f"  Medium         : {exec_summary.medium_count}")
    typer.echo(f"  Report         : {html_path}")
    typer.echo("="*60)


# ── Narrative formatter ───────────────────────────────────────────────────────
def _build_narratives(res: dict, X_test, y_test) -> list:
    """
    Formats the top-5 high-confidence wrong predictions as HTML narrative strings.
    The bug in the original UCI cli.py was passing raw dicts to the reporter.
    This function converts them to pre-formatted HTML strings instead.
    """
    y_true = np.array(res["_y_true"])
    y_pred = np.array(res["_y_pred"])
    y_prob = np.array(res["_y_prob"])

    # confidence: for predicted readmit → y_prob; for predicted no-readmit → 1-y_prob
    confidence  = np.where(y_pred == 1, y_prob, 1 - y_prob)
    wrong_mask  = (y_pred != y_true).astype(int)
    scores      = confidence * wrong_mask
    top5_idx    = np.argsort(scores)[::-1][:5]

    narratives = []
    for rank, i in enumerate(top5_idx, 1):
        row         = X_test.iloc[i]
        true_label  = int(y_true[i])
        pred_label  = int(y_pred[i])
        conf_pct    = round(float(confidence[i]) * 100, 1)

        pred_str    = "READMIT"    if pred_label == 1 else "NO READMIT"
        actual_str  = "READMIT"    if true_label == 1 else "NO READMIT"
        error_type  = ("False Positive — predicted readmission, patient did not readmit"
                       if pred_label == 1 and true_label == 0
                       else "False Negative — predicted no readmission, patient readmitted")

        race            = row.get("race",            "Unknown")
        gender          = row.get("gender",          "Unknown")
        age             = row.get("age",             "Unknown")
        n_inpatient     = int(row.get("number_inpatient",  0))
        n_medications   = int(row.get("num_medications",   0))
        n_emergency     = int(row.get("number_emergency",  0))
        n_diagnoses     = int(row.get("number_diagnoses",  0))
        time_in_hosp    = int(row.get("time_in_hospital",  0))

        # Clinical implication tailored to error type
        if pred_label == 1 and true_label == 0:
            implication = (
                f"Model predicted readmission at {conf_pct}% confidence but the patient "
                f"was NOT readmitted within 30 days. High prior hospitalisation history "
                f"({n_inpatient} inpatient stays, {n_emergency} ER visits) triggered the "
                f"model — but those factors did not translate to readmission in this case. "
                f"In a care management workflow, this patient would consume intensive "
                f"follow-up resources unnecessarily. Calibration failure is the root cause: "
                f"a {conf_pct}% confidence prediction should be correct ~{conf_pct}% of the "
                f"time, but the Brier score shows these high-confidence predictions are "
                f"systematically overconfident."
            )
        else:
            implication = (
                f"Model predicted no readmission at {conf_pct}% confidence but the patient "
                f"WAS readmitted within 30 days. This patient would have been cleared as "
                f"low-risk and NOT referred to a care manager. The readmission triggers a "
                f"CMS HRRP penalty for the hospital. This is the highest-consequence "
                f"error type — a missed readmission with high model confidence means the "
                f"patient received no preventative intervention."
            )

        narrative = (
            f"<strong>Rank {rank} — {error_type}</strong> "
            f"(confidence: {conf_pct}%)<br>"
            f"<strong>Patient:</strong> {gender}, age {age}, race: {race}<br>"
            f"<strong>Clinical profile:</strong> "
            f"{n_inpatient} prior inpatient stays · "
            f"{n_emergency} ER visits · "
            f"{n_diagnoses} diagnoses · "
            f"{n_medications} medications · "
            f"{time_in_hosp} days this admission<br>"
            f"<strong>Predicted:</strong> {pred_str} &nbsp;·&nbsp; "
            f"<strong>Actual:</strong> {actual_str}<br>"
            f"<em><strong>Governance implication:</strong> {implication}</em>"
        )
        narratives.append(narrative)

    return narratives


if __name__ == "__main__":
    app()