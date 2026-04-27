# uci_readmission/evaluator.py
import logging, numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.linear_model  import LogisticRegression
from sklearn.ensemble      import GradientBoostingClassifier
from sklearn.pipeline      import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute        import SimpleImputer
from sklearn.compose       import ColumnTransformer
from sklearn.calibration   import calibration_curve
from sklearn.metrics       import (accuracy_score, f1_score,
    roc_auc_score, brier_score_loss, confusion_matrix, roc_curve)
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_sample_weight
import joblib

logger = logging.getLogger('UCIReadmission.Evaluator')

NUMERIC_FEATURES     = ['time_in_hospital','num_lab_procedures','num_procedures',
                         'num_medications','number_outpatient','number_emergency',
                         'number_inpatient','number_diagnoses']
CATEGORICAL_FEATURES = ['race','gender','age','A1Cresult','insulin','diabetesMed','change']
TARGET               = 'early_readmission'
PROCESSED_DIR        = Path('D:/UCI-readmission/data/processed')

def build_preprocessor():
    num_pipe = Pipeline([('impute', SimpleImputer(strategy='median')),
                         ('scale',  StandardScaler())])
    cat_pipe = Pipeline([('impute', SimpleImputer(strategy='constant', fill_value='Unknown')),
                         ('encode', OneHotEncoder(handle_unknown='ignore', sparse_output=False))])
    return ColumnTransformer([('num', num_pipe, NUMERIC_FEATURES),
                              ('cat', cat_pipe, CATEGORICAL_FEATURES)])

class EvalEngine:
    def __init__(self, output_dir=PROCESSED_DIR):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.results, self.models = {}, {}

    def load_data(self, parquet_path):
        df = pd.read_parquet(parquet_path)
        X  = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
        y  = df[TARGET]
        logger.info(f'Dataset: {len(df):,} rows | readmission rate: {y.mean()*100:.1f}%')
        return train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)

    def train_and_evaluate(self, parquet_path):
        X_train, X_test, y_train, y_test = self.load_data(parquet_path)
        pre   = build_preprocessor()
        specs = {
            'logistic': Pipeline([('pre', pre), ('model',
                LogisticRegression(class_weight='balanced', max_iter=1000, random_state=42))]),
            'gbm':      Pipeline([('pre', pre), ('model',
                GradientBoostingClassifier(n_estimators=100, max_depth=4,
                    learning_rate=0.1, random_state=42))]),
        }
        sw = compute_sample_weight('balanced', y_train)
        for name, pipe in specs.items():
            logger.info(f'Training {name}...')
            if name == 'gbm':
                pipe.fit(X_train, y_train, model__sample_weight=sw)
            else:
                pipe.fit(X_train, y_train)
            self.models[name] = pipe
            y_pred = pipe.predict(X_test)
            y_prob = pipe.predict_proba(X_test)[:,1]
            self.results[name] = self._compute_metrics(y_test, y_pred, y_prob, name)
        self._save_models()
        self._plot_roc(y_test)
        self._plot_calibration()
        return self.results, X_test, y_test

    def _compute_metrics(self, y_true, y_pred, y_prob, name):
        fp, mp = calibration_curve(y_true, y_prob, n_bins=10)
        cm = confusion_matrix(y_true, y_pred)
        hce = self._high_conf_errors(y_true, y_pred, y_prob)
        return {'model_name': name,
                'accuracy': round(float(accuracy_score(y_true,y_pred)),4),
                'f1':       round(float(f1_score(y_true,y_pred,zero_division=0)),4),
                'roc_auc':  round(float(roc_auc_score(y_true,y_prob)),4),
                'brier_score': round(float(brier_score_loss(y_true,y_prob)),4),
                'confusion_matrix': cm.tolist(),
                'calibration_frac_pos': fp.tolist(),
                'calibration_mean_pred': mp.tolist(),
                'high_conf_wrong_count': hce['count'],
                'high_conf_wrong_rate':  hce['rate'],
                'total_test_samples': len(y_true),
                '_y_true': list(y_true), '_y_pred': list(y_pred), '_y_prob': list(y_prob)}

    def _high_conf_errors(self, y_true, y_pred, y_prob, threshold=0.85):
        mask = (y_prob > threshold) & (np.array(y_pred) != np.array(y_true))
        return {'count': int(mask.sum()), 'rate': round(float(mask.sum()/max(len(y_true),1)),4)}
    def _save_models(self):
        for name, m in self.models.items():
            joblib.dump(m, self.output_dir / f'model_{name}.pkl')

    def _plot_roc(self, y_test):
        fig, ax = plt.subplots(figsize=(7,5))
        colors = {'logistic':'#0A7EA4','gbm':'#C8932A'}
        ax.plot([0,1],[0,1],'k--',alpha=0.4,label='Random baseline')
        for name, res in self.results.items():
            fpr, tpr, _ = roc_curve(list(y_test), res['_y_prob'])
            ax.plot(fpr, tpr, color=colors.get(name,'#333'), linewidth=2,
                    label=f"{name}  (AUC={res['roc_auc']:.3f})")
        ax.set_xlabel('False Positive Rate'); ax.set_ylabel('True Positive Rate')
        ax.set_title('ROC Curve — UCI Readmission Model Comparison', fontsize=13, fontweight='bold')
        ax.legend(loc='lower right')
        plt.tight_layout()
        plt.savefig(self.output_dir / 'chart_roc.png', dpi=150); plt.close()

    def _plot_calibration(self):
        fig, ax = plt.subplots(figsize=(7,5))
        ax.plot([0,1],[0,1],'k--',alpha=0.4,label='Perfect calibration')
        for name, res in self.results.items():
            ax.plot(res['calibration_mean_pred'], res['calibration_frac_pos'],
                    's-', label=name)
        ax.set_xlabel('Mean Predicted Probability'); ax.set_ylabel('Fraction of Positives')
        ax.set_title('Calibration Curve', fontsize=13, fontweight='bold')
        ax.legend()
        plt.tight_layout()
        plt.savefig(self.output_dir / 'chart_calibration.png', dpi=150); plt.close()
