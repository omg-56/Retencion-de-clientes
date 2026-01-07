import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.metrics import f1_score, classification_report
from lightgbm import LGBMClassifier
from xgboost import XGBClassifier
from preproc_final import get_final_pipeline

# --- CONFIGURACIÓN DE LOS MODELOS ---

# 1. LIGHTGBM (Tu mejor modelo individual)
LGBM_PARAMS = {
    'n_estimators': 1000, 'learning_rate': 0.01, 'num_leaves': 31, 'max_depth': -1,
    'min_child_samples': 10, 'class_weight': 'balanced', 'random_state': 42,
    'verbose': -1, 'n_jobs': 1, 'device': 'gpu'
}
LGBM_THRESH = 0.60  # Un umbral manual razonable basado en experimentos anteriores


def run_comparison():
    print("--- COMPARATIVA FINAL: SINGLE VS SINGLE (80/20) ---")
    
    df = pd.read_csv('train.csv')
    X = df.drop('Exited', axis=1)
    y = df['Exited']
    
    # Mismo split que antes para ser justos
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.20, stratify=y, random_state=42)

    # --- EVALUANDO LIGHTGBM ---
    print("\n1. Entrenando LightGBM...")
    pipe_lgbm = Pipeline([
        ('preproc', get_final_pipeline()),
        ('clf', LGBMClassifier(**LGBM_PARAMS))
    ])
    pipe_lgbm.fit(X_train, y_train)
    
    prob_lgbm = pipe_lgbm.predict_proba(X_val)[:, 1]
    pred_lgbm = (prob_lgbm >= LGBM_THRESH).astype(int)
    f1_lgbm = f1_score(y_val, pred_lgbm)
    
    print(f"📊 LightGBM F1: {f1_lgbm:.5f} (Umbral {LGBM_THRESH})")

    
    
    print("\n" + "="*30)
    print("RESULTADOS:")
    print(f"LightGBM: {f1_lgbm:.5f}")

if __name__ == "__main__":
    run_comparison()