import pandas as pd
import numpy as np
from sklearn.pipeline import Pipeline
from lightgbm import LGBMClassifier
from sklearn.model_selection import cross_val_predict
from sklearn.metrics import precision_recall_curve

# Importamos el pipeline FINAL (Target Encoding + Clusters)
from preproc_final import get_final_pipeline

# --- PARÁMETROS GANADORES (OPTIMIZACIÓN V4) ---
LGBM_PARAMS = {
    'reg_lambda': 0,
    'reg_alpha': 0,
    'num_leaves': 31,
    'n_estimators': 1000,
    'min_child_samples': 10,
    'max_depth': 10,
    'learning_rate': 0.01,
    # Configuración Fija
    'class_weight': 'balanced',
    'random_state': 42,
    'verbose': -1,
    'n_jobs': 1,
    'device': 'gpu' 
}

def find_best_threshold(y_true, y_proba):
    """Calcula el umbral que maximiza F1"""
    precisions, recalls, thresholds = precision_recall_curve(y_true, y_proba)
    f1_scores = 2 * (precisions * recalls) / (precisions + recalls)
    f1_scores = np.nan_to_num(f1_scores)
    best_idx = np.argmax(f1_scores)
    return thresholds[best_idx], f1_scores[best_idx]

def generate_final_submission(manual_threshold=None):
    print("--- GENERANDO SUBMISSION FINAL (V4 - ALL FEATURES) ---")
    
    # 1. Carga
    try:
        train_df = pd.read_csv('train.csv')
        test_df = pd.read_csv('test.csv')
    except FileNotFoundError:
        print("Error: Faltan archivos.")
        return

    ids = test_df['CustomerId']
    X = train_df.drop('Exited', axis=1)
    y = train_df['Exited']
    X_test = test_df

    # 2. Construir Pipeline
    model = Pipeline([
        ('preprocessing', get_final_pipeline()),
        ('clf', LGBMClassifier(**LGBM_PARAMS))
    ])

    # 3. Referencia de Umbral Óptimo (Calculado siempre para comparar)
    print("Calculando referencia óptima con Cross-Validation...")
    y_proba_cv = cross_val_predict(model, X, y, cv=5, method='predict_proba', n_jobs=1)[:, 1]
    best_thresh, best_f1_cv = find_best_threshold(y, y_proba_cv)
    
    print(f"ℹ️  F1 Esperado (CV Local): {best_f1_cv:.5f}")
    print(f"ℹ️  Umbral Matemático:     {best_thresh:.4f}")

    # 4. Decisión de Umbral
    if manual_threshold is not None:
        final_thresh = manual_threshold
        print(f"⚠️ APLICANDO UMBRAL MANUAL (OVERRIDE): {final_thresh}")
    else:
        final_thresh = best_thresh
        print(f"✅ Usando umbral calculado: {final_thresh:.4f}")

    # 5. Entrenar Modelo Final
    print(f"Entrenando modelo final con {len(X)} muestras...")
    model.fit(X, y)
    
    # 6. Predicción
    print("Prediciendo sobre test set...")
    y_test_proba = model.predict_proba(X_test)[:, 1]
    
    # Aplicamos el umbral decidido
    y_test_pred = (y_test_proba >= final_thresh).astype(int)
    
    # 7. Guardar
    filename = 'submission_v4_manual.csv'
    pd.DataFrame({'CustomerId': ids, 'Exited': y_test_pred}).to_csv(filename, index=False)
    
    print(f"\n[OK] Guardado: {filename}")
    print(f"Tasa de fuga predicha: {y_test_pred.mean():.2%} (Target ideal ~20%)")
    
    if y_test_pred.mean() < 0.18 or y_test_pred.mean() > 0.23:
        print(f"⚠️ NOTA: La tasa se desvía del 20% original. Revisa si el umbral ({final_thresh:.3f}) es adecuado.")

if __name__ == "__main__":
    # --- CONFIGURACIÓN DE USUARIO ---
    # Pon None para usar el cálculo automático.
    # Pon un número (ej. 0.55) para forzar ese umbral.
    
    OVERRIDE_THRESHOLD = None  # <--- MODIFICA ESTO
    
    generate_final_submission(manual_threshold=OVERRIDE_THRESHOLD)