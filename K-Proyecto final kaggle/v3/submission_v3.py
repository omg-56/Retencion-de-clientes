import pandas as pd
import numpy as np
from sklearn.pipeline import Pipeline
from lightgbm import LGBMClassifier
from sklearn.model_selection import cross_val_predict
from sklearn.metrics import precision_recall_curve

# Importamos el pipeline V3 (que incluye Clustering y Ratios)
from preproc_boosting import get_boosting_pipeline

# --- PARÁMETROS GANADORES LIGHTGBM (Optimizados en Fase 5) ---
LGBM_PARAMS = {
    'n_estimators': 500,
    'learning_rate': 0.01,
    'num_leaves': 20,
    'max_depth': -1,
    'min_child_samples': 10,
    'class_weight': 'balanced',
    'random_state': 42,
    'verbose': -1,
    'n_jobs': 1,
    'device': 'gpu' # Si falla, cambiar a 'cpu'
}

def find_best_threshold(y_true, y_proba):
    """Encuentra el umbral que maximiza F1 usando todas las predicciones CV"""
    precisions, recalls, thresholds = precision_recall_curve(y_true, y_proba)
    f1_scores = 2 * (precisions * recalls) / (precisions + recalls)
    f1_scores = np.nan_to_num(f1_scores)
    best_idx = np.argmax(f1_scores)
    return thresholds[best_idx], f1_scores[best_idx]

def generate_final_submission():
    print("--- GENERANDO SUBMISSION FINAL: SOLO LIGHTGBM (V3) ---")
    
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

    # 2. Pipeline
    # Usamos preproc_boosting (que tiene Clustering, Ratios, etc.) + Imputation 'none'
    model = Pipeline([
        ('preprocessing', get_boosting_pipeline()),
        ('clf', LGBMClassifier(**LGBM_PARAMS))
    ])

    # 3. Calcular Umbral Óptimo Robusto
    # Hacemos cross-validation sobre todo el train para encontrar el mejor corte
    print("Calculando umbral óptimo con Cross-Validation (5-Folds)...")
    y_proba_cv = cross_val_predict(model, X, y, cv=5, method='predict_proba', n_jobs=1)[:, 1]
    best_thresh, best_f1_cv = find_best_threshold(y, y_proba_cv)
    
    print(f"✅ F1 Esperado (CV): {best_f1_cv:.5f}")
    print(f"✅ Umbral Matemático: {best_thresh:.4f}")

    # 4. Entrenamiento Total
    print(f"Entrenando modelo final con {len(X)} muestras...")
    model.fit(X, y)
    
    # 5. Predicción
    print("Prediciendo sobre test set...")
    y_test_proba = model.predict_proba(X_test)[:, 1]
    
    # Aplicamos el umbral calculado
    y_test_pred = (y_test_proba >= best_thresh).astype(int)
    
    # 6. Guardar
    filename = 'submission_lightgbm_v3_final.csv'
    pd.DataFrame({'CustomerId': ids, 'Exited': y_test_pred}).to_csv(filename, index=False)
    
    print(f"\n[OK] Guardado: {filename}")
    print(f"Tasa de fuga predicha: {y_test_pred.mean():.2%} (Target ideal: ~20%)")
    
    # Warning de seguridad
    if y_test_pred.mean() < 0.15 or y_test_pred.mean() > 0.25:
        print("⚠️ ADVERTENCIA: La tasa de fuga predicha se desvía mucho del 20%.")
        print("Considera ajustar el umbral manualmente si el LB baja.")

if __name__ == "__main__":
    generate_final_submission()