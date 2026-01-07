import pandas as pd
import numpy as np
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, cross_val_predict
from sklearn.metrics import f1_score, precision_recall_curve
from sklearn.pipeline import Pipeline

# Modelos
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

# IMPORTANTE: Usamos el nuevo pipeline específico para Boosting
from preproc_boosting import get_boosting_pipeline

# --- CONFIGURACIÓN GLOBAL ---
N_ITER_SEARCH = 25      # Número de combinaciones a probar (GPU permite subir esto)
CV_FOLDS = 5            # Folds estándar
RANDOM_STATE = 42

def get_best_threshold(model, X, y, cv):
    """
    Calcula el umbral óptimo usando validación cruzada.
    """
    # Predecimos probabilidades (usando n_jobs=1 por seguridad con GPU)
    y_proba = cross_val_predict(model, X, y, cv=cv, method='predict_proba', n_jobs=1)[:, 1]
    
    precisions, recalls, thresholds = precision_recall_curve(y, y_proba)
    numerator = 2 * (precisions * recalls)
    denominator = (precisions + recalls)
    f1_scores = np.divide(numerator, denominator, out=np.zeros_like(numerator), where=denominator!=0)
    
    best_idx = np.argmax(f1_scores)
    return thresholds[best_idx], f1_scores[best_idx]

def show_results(search_results, X, y, cv):
    """
    Muestra los resultados detallados y el Top 10.
    """
    print("\n📊 ANÁLISIS DE RESULTADOS TOP 10 (Pipeline V3)")
    
    results_df = pd.DataFrame(search_results.cv_results_)
    cols = ['rank_test_score', 'mean_test_score', 'std_test_score']
    param_cols = [c for c in results_df.columns if 'param_' in c]
    cols += param_cols
    
    top_results = results_df[cols].sort_values('rank_test_score').head(10)
    top_results.columns = [c.replace('param_clf__', '') for c in top_results.columns]
    print(top_results.to_string(index=False))
    
    best_model = search_results.best_estimator_
    print(f"\n🏆 MEJOR COMBINACIÓN (F1 Base: {search_results.best_score_:.4f}):")
    print(search_results.best_params_)
    
    print("\n🔧 Ajustando Umbral para el ganador...")
    best_thresh, best_f1 = get_best_threshold(best_model, X, y, cv)
    print(f"   >>> F1-Score OPTIMIZADO V3: {best_f1:.4f} (Umbral: {best_thresh:.3f})")
    
    return search_results.best_params_, best_thresh


def optimize_model_v3(model_name, X, y):
    print(f"\n{'='*60}")
    print(f"🚀 OPTIMIZANDO V3: {model_name.upper()} con Pipeline de Boosting")
    print(f"{'='*60}")
    
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    
    pipeline = None
    param_dist = {}
    
    if model_name == 'XGBoost':
        pipeline = Pipeline([
            ('preprocessing', get_boosting_pipeline()),
            ('clf', XGBClassifier(
                tree_method='hist', device='cuda',
                eval_metric='logloss', scale_pos_weight=4, 
                random_state=RANDOM_STATE
            ))
        ])
        
        param_dist = {
            'clf__n_estimators': [100, 300, 500, 1000],
            'clf__learning_rate': [0.01, 0.05, 0.1, 0.2],
            'clf__max_depth': [3, 5, 7, 10],
            'clf__subsample': [0.6, 0.8, 1.0],
            'clf__colsample_bytree': [0.6, 0.8, 1.0],
            'clf__reg_alpha': [0, 0.01, 0.1, 1],
            'clf__reg_lambda': [0, 0.01, 0.1, 1]
        }
        
    elif model_name == 'LightGBM':
        pipeline = Pipeline([
            ('preprocessing', get_boosting_pipeline()),
            ('clf', LGBMClassifier(
                device='gpu',
                class_weight='balanced', 
                random_state=RANDOM_STATE, verbose=-1
            ))
        ])
        
        param_dist = {
            'clf__n_estimators': [500, 1000, 2000],
            'clf__learning_rate': [0.005, 0.01, 0.05],
            'clf__num_leaves': [20, 31, 50, 80],
            'clf__max_depth': [-1, 10, 15],
            'clf__min_child_samples': [10, 20, 50]
        }

    else:
        print("Modelo no reconocido.")
        return

    # --- EJECUCIÓN ---
    print(f"Probando {N_ITER_SEARCH} combinaciones aleatorias...")
    
    search = RandomizedSearchCV(
        pipeline, 
        param_distributions=param_dist,
        n_iter=N_ITER_SEARCH,
        scoring='f1',
        cv=cv,
        verbose=1,
        n_jobs=1, # IMPORTANTE: 1 para modelos GPU
        random_state=RANDOM_STATE
    )
    
    search.fit(X, y)
    
    # Mostrar resultados y devolver el mejor
    best_params, best_threshold = show_results(search, X, y, cv)
    return best_params, best_threshold


if __name__ == "__main__":
    try:
        print("Cargando datos...")
        df = pd.read_csv('train.csv')
        X = df.drop('Exited', axis=1)
        y = df['Exited']
        
        # Guardaremos los resultados para usarlos en el submission
        results = {}
        
        # Ejecutamos para ambos modelos
        xgb_params, xgb_thresh = optimize_model_v3('XGBoost', X, y)
        results['XGBoost'] = {'params': xgb_params, 'threshold': xgb_thresh}
        
        lgbm_params, lgbm_thresh = optimize_model_v3('LightGBM', X, y)
        results['LightGBM'] = {'params': lgbm_params, 'threshold': lgbm_thresh}
        
        print("\n\n--- RESUMEN FINAL DE OPTIMIZACIÓN ---")
        print(f"XGBoost Params: {results['XGBoost']['params']}")
        print(f"XGBoost Threshold: {results['XGBoost']['threshold']}")
        print(f"LightGBM Params: {results['LightGBM']['params']}")
        print(f"LightGBM Threshold: {results['LightGBM']['threshold']}")

    except FileNotFoundError:
        print("Error: train.csv no encontrado.")