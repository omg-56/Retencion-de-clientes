import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Validación y Métricas
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, RepeatedStratifiedKFold, cross_val_predict
from sklearn.metrics import f1_score, precision_recall_curve
from sklearn.pipeline import Pipeline

# Modelos
from sklearn.svm import SVC
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

# Nuestro Pipeline
from preproc_v2 import get_main_pipeline

# --- CONFIGURACIÓN GLOBAL ---
N_ITER_SEARCH = 20      # Número de combinaciones a probar (GPU permite subir esto)
CV_FOLDS = 5            # Folds estándar
CV_REPEATS = 1          # Subir a 2 o 3 si quieres máxima robustez (tarda más)
RANDOM_STATE = 42

def get_best_threshold(model, X, y, cv):
    """
    Calcula el umbral óptimo usando validación cruzada.
    """
    # Obtenemos las probabilidades 'limpias' usando CV
    y_proba = cross_val_predict(model, X, y, cv=cv, method='predict_proba', n_jobs=-1)[:, 1]
    
    precisions, recalls, thresholds = precision_recall_curve(y, y_proba)
    # F1 = 2 * (P*R) / (P+R)
    numerator = 2 * (precisions * recalls)
    denominator = (precisions + recalls)
    f1_scores = np.divide(numerator, denominator, out=np.zeros_like(numerator), where=denominator!=0)
    
    best_idx = np.argmax(f1_scores)
    return thresholds[best_idx], f1_scores[best_idx]

def show_results(search_results, X, y, cv):
    """
    Muestra los resultados detallados y el Top 10.
    """
    print("\n📊 ANÁLISIS DE RESULTADOS TOP 10")
    
    # Extraemos resultados a un DataFrame
    results_df = pd.DataFrame(search_results.cv_results_)
    
    # Seleccionamos columnas interesantes (params + scores)
    cols = ['rank_test_score', 'mean_test_score', 'std_test_score']
    # Añadimos columnas de parámetros dinámicamente
    param_cols = [c for c in results_df.columns if 'param_' in c]
    cols += param_cols
    
    # Ordenamos y mostramos
    top_results = results_df[cols].sort_values('rank_test_score').head(10)
    
    # Limpiamos nombres de columnas para leer mejor
    top_results.columns = [c.replace('param_clf__', '') for c in top_results.columns]
    print(top_results.to_string(index=False))
    
    # Análisis del MEJOR modelo
    best_model = search_results.best_estimator_
    print(f"\n🏆 MEJOR COMBINACIÓN (F1 Base: {search_results.best_score_:.4f}):")
    print(search_results.best_params_)
    
    # Threshold Tuning para el ganador
    print("\n🔧 Ajustando Umbral para el ganador...")
    best_thresh, best_f1 = get_best_threshold(best_model, X, y, cv)
    print(f"   >>> F1-Score OPTIMIZADO: {best_f1:.4f} (Umbral: {best_thresh:.3f})")

def optimize_model(model_name, X, y):
    print(f"\n{'='*60}")
    print(f"🚀 OPTIMIZANDO: {model_name.upper()}")
    print(f"{'='*60}")
    
    # Validación Cruzada Robusta
    # RepeatedStratifiedKFold reduce el riesgo de que el resultado sea suerte por el random_state
    cv = RepeatedStratifiedKFold(n_splits=CV_FOLDS, n_repeats=CV_REPEATS, random_state=RANDOM_STATE)
    
    pipeline = None
    param_dist = {}
    
    # --- CONFIGURACIÓN DE MODELOS ---
    
    if model_name == 'SVM':
        # SVM: Pipeline CON Imputación
        pipeline = Pipeline([
            ('preprocessing', get_main_pipeline(imputation_method='iterative')),
            ('clf', SVC(class_weight='balanced', probability=True, random_state=RANDOM_STATE))
        ])
        
        param_dist = {
            'clf__C': [0.1, 1, 10, 50, 100],
            'clf__gamma': ['scale', 'auto', 0.1, 0.01, 0.001],
            'clf__kernel': ['rbf', 'poly'] # Añadimos poly por si acaso
        }
        
    elif model_name == 'XGBoost':
        # XGB: Pipeline SIN Imputación + GPU
        pipeline = Pipeline([
            ('preprocessing', get_main_pipeline(imputation_method='none')),
            ('clf', XGBClassifier(
                tree_method='hist', device='cuda', # Activar GPU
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
            'clf__reg_alpha': [0, 0.01, 0.1, 1, 10], # Regularización L1
            'clf__reg_lambda': [0, 0.01, 0.1, 1, 10], # Regularización L2
            'clf__gamma': [0, 0.1, 1, 5] # Minimum loss reduction
        }
        
    elif model_name == 'LightGBM':
        # LGBM: Pipeline SIN Imputación + GPU
        pipeline = Pipeline([
            ('preprocessing', get_main_pipeline(imputation_method='none')),
            ('clf', LGBMClassifier(
                device='gpu', # Activar GPU
                class_weight='balanced', 
                random_state=RANDOM_STATE, verbose=-1
            ))
        ])
        
        param_dist = {
            'clf__n_estimators': [200, 500, 1000],
            'clf__learning_rate': [0.01, 0.05, 0.1],
            'clf__num_leaves': [20, 31, 50, 100], # Clave en LGBM
            'clf__max_depth': [-1, 10, 20],
            'clf__min_child_samples': [10, 20, 50],
            'clf__reg_alpha': [0, 0.1, 1, 10],
            'clf__reg_lambda': [0, 0.1, 1, 10]
        }

    else:
        print("Modelo no reconocido.")
        return

    # --- EJECUCIÓN ---
    print(f"Probando {N_ITER_SEARCH} combinaciones aleatorias...")
    
    # RandomizedSearchCV es mejor para explorar espacios grandes que GridSearchCV
    search = RandomizedSearchCV(
        pipeline, 
        param_distributions=param_dist,
        n_iter=N_ITER_SEARCH,
        scoring='f1',
        cv=cv,
        verbose=1,
        n_jobs=1, # Importante: 1 si usamos GPU interna, -1 si es CPU (SVM)
        random_state=RANDOM_STATE
    )
    
    # Ajuste para SVM (CPU) vs Árboles (GPU)
    if model_name == 'SVM':
        search.n_jobs = -1
    
    search.fit(X, y)
    
    # Mostrar resultados
    show_results(search, X, y, cv)


if __name__ == "__main__":
    try:
        print("Cargando datos...")
        df = pd.read_csv('train.csv')
        X = df.drop('Exited', axis=1)
        y = df['Exited']
        
        # Descomenta el que quieras optimizar a fondo, o ejecuta los 3 secuenciales
        optimize_model('XGBoost', X, y)
        optimize_model('LightGBM', X, y)
        # optimize_model('SVM', X, y)
        
    except FileNotFoundError:
        print("Error: train.csv no encontrado.")