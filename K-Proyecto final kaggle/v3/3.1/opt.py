import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Validación y Métricas
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, cross_val_predict
from sklearn.metrics import f1_score, precision_recall_curve
from sklearn.pipeline import Pipeline

# Modelo
from lightgbm import LGBMClassifier

# IMPORTANTE: Usamos el Pipeline V4 (Target Encoding + Clusters + Ratios)
from preproc_final import get_final_pipeline

# --- CONFIGURACIÓN GLOBAL ---
N_ITER_SEARCH = 25      # 25 intentos para explorar bien el espacio
CV_FOLDS = 5            # Validación robusta
RANDOM_STATE = 42

def get_best_threshold(model, X, y, cv):
    """
    Calcula el umbral óptimo usando validación cruzada.
    """
    # Predicción de probabilidades (n_jobs=1 para GPU)
    y_proba = cross_val_predict(model, X, y, cv=cv, method='predict_proba', n_jobs=1)[:, 1]
    
    precisions, recalls, thresholds = precision_recall_curve(y, y_proba)
    numerator = 2 * (precisions * recalls)
    denominator = (precisions + recalls)
    f1_scores = np.divide(numerator, denominator, out=np.zeros_like(numerator), where=denominator!=0)
    
    best_idx = np.argmax(f1_scores)
    return thresholds[best_idx], f1_scores[best_idx]

def show_results(search_results, X, y, cv):
    print("\n📊 ANÁLISIS DE RESULTADOS TOP 10 (LightGBM + Pipeline Final)")
    
    results_df = pd.DataFrame(search_results.cv_results_)
    cols = ['rank_test_score', 'mean_test_score', 'std_test_score']
    param_cols = [c for c in results_df.columns if 'param_' in c]
    cols += param_cols
    
    top_results = results_df[cols].sort_values('rank_test_score').head(10)
    # Limpiamos nombres para leer mejor
    top_results.columns = [c.replace('param_clf__', '') for c in top_results.columns]
    
    print(top_results.to_string(index=False))
    
    best_model = search_results.best_estimator_
    print(f"\n🏆 MEJOR F1 BASE (Umbral 0.5): {search_results.best_score_:.4f}")
    print("Mejores Parámetros:", search_results.best_params_)
    
    print("\n🔧 Ajustando Umbral para el ganador...")
    best_thresh, best_f1 = get_best_threshold(best_model, X, y, cv)
    print(f"   >>> F1-Score OPTIMIZADO: {best_f1:.4f} (Umbral: {best_thresh:.3f})")
    
    return search_results.best_params_, best_thresh

def run_optimization(X, y):
    print(f"\n{'='*60}")
    print(f"🚀 OPTIMIZANDO LIGHTGBM (Pipeline Final V4)")
    print(f"{'='*60}")
    
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    
    # Pipeline V4 (Todo numérico, Target Encoding) + LightGBM GPU
    pipeline = Pipeline([
        ('preprocessing', get_final_pipeline()),
        ('clf', LGBMClassifier(
            device='gpu',
            class_weight='balanced', 
            random_state=RANDOM_STATE, 
            verbose=-1
        ))
    ])
    
    # Espacio de búsqueda ajustado para las nuevas variables
    # Al tener Target Encoding, quizás necesite un poco más de regularización
    param_dist = {
        'clf__n_estimators': [500, 1000, 2000, 3000],
        'clf__learning_rate': [0.005, 0.01, 0.02, 0.05],
        'clf__num_leaves': [20, 31, 50, 80],
        'clf__max_depth': [-1, 10, 15],
        'clf__min_child_samples': [10, 20, 50],
        'clf__reg_alpha': [0, 0.1, 1, 5],    # Regularización L1 (Importante con nuevas features)
        'clf__reg_lambda': [0, 0.1, 1, 5]    # Regularización L2
    }

    # Ejecución
    print(f"Probando {N_ITER_SEARCH} combinaciones...")
    
    search = RandomizedSearchCV(
        pipeline, 
        param_distributions=param_dist,
        n_iter=N_ITER_SEARCH,
        scoring='f1',
        cv=cv,
        verbose=1,
        n_jobs=1, # 1 para GPU
        random_state=RANDOM_STATE
    )
    
    search.fit(X, y)
    
    return show_results(search, X, y, cv)

if __name__ == "__main__":
    try:
        print("Cargando datos...")
        df = pd.read_csv('train.csv')
        X = df.drop('Exited', axis=1)
        y = df['Exited']
        
        run_optimization(X, y)

    except FileNotFoundError:
        print("Error: train.csv no encontrado.")