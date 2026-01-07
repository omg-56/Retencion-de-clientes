# archivo: optimization.py
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, cross_val_predict
from sklearn.metrics import f1_score, precision_recall_curve
from sklearn.pipeline import Pipeline

# Modelos
from sklearn.svm import SVC
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

# Nuestro Pipeline modular
from preproc import get_main_pipeline

def optimize_threshold(y_true, y_proba):
    """
    Encuentra el umbral de probabilidad que maximiza el F1-Score.
    """
    precisions, recalls, thresholds = precision_recall_curve(y_true, y_proba)
    f1_scores = 2 * (precisions * recalls) / (precisions + recalls)
    # Puede haber NaNs si precision+recall=0
    f1_scores = np.nan_to_num(f1_scores)
    
    best_idx = np.argmax(f1_scores)
    best_threshold = thresholds[best_idx]
    best_f1 = f1_scores[best_idx]
    
    return best_threshold, best_f1

def run_optimization(X, y):
    print("\n--- INICIO DE FASE 5: OPTIMIZACIÓN DE HIPERPARÁMETROS ---")
    
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    
    # --- CONFIGURACIÓN DE LOS CANDIDATOS ---
    
    # 1. SVM (Requiere Imputación)
    svm_pipeline = Pipeline([
        ('preprocessing', get_main_pipeline(imputation_method='iterative')),
        ('clf', SVC(class_weight='balanced', probability=True, random_state=42))
    ])
    
    svm_param_dist = {
        'clf__C': [0.1, 1, 10, 100],
        'clf__gamma': ['scale', 0.1, 0.01, 0.001],
        'clf__kernel': ['rbf']
    }

    # 2. LightGBM (Sin Imputación)
    lgbm_pipeline = Pipeline([
        ('preprocessing', get_main_pipeline(imputation_method='none')),
        ('clf', LGBMClassifier(class_weight='balanced', random_state=42, verbose=-1))
    ])
    
    lgbm_param_dist = {
        'clf__n_estimators': [100, 200, 500],
        'clf__learning_rate': [0.01, 0.05, 0.1],
        'clf__num_leaves': [20, 31, 50, 80],
        'clf__max_depth': [-1, 10, 20],
        'clf__subsample': [0.8, 1.0]
    }

    # 3. XGBoost (Sin Imputación)
    xgb_pipeline = Pipeline([
        ('preprocessing', get_main_pipeline(imputation_method='none')),
        ('clf', XGBClassifier(eval_metric='logloss', scale_pos_weight=4, random_state=42))
    ])
    
    xgb_param_dist = {
        'clf__n_estimators': [100, 200, 500],
        'clf__learning_rate': [0.01, 0.1, 0.2],
        'clf__max_depth': [3, 5, 7, 10],
        'clf__colsample_bytree': [0.7, 1.0]
    }

    models_to_optimize = [
        ("SVM", svm_pipeline, svm_param_dist),
        ("LightGBM", lgbm_pipeline, lgbm_param_dist),
        ("XGBoost", xgb_pipeline, xgb_param_dist)
    ]

    best_models_info = {}

    for name, pipeline, params in models_to_optimize:
        print(f"\n🔍 Optimizando {name}...")
        
        # RandomizedSearchCV
        search = RandomizedSearchCV(
            pipeline, 
            param_distributions=params, 
            n_iter=15,          # Número de combinaciones a probar
            scoring='f1',       # Maximizamos F1 directamente
            cv=cv, 
            n_jobs=-1, 
            random_state=42,
            verbose=1
        )
        
        search.fit(X, y)
        
        print(f"   Mejores Parámetros: {search.best_params_}")
        print(f"   F1-Score (Threshold 0.5): {search.best_score_:.4f}")
        
        # --- TUNING DE UMBRAL (THRESHOLD) ---
        # Usamos el mejor modelo encontrado para predecir probabilidades via CV
        best_model = search.best_estimator_
        
        # Obtenemos probabilidades "out-of-fold" para no sesgarnos
        y_proba_cv = cross_val_predict(best_model, X, y, cv=cv, method='predict_proba')[:, 1]
        
        best_thresh, optim_f1 = optimize_threshold(y, y_proba_cv)
        
        print(f"   🚀 F1-Score Optimizado (Threshold {best_thresh:.2f}): {optim_f1:.4f}")
        
        best_models_info[name] = {
            'model': best_model,
            'params': search.best_params_,
            'base_f1': search.best_score_,
            'optim_f1': optim_f1,
            'best_threshold': best_thresh
        }

    # --- RESUMEN FINAL ---
    print("\n--- RESUMEN DE GANADORES ---")
    sorted_models = sorted(best_models_info.items(), key=lambda x: x[1]['optim_f1'], reverse=True)
    
    for name, info in sorted_models:
        print(f"Modelo: {name}")
        print(f"  > F1 Base (0.5): {info['base_f1']:.4f}")
        print(f"  > F1 Optimizado: {info['optim_f1']:.4f} (Umbral: {info['best_threshold']:.2f})")
        print("-" * 30)

    # Devolvemos el mejor objeto de información
    winner_name = sorted_models[0][0]
    return winner_name, best_models_info[winner_name]

if __name__ == "__main__":
    try:
        df = pd.read_csv('train.csv')
        X = df.drop('Exited', axis=1)
        y = df['Exited']
        run_optimization(X, y)
    except FileNotFoundError:
        print("Error: train.csv no encontrado.")