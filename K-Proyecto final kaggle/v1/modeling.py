# archivo: modeling.py
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Modelos
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

# Validación
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.pipeline import Pipeline

# Importamos nuestros pipelines modulares
from preproc import get_main_pipeline

def evaluate_scenario(X, y, pipeline_strategy, models, scenario_name):
    """
    Ejecuta la evaluación para un escenario específico (Datos + Estrategia Pipeline)
    """
    print(f"\n>>> EJECUTANDO ESCENARIO: {scenario_name}")
    print(f"    Tamaño del dataset: {X.shape}")
    
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    results = []
    names = []
    
    # Obtenemos el pipeline base según la estrategia
    # strategy puede ser 'iterative', 'constant', 'none', 'simple'
    preproc = get_main_pipeline(imputation_method=pipeline_strategy)
    
    for name, model in models:
        # Pipeline completo: Preproc + Modelo
        full_model = Pipeline([
            ('preprocessing', preproc),
            ('classifier', model)
        ])
        
        # Scoring
        try:
            scores = cross_val_score(full_model, X, y, cv=cv, scoring='f1', n_jobs=-1)
            mean_score = np.mean(scores)
            std_score = np.std(scores)
            results.append(scores)
            names.append(name)
            print(f"   [{name}] F1: {mean_score:.4f} (+/- {std_score:.4f})")
        except Exception as e:
            print(f"   [{name}] Error: {e}")
            
    return names, results

def run_model_comparison(original_X, original_y):
    print("\n--- INICIO DE FASE 4: COMPARATIVA MULTI-ESCENARIO ---")
    
    all_results = {} # Para guardar medias y comparar al final
    
    # DEFINICIÓN DE MODELOS
    # Grupo A: Modelos Universales (Funcionan con todo escalado)
    models_universal = [
        ('LogReg', LogisticRegression(class_weight='balanced', max_iter=1000, random_state=42)),
        ('SVM', SVC(class_weight='balanced', random_state=42)), # RBF por defecto
        ('RF', RandomForestClassifier(class_weight='balanced', random_state=42)),
        ('XGB', XGBClassifier(eval_metric='logloss', scale_pos_weight=4, random_state=42))
    ]
    
    # Grupo B: Modelos Nativos (Solo para estrategia 'none')
    models_native = [
        ('XGB_Native', XGBClassifier(eval_metric='logloss', scale_pos_weight=4, random_state=42)),
        ('LGBM_Native', LGBMClassifier(class_weight='balanced', random_state=42, verbose=-1))
    ]

    # --- EXPERIMENTO 1: IMPUTACIÓN ITERATIVA (MICE) ---
    names, results = evaluate_scenario(
        original_X, original_y, 
        pipeline_strategy='iterative', 
        models=models_universal, 
        scenario_name="1. Imputación MICE (Iterative)"
    )
    all_results['MICE'] = (names, results)

    # --- EXPERIMENTO 2: IMPUTACIÓN CONSTANTE (-1) ---
    # Marcamos los nulos con -1. Random Forest y XGB deberían manejarlo bien. 
    # SVM y LogReg sufrirán un poco más pero RobustScaler ayuda.
    names, results = evaluate_scenario(
        original_X, original_y, 
        pipeline_strategy='constant', 
        models=models_universal, 
        scenario_name="2. Imputación Constante (-1)"
    )
    all_results['Constant'] = (names, results)

    # --- EXPERIMENTO 3: ELIMINACIÓN DE FILAS (DROP NA) ---
    # Primero filtramos los datos
    cols_check = ['Balance', 'CreditScore', 'EstimatedSalary'] # Las que tienen nulos
    # Unimos temporalmente para borrar filas alineadas
    df_temp = pd.concat([original_X, original_y], axis=1)
    df_dropped = df_temp.dropna(subset=cols_check)
    
    X_dropped = df_dropped.drop('Exited', axis=1)
    y_dropped = df_dropped['Exited']
    
    # Usamos 'simple' porque ya no quedan nulos, solo necesitamos escalar
    names, results = evaluate_scenario(
        X_dropped, y_dropped, 
        pipeline_strategy='simple', 
        models=models_universal, 
        scenario_name="3. Eliminación de Filas (Drop NA)"
    )
    all_results['DropNA'] = (names, results)

    # --- EXPERIMENTO 4: NATIVO (SIN IMPUTAR) ---
    names, results = evaluate_scenario(
        original_X, original_y, 
        pipeline_strategy='none', 
        models=models_native, 
        scenario_name="4. Manejo Nativo (Solo Boosting)"
    )
    all_results['Native'] = (names, results)

    # --- GRÁFICA COMPARATIVA FINAL ---
    print("\nGenerando comparativa visual...")
    
    # Aplanamos los resultados para el boxplot
    final_data = []
    final_labels = []
    
    for scenario, (names, results_list) in all_results.items():
        for name, res in zip(names, results_list):
            label = f"{name} ({scenario})"
            final_labels.append(label)
            final_data.append(res)
    
    plt.figure(figsize=(14, 8))
    plt.boxplot(final_data, labels=final_labels, showmeans=True)
    plt.title('Comparativa Global de Estrategias e Hiperparámetros')
    plt.ylabel('F1-Score')
    plt.xticks(rotation=90)
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    plt.tight_layout()
    plt.show()

    # Identificar ganador
    means = [np.mean(r) for r in final_data]
    best_idx = np.argmax(means)
    print(f"\n🏆 GANADOR GLOBAL: {final_labels[best_idx]} con F1: {means[best_idx]:.4f}")
    
    return final_labels[best_idx]

if __name__ == "__main__":
    try:
        df = pd.read_csv('train.csv')
        X = df.drop('Exited', axis=1)
        y = df['Exited']
        run_model_comparison(X, y)
    except Exception as e:
        print(f"Error: {e}")