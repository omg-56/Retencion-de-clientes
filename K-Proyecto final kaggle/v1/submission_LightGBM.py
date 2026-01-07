import pandas as pd
import numpy as np
from sklearn.pipeline import Pipeline
from lightgbm import LGBMClassifier

# Importamos tu pipeline tal cual lo definimos en preproc.py
from preproc import get_main_pipeline

# --- PARÁMETROS DEL GANADOR (Fase 5 - LightGBM) ---
# F1 Optimizado: 0.6067
BEST_PARAMS = {
    'reg_lambda': 1.0,
    'reg_alpha': 0.0,
    'num_leaves': 20,
    'n_estimators': 1000,
    'min_child_samples': 10,
    'max_depth': -1,
    'learning_rate': 0.01,
    'class_weight': 'balanced',
    'random_state': 42,
    'n_jobs': 1,       # Usamos 1 job por proceso
    'verbose': -1,
    # Configuración GPU (Si da error, cambia 'device' a 'cpu')
    'device': 'gpu', 
    'gpu_platform_id': 0,
    'gpu_device_id': 0
}

# Umbral óptimo calculado en la fase de validación
OPTIMAL_THRESHOLD = 0.595

def generate_submission():
    print("--- GENERANDO ARCHIVO DE ENTREGA (SUBMISSION) ---")
    
    # 1. Cargar datos
    print("1. Cargando datasets...")
    try:
        train_df = pd.read_csv('train.csv')
        test_df = pd.read_csv('test.csv')
    except FileNotFoundError:
        print("Error: No se encuentran los archivos .csv")
        return

    # Guardamos los IDs para el archivo final
    submission_ids = test_df['CustomerId']
    
    # Preparamos X e y
    X_train = train_df.drop('Exited', axis=1)
    y_train = train_df['Exited']
    X_test = test_df # El test set no tiene la columna 'Exited'
    
    # 2. Construir Pipeline
    # Importante: imputation_method='none' fue la estrategia ganadora para LightGBM
    print("2. Construyendo Pipeline (LightGBM + No Imputation)...")
    model = Pipeline([
        ('preprocessing', get_main_pipeline(imputation_method='none')),
        ('clf', LGBMClassifier(**BEST_PARAMS))
    ])
    
    # 3. Entrenar con TODO el set de datos (8000 filas)
    # Al subir a producción/kaggle, no hacemos split, usamos todos los datos disponibles
    print(f"3. Entrenando modelo con {len(X_train)} muestras...")
    model.fit(X_train, y_train)
    
    # 4. Predecir Probabilidades
    print("4. Generando predicciones sobre el Test Set...")
    # predict_proba devuelve [prob_clase_0, prob_clase_1], cogemos la columna 1
    y_proba = model.predict_proba(X_test)[:, 1]
    
    # 5. Aplicar Umbral Personalizado
    # Si la prob > 0.595 es un 1 (Abandona), sino 0 (Se queda)
    y_pred = (y_proba >= OPTIMAL_THRESHOLD).astype(int)
    
    # 6. Generar DataFrame Final
    submission = pd.DataFrame({
        'CustomerId': submission_ids,
        'Exited': y_pred
    })
    
    # 7. Guardar a CSV
    filename = 'submission.csv'
    submission.to_csv(filename, index=False)
    
    print("\n" + "="*30)
    print(f"[OK] Archivo generado exitosamente: {filename}")
    print("="*30)
    print(f"Dimensiones: {submission.shape}")
    print("\nDistribución de predicciones (Sanity Check):")
    distribucion = submission['Exited'].value_counts(normalize=True) * 100
    print(f"Se quedan (0): {distribucion.get(0, 0):.2f}%")
    print(f"Se van    (1): {distribucion.get(1, 0):.2f}%")
    
    if distribucion.get(1, 0) < 10 or distribucion.get(1, 0) > 40:
        print("\n ALERTA: La proporción de fugas predicha parece inusual (muy baja o muy alta).")
        print("Revisa si el umbral (0.595) es demasiado estricto.")

if __name__ == "__main__":
    generate_submission()