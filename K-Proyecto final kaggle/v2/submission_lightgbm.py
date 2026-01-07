import pandas as pd
from sklearn.pipeline import Pipeline
from lightgbm import LGBMClassifier
from preproc_v2 import get_main_pipeline

# --- PARÁMETROS GANADORES LIGHTGBM ---
LGBM_PARAMS = {
    'reg_lambda': 1.0,
    'reg_alpha': 0.0,
    'num_leaves': 20,
    'n_estimators': 1000,
    'min_child_samples': 10,
    'max_depth': -1,
    'learning_rate': 0.01,
    # Configuración base
    'class_weight': 'balanced',
    'random_state': 42,
    'verbose': -1,
    # GPU
    'device': 'gpu'
}

UMBRAL_LGBM = 0.619

def generate_lgbm_submission():
    print("--- GENERANDO SUBMISSION: LIGHTGBM ---")
    
    # 1. Carga
    train_df = pd.read_csv('train.csv')
    test_df = pd.read_csv('test.csv')
    ids = test_df['CustomerId']
    
    X_train = train_df.drop('Exited', axis=1)
    y_train = train_df['Exited']
    X_test = test_df
    
    # 2. Pipeline (Sin imputación)
    model = Pipeline([
        ('preprocessing', get_main_pipeline(imputation_method='none')),
        ('clf', LGBMClassifier(**LGBM_PARAMS))
    ])
    
    # 3. Entrenamiento Total
    print(f"Entrenando LightGBM con {len(X_train)} filas...")
    model.fit(X_train, y_train)
    
    # 4. Predicción
    print("Prediciendo...")
    y_proba = model.predict_proba(X_test)[:, 1]
    
    # 5. Aplicar Umbral Optimizado
    y_pred = (y_proba >= UMBRAL_LGBM).astype(int)
    
    # 6. Guardar
    filename = 'submission_lightgbm_v2.csv' #clusters reduced to 5
    pd.DataFrame({'CustomerId': ids, 'Exited': y_pred}).to_csv(filename, index=False)
    print(f"[OK] Guardado: {filename}")

if __name__ == "__main__":
    generate_lgbm_submission()