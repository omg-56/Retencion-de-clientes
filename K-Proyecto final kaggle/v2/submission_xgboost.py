import pandas as pd
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier
from preproc_v2 import get_main_pipeline

# --- PARÁMETROS GANADORES XGBOOST ---
XGB_PARAMS = {
    'subsample': 0.8,
    'reg_lambda': 0.01,
    'reg_alpha': 0.01,
    'n_estimators': 500,
    'max_depth': 7,
    'learning_rate': 0.01,
    'gamma': 0,
    'colsample_bytree': 0.6,
    # Configuración base
    'eval_metric': 'logloss',
    'scale_pos_weight': 4,
    'random_state': 42,
    # GPU (Opcional para inferencia, puedes quitarlo si da error)
    'tree_method': 'hist',
    'device': 'cuda'
}

UMBRAL_XGB = 0.596

def generate_xgb_submission():
    print("--- GENERANDO SUBMISSION: XGBOOST ---")
    
    # 1. Carga
    train_df = pd.read_csv('train.csv')
    test_df = pd.read_csv('test.csv')
    ids = test_df['CustomerId']
    
    X_train = train_df.drop('Exited', axis=1)
    y_train = train_df['Exited']
    X_test = test_df
    
    # 2. Pipeline (Sin imputación, nativo)
    model = Pipeline([
        ('preprocessing', get_main_pipeline(imputation_method='none')),
        ('clf', XGBClassifier(**XGB_PARAMS))
    ])
    
    # 3. Entrenamiento Total
    print(f"Entrenando XGBoost con {len(X_train)} filas...")
    model.fit(X_train, y_train)
    
    # 4. Predicción
    print("Prediciendo...")
    y_proba = model.predict_proba(X_test)[:, 1]
    
    # 5. Aplicar Umbral Optimizado
    y_pred = (y_proba >= UMBRAL_XGB).astype(int)
    
    # 6. Guardar
    filename = 'submission_xgboost.csv'
    pd.DataFrame({'CustomerId': ids, 'Exited': y_pred}).to_csv(filename, index=False)
    print(f"[OK] Guardado: {filename}")

if __name__ == "__main__":
    generate_xgb_submission()