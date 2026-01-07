# archivo: preproc.py
import pandas as pd
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.impute import SimpleImputer
# Activamos el imputador experimental
from sklearn.experimental import enable_iterative_imputer 
from sklearn.impute import IterativeImputer
from sklearn.preprocessing import StandardScaler, RobustScaler, OneHotEncoder

# 1. Clase Personalizada para Feature Engineering
class CustomFeatureEngineering(BaseEstimator, TransformerMixin):
    def __init__(self):
        pass

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X_copy = X.copy()
        
        # 1. IsBalanceZero
        # Si es nulo, no es cero (técnicamente).
        if 'Balance' in X_copy.columns:
            # Rellenamos temporalmente con -1 solo para esta lógica booleana
            temp_balance = X_copy['Balance'].fillna(-1)
            X_copy['IsBalanceZero'] = (temp_balance == 0).astype(int)
        
        # 2. Eliminación de variables ruidosas
        cols_to_drop = ['CustomerId', 'Surname']
        cols_to_drop = [c for c in cols_to_drop if c in X_copy.columns]
        X_copy = X_copy.drop(columns=cols_to_drop)
        
        return X_copy

# 2. Función Constructora del Pipeline
def get_main_pipeline(imputation_method='iterative'):
    """
    Genera el pipeline de preprocesamiento según la estrategia elegida.
    
    Args:
        imputation_method (str): 
            - 'iterative': MICE Imputer (Modelado estadístico de nulos).
            - 'constant': Rellena nulos con -1 (Marca explícita de ausencia).
            - 'none': No imputa (Deja NaNs para XGBoost/LGBM).
            - 'simple': Media/Mediana (Para el caso de Drop Rows, o imputación básica).
    """
    
    # --- GRUPOS DE COLUMNAS ---
    NUM_COLS_CONT = ['CreditScore', 'Age', 'Tenure', 'Balance', 'EstimatedSalary']
    NUM_COLS_DISC = ['NumOfProducts'] 
    CAT_COLS = ['Geography', 'Gender']
    BIN_COLS = ['HasCrCard', 'IsActiveMember', 'IsBalanceZero']

    # --- DEFINICIÓN DE ESTRATEGIA DE IMPUTACIÓN ---
    
    if imputation_method == 'iterative':
        num_imputer = IterativeImputer(max_iter=10, random_state=42)
    elif imputation_method == 'constant':
        num_imputer = SimpleImputer(strategy='constant', fill_value=-1)
    elif imputation_method == 'simple':
        num_imputer = SimpleImputer(strategy='mean')
    else: # 'none'
        num_imputer = 'passthrough'

    # --- DEFINICIÓN DE ESCALADO ---
    # Si no imputamos (none), no podemos escalar con Sklearn standard
    scaler_cont = RobustScaler() if imputation_method != 'none' else 'passthrough'
    scaler_disc = StandardScaler() if imputation_method != 'none' else 'passthrough'

    # --- SUB-PIPELINES ---

    # 1. Numérica Continua
    if num_imputer == 'passthrough':
        numeric_cont_transformer = 'passthrough'
    else:
        numeric_cont_transformer = Pipeline(steps=[
            ('imputer', num_imputer),
            ('scaler', scaler_cont) 
        ])

    # 2. Numérica Discreta
    if num_imputer == 'passthrough':
        numeric_disc_transformer = 'passthrough'
    else:
        numeric_disc_transformer = Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='most_frequent')), # Moda suele ser mejor aquí
            ('scaler', scaler_disc)
        ])

    # 3. Categórica (Siempre necesita OneHot)
    categorical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('encoder', OneHotEncoder(drop='first', handle_unknown='ignore', sparse_output=False))
    ])

    # 4. Binaria
    binary_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='most_frequent'))
    ])

    # --- ENSAMBLADO ---
    preprocessor = ColumnTransformer(
        transformers=[
            ('num_cont', numeric_cont_transformer, NUM_COLS_CONT),
            ('num_disc', numeric_disc_transformer, NUM_COLS_DISC),
            ('cat', categorical_transformer, CAT_COLS),
            ('bin', binary_transformer, BIN_COLS)
        ],
        verbose_feature_names_out=False
    )

    full_pipeline = Pipeline(steps=[
        ('feature_eng', CustomFeatureEngineering()),
        ('preprocessor', preprocessor)
    ])
    
    return full_pipeline