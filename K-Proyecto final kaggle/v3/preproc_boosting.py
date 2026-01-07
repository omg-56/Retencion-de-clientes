# archivo: preproc_boosting.py
import pandas as pd
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.cluster import KMeans

# ==========================================
# 1. INGENIERÍA DE CARACTERÍSTICAS (BOOSTING + CLUSTERING)
# ==========================================
class BoostingFeatureEngineering(BaseEstimator, TransformerMixin):
    def __init__(self, n_clusters=5, random_state=42):
        self.n_clusters = n_clusters
        self.random_state = random_state
        self.kmeans = None
        self.imputer_kmeans = None
        self.scaler_kmeans = None

    def fit(self, X, y=None):
        # --- ENTRENAMIENTO K-MEANS INTERNO ---
        # Seleccionamos solo numéricas para clusterizar
        cols_cluster = [c for c in ['Age', 'Balance', 'EstimatedSalary', 'CreditScore', 'NumOfProducts'] if c in X.columns]
        
        if cols_cluster:
            X_cluster = X[cols_cluster].copy()
            
            # 1. Pipeline interno temporal (Imputar -> Escalar) solo para que K-Means funcione
            self.imputer_kmeans = SimpleImputer(strategy='mean')
            self.scaler_kmeans = StandardScaler()
            
            X_prep = self.imputer_kmeans.fit_transform(X_cluster)
            X_prep = self.scaler_kmeans.fit_transform(X_prep)
            
            # 2. Entrenar K-Means
            self.kmeans = KMeans(n_clusters=self.n_clusters, random_state=self.random_state, n_init=10)
            self.kmeans.fit(X_prep)
            
        return self

    def transform(self, X):
        X_copy = X.copy()
        
        # --- VARIABLES MATEMÁTICAS ---
        if 'Balance' in X_copy.columns:
            temp_balance = X_copy['Balance'].fillna(-1)
            X_copy['IsBalanceZero'] = (temp_balance == 0).astype(int)

        if 'Balance' in X_copy.columns and 'NumOfProducts' in X_copy.columns:
            X_copy['AvgBalancePerProduct'] = X_copy['Balance'] / X_copy['NumOfProducts']

        if 'Age' in X_copy.columns and 'Balance' in X_copy.columns:
            X_copy['WealthAccumulation'] = X_copy['Age'] * X_copy['Balance']

        if 'IsActiveMember' in X_copy.columns and 'NumOfProducts' in X_copy.columns:
            X_copy['ActivityIntensity'] = X_copy['IsActiveMember'] / X_copy['NumOfProducts']

        # --- CLUSTERING (Nueva Feature) ---
        if self.kmeans is not None:
            cols_cluster = [c for c in ['Age', 'Balance', 'EstimatedSalary', 'CreditScore', 'NumOfProducts'] if c in X_copy.columns]
            # Preprocesar igual que en fit
            X_c = X_copy[cols_cluster].copy()
            X_c = self.imputer_kmeans.transform(X_c)
            X_c = self.scaler_kmeans.transform(X_c)
            
            # Predecir cluster
            clusters = self.kmeans.predict(X_c)
            X_copy['ClusterGroup'] = clusters.astype(str) # Convertir a categórica para OneHot posterior

        # --- LIMPIEZA ---
        cols_to_drop = ['CustomerId', 'Surname']
        cols_to_drop = [c for c in cols_to_drop if c in X_copy.columns]
        X_copy = X_copy.drop(columns=cols_to_drop)
        
        return X_copy

# ==========================================
# 2. CONSTRUCTOR DEL PIPELINE
# ==========================================
def get_boosting_pipeline():
    
    # Numéricas (Pasan crudas)
    NUM_COLS = [
        'CreditScore', 'Age', 'Tenure', 'Balance', 'EstimatedSalary', 'NumOfProducts',
        'AvgBalancePerProduct', 'WealthAccumulation', 'ActivityIntensity'
    ]
    
    # Categóricas (Incluyendo el nuevo ClusterGroup) -> OneHot
    CAT_COLS = ['Geography', 'Gender', 'ClusterGroup']
    
    # Binarias
    BIN_COLS = ['HasCrCard', 'IsActiveMember', 'IsBalanceZero']

    # --- TRANSFORMADORES ---
    numeric_transformer = 'passthrough'

    categorical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('encoder', OneHotEncoder(drop='first', handle_unknown='ignore', sparse_output=False))
    ])

    binary_transformer = SimpleImputer(strategy='most_frequent')

    # --- ENSAMBLADO ---
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, NUM_COLS),
            ('cat', categorical_transformer, CAT_COLS),
            ('bin', binary_transformer, BIN_COLS)
        ],
        verbose_feature_names_out=False
    )

    # --- PIPELINE FINAL ---
    full_pipeline = Pipeline(steps=[
        ('feature_eng', BoostingFeatureEngineering(n_clusters=5)), # Clusters activos
        ('preprocessor', preprocessor)
    ])
    
    return full_pipeline