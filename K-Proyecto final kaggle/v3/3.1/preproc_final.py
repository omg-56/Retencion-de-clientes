import pandas as pd
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, FunctionTransformer
from sklearn.cluster import KMeans

# ==========================================
# CLASE DE INGENIERÍA FINAL (V4 - FIX NUMPY)
# ==========================================
class FinalFeatureEngineering(BaseEstimator, TransformerMixin):
    def __init__(self, n_clusters=5, random_state=42):
        self.n_clusters = n_clusters
        self.random_state = random_state
        self.kmeans = None
        self.imputer_kmeans = None
        self.scaler_kmeans = None
        # Diccionarios para Target Encoding (Risk Mapping)
        self.geo_risk_map = {}
        self.gender_risk_map = {}
        self.global_churn_mean = 0.2037 # Valor por defecto
        
    def fit(self, X, y=None):
        # --- 1. ENTRENAMIENTO K-MEANS ---
        cols_cluster = [c for c in ['Age', 'Balance', 'EstimatedSalary', 'CreditScore', 'NumOfProducts'] if c in X.columns]
        
        if cols_cluster:
            X_cluster = X[cols_cluster].copy()
            self.imputer_kmeans = SimpleImputer(strategy='mean')
            self.scaler_kmeans = StandardScaler()
            
            X_prep = self.imputer_kmeans.fit_transform(X_cluster)
            X_prep = self.scaler_kmeans.fit_transform(X_prep)
            
            self.kmeans = KMeans(n_clusters=self.n_clusters, random_state=self.random_state, n_init=10)
            self.kmeans.fit(X_prep)

        # --- 2. APRENDIZAJE TARGET ENCODING ---
        if y is not None:
            # FIX: Aseguramos que y sea tratado correctamente sea Series o Array
            y_array = np.array(y)
            self.global_churn_mean = np.mean(y_array)
            
            temp_df = X.copy()
            temp_df['target'] = y_array # Asignación directa segura
            
            if 'Geography' in temp_df.columns:
                self.geo_risk_map = temp_df.groupby('Geography')['target'].mean().to_dict()
            
            if 'Gender' in temp_df.columns:
                self.gender_risk_map = temp_df.groupby('Gender')['target'].mean().to_dict()
                
        return self

    def transform(self, X):
        X_copy = X.copy()
        
        # --- A. VARIABLES INTERACCIÓN ---
        
        if 'CreditScore' in X_copy.columns and 'Age' in X_copy.columns:
            X_copy['CreditAgeRatio'] = X_copy['CreditScore'] / (X_copy['Age'] + 0.01)

        if 'Tenure' in X_copy.columns and 'Age' in X_copy.columns:
            X_copy['TenureAgeRatio'] = X_copy['Tenure'] / (X_copy['Age'] + 0.01)
            
        if 'Balance' in X_copy.columns and 'NumOfProducts' in X_copy.columns:
            X_copy['AvgBalancePerProduct'] = X_copy['Balance'] / X_copy['NumOfProducts']
            
        if 'Age' in X_copy.columns and 'Balance' in X_copy.columns:
            X_copy['WealthAccumulation'] = X_copy['Age'] * X_copy['Balance']

        if 'IsActiveMember' in X_copy.columns and 'NumOfProducts' in X_copy.columns:
            X_copy['ActivityIntensity'] = X_copy['IsActiveMember'] / X_copy['NumOfProducts']

        if 'Balance' in X_copy.columns:
            X_copy['IsBalanceZero'] = (X_copy['Balance'].fillna(-1) == 0).astype(int)

        # --- B. CLUSTERING ---
        if self.kmeans is not None:
            cols_cluster = [c for c in ['Age', 'Balance', 'EstimatedSalary', 'CreditScore', 'NumOfProducts'] if c in X_copy.columns]
            X_c = X_copy[cols_cluster].copy()
            X_c = self.imputer_kmeans.transform(X_c)
            X_c = self.scaler_kmeans.transform(X_c)
            
            clusters = self.kmeans.predict(X_c)
            X_copy['ClusterGroup'] = clusters

        # --- C. TARGET ENCODING ---
        if 'Geography' in X_copy.columns:
            X_copy['Geo_Risk'] = X_copy['Geography'].map(self.geo_risk_map).fillna(self.global_churn_mean)
            
        if 'Gender' in X_copy.columns:
            X_copy['Gender_Risk'] = X_copy['Gender'].map(self.gender_risk_map).fillna(self.global_churn_mean)

        # --- D. LIMPIEZA FINAL ---
        cols_to_drop = ['CustomerId', 'Surname', 'Geography', 'Gender']
        cols_to_drop = [c for c in cols_to_drop if c in X_copy.columns]
        X_copy = X_copy.drop(columns=cols_to_drop)
        
        return X_copy

# ==========================================
# 2. CONSTRUCTOR DEL PIPELINE FINAL
# ==========================================
def get_final_pipeline():
    pipeline = Pipeline(steps=[
        ('feature_eng', FinalFeatureEngineering(n_clusters=5)),
        ('pass', FunctionTransformer(lambda x: x)) 
    ])
    
    return pipeline