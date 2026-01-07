import pandas as pd
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.impute import SimpleImputer
from sklearn.experimental import enable_iterative_imputer 
from sklearn.impute import IterativeImputer
from sklearn.preprocessing import StandardScaler, RobustScaler, OneHotEncoder
from sklearn.cluster import KMeans

# ==========================================
# CLASE DE INGENIERÍA DE CARACTERÍSTICAS AVANZADA (V2)
# ==========================================
class AdvancedFeatureEngineering(BaseEstimator, TransformerMixin):
    def __init__(self, n_clusters=10, random_state=42):
        self.n_clusters = n_clusters
        self.random_state = random_state
        self.kmeans = None
        self.scaler_kmeans = None
        self.imputer_kmeans = None
        
    def fit(self, X, y=None):
        # --- PREPARACIÓN PARA K-MEANS ---
        # Solo usamos variables numéricas disponibles
        cols_for_cluster = [c for c in ['Age', 'Balance', 'EstimatedSalary', 'CreditScore', 'NumOfProducts'] if c in X.columns]
        
        if cols_for_cluster:
            X_cluster = X[cols_for_cluster].copy()
            
            # Imputación y Escalado interno para el K-Means
            self.imputer_kmeans = SimpleImputer(strategy='mean')
            X_cluster_imputed = self.imputer_kmeans.fit_transform(X_cluster)
            
            self.scaler_kmeans = StandardScaler()
            X_cluster_scaled = self.scaler_kmeans.fit_transform(X_cluster_imputed)
            
            self.kmeans = KMeans(n_clusters=self.n_clusters, random_state=self.random_state, n_init=10)
            self.kmeans.fit(X_cluster_scaled)
            
        return self

    def transform(self, X):
        X_copy = X.copy()
        
        # 1. VARIABLE: IsBalanceZero
        if 'Balance' in X_copy.columns:
            temp_balance = X_copy['Balance'].fillna(-1) 
            X_copy['IsBalanceZero'] = (temp_balance == 0).astype(int)

        # 2. VARIABLE: BalanceSalaryRatio (Interacción)
        # Rellenamos nulos temporalmente para el cálculo matemático
        if 'Balance' in X_copy.columns and 'EstimatedSalary' in X_copy.columns:
             # Evitamos división por cero sumando un epsilon
            bal = X_copy['Balance'].fillna(X_copy['Balance'].median())
            sal = X_copy['EstimatedSalary'].fillna(X_copy['EstimatedSalary'].median())
            X_copy['BalanceSalaryRatio'] = bal / (sal + 1.0)

        # 3. VARIABLE: AgeGroup (Binning - Cortes EDA)
        if 'Age' in X_copy.columns:
            bins_age = [-np.inf, 25, 35, 45, 60, np.inf]
            labels_age = ['Young', 'Adult', 'Consolidated', 'PreSenior', 'Senior']
            X_copy['AgeGroup'] = pd.cut(X_copy['Age'], bins=bins_age, labels=labels_age).astype(str).replace('nan', 'Adult')

        # 4. VARIABLE: CreditBin (Binning - Cortes de 75)
        if 'CreditScore' in X_copy.columns:
            bins_credit = [-np.inf, 400, 475, 550, 625, 700, 775, np.inf]
            labels_credit = ['VeryLow', 'Low', 'MediumLow', 'Medium', 'MediumHigh', 'High', 'VeryHigh']
            X_copy['CreditBin'] = pd.cut(X_copy['CreditScore'], bins=bins_credit, labels=labels_credit).astype(str).replace('nan', 'Medium')
        
        # 5. VARIABLE: TenureGroup (Binning - Lógica de Negocio)
        if 'Tenure' in X_copy.columns:
            bins_tenure = [-np.inf, 2, 7, np.inf]
            labels_tenure = ['New', 'Stable', 'Loyal']
            X_copy['TenureGroup'] = pd.cut(X_copy['Tenure'], bins=bins_tenure, labels=labels_tenure).astype(str).replace('nan', 'Stable')

        # 6. VARIABLE: Cluster_ID (K-Means)
        if self.kmeans is not None:
            cols_for_cluster = [c for c in ['Age', 'Balance', 'EstimatedSalary', 'CreditScore', 'NumOfProducts'] if c in X_copy.columns]
            X_cluster = X_copy[cols_for_cluster].copy()
            X_cluster_imputed = self.imputer_kmeans.transform(X_cluster)
            X_cluster_scaled = self.scaler_kmeans.transform(X_cluster_imputed)
            
            # Predecimos cluster y lo convertimos a string (Categoría)
            clusters = self.kmeans.predict(X_cluster_scaled)
            X_copy['ClusterGroup'] = clusters.astype(str)

        # 7. LIMPIEZA FINAL
        cols_to_drop = ['CustomerId', 'Surname']
        cols_to_drop = [c for c in cols_to_drop if c in X_copy.columns]
        X_copy = X_copy.drop(columns=cols_to_drop)
        
        return X_copy

# ==========================================
# CONSTRUCTOR DEL PIPELINE V2
# ==========================================
def get_main_pipeline(imputation_method='iterative'):
    
    # --- GRUPOS DE COLUMNAS ---
    # Añadimos la nueva numérica (Ratio)
    NUM_COLS_CONT = ['CreditScore', 'Age', 'Tenure', 'Balance', 'EstimatedSalary', 'BalanceSalaryRatio']
    NUM_COLS_DISC = ['NumOfProducts'] 
    
    # Añadimos las nuevas categóricas
    CAT_COLS = ['Geography', 'Gender', 'AgeGroup', 'CreditBin', 'ClusterGroup', 'TenureGroup']
    
    BIN_COLS = ['HasCrCard', 'IsActiveMember', 'IsBalanceZero']

    # --- ESTRATEGIA DE IMPUTACIÓN ---
    if imputation_method == 'iterative':
        num_imputer = IterativeImputer(max_iter=10, random_state=42)
    elif imputation_method == 'constant':
        num_imputer = SimpleImputer(strategy='constant', fill_value=-1)
    else: # 'none'
        num_imputer = 'passthrough'

    # --- ESCALADO ---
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
            ('imputer', SimpleImputer(strategy='most_frequent')),
            ('scaler', scaler_disc)
        ])

    # 3. Categórica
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
        # Usamos 10 Clusters como pediste
        ('feature_eng', AdvancedFeatureEngineering(n_clusters=5)), 
        ('preprocessor', preprocessor)
    ])
    
    return full_pipeline