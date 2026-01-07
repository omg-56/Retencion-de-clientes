import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.impute import SimpleImputer

# Configuración estética
sns.set(style="whitegrid")
plt.rcParams['figure.figsize'] = (12, 6)

def engineer_features_for_eda(df):
    """
    Replica la lógica de Feature Engineering de tu pipeline
    para poder visualizarla antes de entrenar.
    """
    df_eng = df.copy()
    
    # 1. Ratios Matemáticos
    df_eng['BalanceSalaryRatio'] = df_eng['Balance'] / (df_eng['EstimatedSalary'] + 1)
    df_eng['TenureAgeRatio'] = df_eng['Tenure'] / df_eng['Age']
    df_eng['CreditAgeRatio'] = df_eng['CreditScore'] / df_eng['Age']
    
    # 2. Clustering (K-Means = 5)
    # Necesitamos imputar y escalar solo para el K-Means
    cols_cluster = ['Age', 'Balance', 'EstimatedSalary', 'CreditScore', 'NumOfProducts']
    
    # Imputación rápida para EDA
    temp_df = df_eng[cols_cluster].fillna(df_eng[cols_cluster].mean())
    scaler = StandardScaler()
    scaled_data = scaler.fit_transform(temp_df)
    
    kmeans = KMeans(n_clusters=5, random_state=42, n_init=10)
    df_eng['ClusterGroup'] = kmeans.fit_predict(scaled_data)
    
    return df_eng

def perform_eda_v3():
    print("--- EDA V3: AUDITORÍA DE FEATURE ENGINEERING ---")
    
    try:
        train_df = pd.read_csv('train.csv')
    except:
        print("Error: Carga los datos.")
        return

    # Generamos las features manualmente para verlas
    df_eng = engineer_features_for_eda(train_df)
    
    # ---------------------------------------------------------
    # 1. ANÁLISIS DE CLUSTERS (¿Sirven para algo?)
    # ---------------------------------------------------------
    print("\n1. Analizando calidad del Clustering (K=5)...")
    
    # Calculamos la tasa de fuga por cluster
    cluster_churn = df_eng.groupby('ClusterGroup')['Exited'].mean().reset_index()
    
    plt.figure(figsize=(10, 5))
    ax = sns.barplot(x='ClusterGroup', y='Exited', data=cluster_churn, palette='viridis')
    plt.axhline(y=df_eng['Exited'].mean(), color='r', linestyle='--', label='Media Global (20%)')
    plt.title("Tasa de Fuga por Cluster (¿Discriminan bien?)")
    plt.legend()
    plt.show()
    
    print("INSIGHT: Buscamos barras muy altas (>40%) o muy bajas (<5%).")
    print("Si todas las barras están cerca de la línea roja, el clustering NO aporta valor.")

    # ---------------------------------------------------------
    # 2. NUEVA VARIABLE: CreditScore / Age (Madurez Crediticia)
    # ---------------------------------------------------------
    print("\n2. Analizando CreditScore / Age...")
    
    plt.figure(figsize=(10, 5))
    sns.kdeplot(data=df_eng, x='CreditAgeRatio', hue='Exited', fill=True, common_norm=False, palette='crest')
    plt.title("Densidad de CreditScore / Age")
    plt.xlim(0, 40) # Ajuste visual
    plt.show()

    # ---------------------------------------------------------
    # 3. INTERACCIÓN TENURE vs AGE (Fidelidad relativa)
    # ---------------------------------------------------------
    # ¿Un cliente joven con mucho tenure es más fiel que uno mayor con poco tenure?
    plt.figure(figsize=(10, 5))
    sns.boxplot(x='Exited', y='TenureAgeRatio', data=df_eng, palette='Set2')
    plt.title("Ratio Tenure / Age vs Fuga")
    plt.show()
    
    # ---------------------------------------------------------
    # 4. CORRELACIÓN DE LAS NUEVAS VARIABLES
    # ---------------------------------------------------------
    new_cols = ['BalanceSalaryRatio', 'TenureAgeRatio', 'CreditAgeRatio', 'Exited']
    corr = df_eng[new_cols].corr()
    
    plt.figure(figsize=(6, 5))
    sns.heatmap(corr, annot=True, cmap='coolwarm', vmin=-1, vmax=1)
    plt.title("Correlación de Nuevas Variables Candidatas")
    plt.show()

if __name__ == "__main__":
    perform_eda_v3()