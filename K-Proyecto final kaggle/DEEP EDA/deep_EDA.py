import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Configuración de visualización
plt.style.use('ggplot')
sns.set_palette("husl")

def load_data():
    """Carga simple de datos"""
    try:
        df = pd.read_csv('train.csv')
        print(f"[OK] Dataset cargado: {df.shape}")
        return df
    except FileNotFoundError:
        print("Error: train.csv no encontrado.")
        return None

def preprocess_for_correlation(df):
    """
    Prepara una copia del dataframe convirtiendo TODO a números
    para poder calcular correlaciones.
    """
    df_temp = df.copy()
    
    # 1. Eliminar identificadores que no aportan correlación real
    cols_drop = ['CustomerId', 'Surname']
    df_temp = df_temp.drop([c for c in cols_drop if c in df_temp.columns], axis=1)
    
    # 2. Relleno TEMPORAL de nulos (para no perder filas en la correlación)
    # Numéricas -> Mediana
    num_cols = df_temp.select_dtypes(include=['number']).columns
    for c in num_cols:
        df_temp[c] = df_temp[c].fillna(df_temp[c].median())
    
    # Categóricas -> Moda
    cat_cols = df_temp.select_dtypes(include=['object']).columns
    for c in cat_cols:
        df_temp[c] = df_temp[c].fillna(df_temp[c].mode()[0])

    # 3. Transformación de Categóricas a Numéricas
    
    # GENDER: Binario (Female=1 suele correlacionar más con churn en estos datasets, probemos)
    if 'Gender' in df_temp.columns:
        df_temp['Gender_Female'] = df_temp['Gender'].map({'Female': 1, 'Male': 0})
        df_temp = df_temp.drop('Gender', axis=1)
        print("-> Gender transformado a 0 (Male) / 1 (Female)")

    # GEOGRAPHY: One-Hot Encoding (Para ver correlación por país)
    if 'Geography' in df_temp.columns:
        geo_dummies = pd.get_dummies(df_temp['Geography'], prefix='Geo').astype(int)
        df_temp = pd.concat([df_temp, geo_dummies], axis=1)
        df_temp = df_temp.drop('Geography', axis=1)
        print("-> Geography transformado en One-Hot (Geo_France, Geo_Germany, Geo_Spain)")

    return df_temp

def perform_eda_v2(df_original):
    print("\n--- INICIO EDA 2.0: ANÁLISIS DE CORRELACIONES PROFUNDAS ---")
    
    # Preprocesamos para tener todo numérico
    df_corr = preprocess_for_correlation(df_original)
    
    # 1. MATRIZ DE CORRELACIÓN GENERAL
    plt.figure(figsize=(16, 12))
    # Usamos correlación de Spearman porque captura relaciones no lineales mejor que Pearson
    corr_matrix = df_corr.corr(method='pearson') 
    
    # Máscara para ver solo la mitad inferior (más limpio)
    mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
    
    sns.heatmap(corr_matrix, mask=mask, annot=True, fmt=".2f", cmap='coolwarm', vmin=-0.5, vmax=0.5, center=0)
    plt.title("Matriz de Correlación Global (Pearson)")
    plt.show()

    # 2. ZOOM: ¿QUÉ CORRELACIONA CON 'EXITED'?
    # Sacamos la correlación específica con la variable objetivo
    target_corr = df_corr.corrwith(df_corr['Exited']).sort_values(ascending=False)
    
    # Quitamos la propia 'Exited'
    target_corr = target_corr.drop('Exited')
    
    plt.figure(figsize=(10, 8))
    # Colores: Rojo positivo (riesgo fuga), Azul negativo (fidelidad)
    colors = ['red' if x > 0 else 'blue' for x in target_corr.values]
    target_corr.plot(kind='barh', color=colors)
    plt.title("Correlación de cada variable con la Fuga (Exited)")
    plt.xlabel("Coeficiente de Correlación")
    plt.axvline(x=0, color='black', linestyle='--')
    plt.show()
    
    # 3. ANÁLISIS CRUZADO ESPECÍFICO (Interacciones curiosas)
    print("\n--- INSIGHTS DIRECTOS ---")
    print("Top 5 Variables que AUMENTAN riesgo de fuga (Correlación Positiva):")
    print(target_corr.sort_values(ascending=False).head(5))
    
    print("\nTop 5 Variables que DISMINUYEN riesgo de fuga (Correlación Negativa):")
    print(target_corr.sort_values(ascending=True).head(5))
    
    # 4. DEEP DIVE: AGE vs NUM OF PRODUCTS (Un clásico)
    # A veces los mayores tienen más productos, o al revés.
    if 'Age' in df_corr.columns and 'NumOfProducts' in df_corr.columns:
        plt.figure(figsize=(8, 6))
        sns.boxplot(x='NumOfProducts', y='Age', data=df_original, palette='viridis')
        plt.title("Relación Edad vs Número de Productos")
        plt.show()

def deep_dive_specific_relations(df):
    print("\n--- DEEP DIVE: RELACIONES ESPECÍFICAS ---")
    sns.set(style="whitegrid")
    
    # Preparamos una copia para no alterar el original
    df_viz = df.copy()
    
    # 1. ANÁLISIS: BALANCE vs NUM DE PRODUCTOS (Relación Inversa -0.17)
    # Hipótesis: ¿La gente con muchos productos tiene poco saldo? ¿Quién se va?
    
    # Creamos la variable tentativa para ver si visualmente separa las clases
    # Sumamos epsilon 1e-6 para evitar división por cero si productos fuera 0 (no suele serlo)
    df_viz['AvgBalancePerProduct'] = df_viz['Balance'] / df_viz['NumOfProducts']
    
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    
    # Gráfico A: Balance vs NumProducts (Scatter con jitter o Boxplot)
    sns.boxplot(x='NumOfProducts', y='Balance', hue='Exited', data=df_viz, ax=axes[0], palette='Set2')
    axes[0].set_title('Distribución de Balance según Nº Productos y Fuga')
    
    # Gráfico B: Poder predictivo de la nueva variable
    sns.kdeplot(data=df_viz, x='AvgBalancePerProduct', hue='Exited', fill=True, common_norm=False, ax=axes[1], palette='husl')
    axes[1].set_title('Densidad de Nueva Variable: Balance / NumProducts')
    axes[1].set_xlim(-1000, 250000) # Limitar visualización si hay outliers extremos
    
    plt.tight_layout()
    plt.show()
    
    print("Insight 1: Observa si las curvas de densidad (derecha) están separadas.")
    print("Si se solapan totalmente, la variable no aporta mucho. Si se separan, es ORO.")

    # 2. ANÁLISIS: BALANCE + GEOGRAFÍA vs EXITED
    # Hipótesis: Alemania tiene correlación 0.36 con Balance. ¿Se van los ricos alemanes?
    
    plt.figure(figsize=(12, 6))
    # Violin plot permite ver la distribución (gordura) y los cuartiles
    sns.violinplot(x='Geography', y='Balance', hue='Exited', data=df_viz, split=True, inner="quart", palette='muted')
    plt.title('Interacción Geografía - Balance - Fuga')
    plt.show()
    
    print("Insight 2: Fíjate en Alemania (Centro).")
    print("¿La parte naranja (Exited=1) tiene la barriga más arriba (más dinero) que la azul?")
    print("Fíjate en el efecto de Balance=0 en Francia y España (base ancha del violín).")

if __name__ == "__main__":
    # Carga rápida si se ejecuta solo
    try:
        train_df = pd.read_csv('train.csv')
        deep_dive_specific_relations(train_df)
    except FileNotFoundError:
        print("Carga el dataset primero.")

if __name__ == "__main__":
    train_df = load_data()
    if train_df is not None:
        perform_eda_v2(train_df)
        deep_dive_specific_relations(train_df)