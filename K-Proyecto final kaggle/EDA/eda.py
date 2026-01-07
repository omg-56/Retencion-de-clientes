import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns


def load_and_inspect_data():
    """
    Carga los datasets y realiza una inspección inicial de estructura,
    tipos de datos, valores nulos y balance de clases.
    """
    print("--- INICIO DE FASE 1: CARGA E INSPECCIÓN ---\n")
    
    # 1. Carga de datos
    try:
        train_df = pd.read_csv('train.csv')
        test_df = pd.read_csv('test.csv')
        print(f"[OK] Datos cargados exitosamente.")
        print(f"Dimensiones Train: {train_df.shape}")
        print(f"Dimensiones Test:  {test_df.shape}\n")
    except FileNotFoundError as e:
        print(f"[ERROR] No se encuentran los archivos csv: {e}")
        return None, None

    # 2. Revisión de tipos de datos y nulos en TRAIN
    print("--- Información del Dataset de Entrenamiento ---")
    train_df.info()
    print("\n--- Recuento de valores nulos (Train) ---")
    null_counts = train_df.isnull().sum()
    print(null_counts[null_counts > 0] if null_counts.sum() > 0 else "No hay valores nulos explícitos.")

    # 3. Revisión de duplicados
    duplicates = train_df.duplicated().sum()
    print(f"\n--- Filas duplicadas: {duplicates}")
    
    # Comprobamos duplicados en IDs (que deberían ser únicos)
    id_duplicates = train_df['CustomerId'].duplicated().sum()
    print(f"--- IDs duplicados (CustomerId): {id_duplicates}")

    # 4. Análisis de la Variable Objetivo (Exited)
    print("\n--- Distribución de la Variable Objetivo (Exited) ---")
    target_counts = train_df['Exited'].value_counts()
    target_prop = train_df['Exited'].value_counts(normalize=True)
    
    print(f"Clase 0 (Se queda): {target_counts[0]} ({target_prop[0]:.2%})")
    print(f"Clase 1 (Abandona): {target_counts[1]} ({target_prop[1]:.2%})")
    
    # 5. Vista preliminar de los datos
    print("\n--- Primeras 5 filas del Train Set ---")
    print(train_df.head())
    
    # 6. Comprobación de coherencia con Test Set
    print("\n--- Coherencia de columnas Train vs Test ---")
    train_cols = set(train_df.columns)
    test_cols = set(test_df.columns)
    diff = train_cols - test_cols
    print(f"Variables en Train que no están en Test: {diff}")
    
    return train_df, test_df

def perform_eda(df):
    """
    Realiza un Análisis Exploratorio de Datos exhaustivo.
    Recibe el dataframe de entrenamiento COMPLETO (sin separar X e y aún).
    """
    print("\n--- INICIO DE FASE 2: ANÁLISIS EXPLORATORIO DE DATOS (EDA) ---")
    
    # Configuración estética
    sns.set(style="whitegrid")
    
    # 1. ANÁLISIS DE VALORES NULOS (MISSINGNESS)
    print("Generando mapa de calor de valores nulos...")
    plt.figure(figsize=(10, 6))
    sns.heatmap(df.isnull(), cbar=False, cmap='viridis')
    plt.title("Mapa de calor de Valores Nulos (Amarillo = Nulo)")
    plt.show()
    
    # Analizar si hay correlación en la falta de datos
    # (Ej: si falta CreditScore, ¿tiende a faltar Balance?)
    # Creamos un df booleano donde True=Nulo
    null_pattern = df.isnull().astype(int)
    if null_pattern.sum().sum() > 0:
        plt.figure(figsize=(8, 6))
        sns.heatmap(null_pattern.corr(), annot=True, cmap='coolwarm', vmin=-1, vmax=1)
        plt.title("Correlación entre la presencia de Valores Nulos")
        plt.show()

    # 2. ANÁLISIS DE VARIABLES NUMÉRICAS VS TARGET
    # Seleccionamos las columnas numéricas clave
    num_cols = ['CreditScore', 'Age', 'Tenure', 'Balance', 'NumOfProducts', 'EstimatedSalary']
    
    # Ajustamos el tamaño de la figura
    fig, axes = plt.subplots(3, 2, figsize=(15, 12))
    fig.suptitle('Distribución de Variables Numéricas por Estado de Fuga (Exited)')
    
    for i, col in enumerate(num_cols):
        r, c = divmod(i, 2)
        # Usamos histplot con KDE para ver la densidad
        sns.histplot(data=df, x=col, hue='Exited', multiple="stack", kde=True, ax=axes[r, c], palette="husl")
        axes[r, c].set_title(f'Distribución de {col}')
        
    plt.tight_layout()
    plt.show()

    # 3. ANÁLISIS DE VARIABLES CATEGÓRICAS VS TARGET
    cat_cols = ['Geography', 'Gender', 'HasCrCard', 'IsActiveMember']
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('Tasa de Fuga por Variable Categórica')
    
    for i, col in enumerate(cat_cols):
        r, c = divmod(i, 2)
        # Calculamos el porcentaje de fuga para cada categoría
        temp_df = df.groupby(col)['Exited'].value_counts(normalize=True).rename('percentage').mul(100).reset_index()
        # Filtramos solo los que se fueron (Exited=1) para ver el riesgo
        sns.barplot(x=col, y='percentage', hue='Exited', data=temp_df, ax=axes[r, c], palette="Set2")
        axes[r, c].set_title(f'Relación {col} vs Exited')
        axes[r, c].set_ylabel('Porcentaje (%)')
        
    plt.tight_layout()
    plt.show()

    # 4. MATRIZ DE CORRELACIÓN (Solo numéricas)
    print("Generando matriz de correlación...")
    plt.figure(figsize=(10, 8))
    # Eliminamos CustomerId y calculamos correlación
    corr_matrix = df.drop(['CustomerId', 'Surname'], axis=1).select_dtypes(include=['float64', 'int64']).corr()
    mask = np.triu(np.ones_like(corr_matrix, dtype=bool)) # Máscara para ver solo la mitad inferior
    sns.heatmap(corr_matrix, mask=mask, annot=True, fmt=".2f", cmap='coolwarm', center=0)
    plt.title("Matriz de Correlación (Variables Numéricas)")
    plt.show()
    
    # 5. DETECCIÓN DE OUTLIERS (Boxplots)
    plt.figure(figsize=(15, 6))
    sns.boxplot(data=df[num_cols])
    plt.title("Detección de Outliers (Boxplot)")
    plt.xticks(rotation=45)
    plt.show()

"""
Zoom a Outliers: Ver Age y NumOfProducts sin la distorsión del salario.
Hipótesis de Nulos: ¿La gente con valores nulos se va más que la que tiene datos completos?
Hipótesis Alemana: ¿El balance en Alemania es distinto?
"""
def deep_dive_analysis(df):
    print("\n--- SUB-FASE 2.1: ZOOM A OUTLIERS E HIPÓTESIS ---")
    sns.set(style="whitegrid")

    # 1. ZOOM A OUTLIERS (Variables de escala pequeña)
    small_scale_cols = ['Age', 'CreditScore', 'NumOfProducts']
    plt.figure(figsize=(15, 5))
    for i, col in enumerate(small_scale_cols):
        plt.subplot(1, 3, i+1)
        sns.boxplot(y=df[col], color='skyblue')
        plt.title(f'Boxplot: {col}')
    plt.tight_layout()
    plt.show()

    # 2. ANÁLISIS DE EFECTO DE NULOS EN LA FUGA
    # Creamos una bandera: ¿Tiene nulos en las columnas clave?
    cols_with_missing = ['Balance', 'CreditScore', 'EstimatedSalary']
    df['Has_Missing'] = df[cols_with_missing].isnull().any(axis=1).astype(int)
    
    plt.figure(figsize=(6, 4))
    sns.barplot(x='Has_Missing', y='Exited', data=df, palette='viridis')
    plt.title("Probabilidad de Fuga: Datos Completos (0) vs Con Nulos (1)")
    plt.ylabel("Tasa de Fuga")
    plt.show()
    
    print("Tasa de fuga según presencia de nulos:")
    print(df.groupby('Has_Missing')['Exited'].mean())

    # 3. INTERACCIÓN GEOGRAFÍA - BALANCE
    # ¿Los alemanes tienen un comportamiento de saldo distinto?
    plt.figure(figsize=(8, 5))
    sns.boxplot(x='Geography', y='Balance', hue='Exited', data=df, palette='Set2')
    plt.title("Distribución de Balance por País y Estado de Fuga")
    plt.show()
"""
Tras detectar cierta correlación entre estas variables de datos económicos (los nulos aparecen juntos),
analizamos el efecto de tener los 3 nulos a la vez o alguno de ellos en la tasa de fuga.
"""
def analyze_economic_nulls(df):
    print("\n--- VALIDACIÓN FINAL FASE 2: NULOS ECONÓMICOS ---")
    
    # Creamos una máscara para cuando faltan los 3 a la vez o alguno de ellos
    economic_cols = ['Balance', 'CreditScore', 'EstimatedSalary']
    
    # Caso 1: Faltan los 3
    df['All_Eco_Missing'] = df[economic_cols].isnull().all(axis=1).astype(int)
    
    # Caso 2: Falta alguno
    df['Any_Eco_Missing'] = df[economic_cols].isnull().any(axis=1).astype(int)
    
    print("\nTasa de Fuga (Exited) si faltan TODOS los datos económicos:")
    print(df.groupby('All_Eco_Missing')['Exited'].agg(['mean', 'count']))
    
    print("\nTasa de Fuga (Exited) si falta ALGÚN dato económico:")
    print(df.groupby('Any_Eco_Missing')['Exited'].agg(['mean', 'count']))

    # Limpieza visual para no dejar basura en el df original si se usa luego
    df.drop(columns=['All_Eco_Missing', 'Any_Eco_Missing', 'Has_Missing'], errors='ignore', inplace=True)

    
if __name__ == "__main__":
    train, test = load_and_inspect_data()
    if 'train' in locals():
        perform_eda(train)
        deep_dive_analysis(train)
        analyze_economic_nulls(train)
    else:
        # Recarga rápida si ejecutas solo este bloque
        train, _ = load_and_inspect_data()
        perform_eda(train)
        deep_dive_analysis(train)
        analyze_economic_nulls(train)
