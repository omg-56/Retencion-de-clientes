# archivo: main.py
import pandas as pd
from modeling import run_model_comparison

def main():
    print("--- PROYECTO RETENCIÓN DE CLIENTES ---")
    
    # 1. Carga de Datos
    print("Cargando datos...")
    try:
        train_df = pd.read_csv('train.csv')
        # test_df no lo usamos en esta fase de selección, solo al final para el submit
    except FileNotFoundError:
        print("Error: No se encuentra train.csv")
        return

    X = train_df.drop('Exited', axis=1)
    y = train_df['Exited']
    
    # 2. Ejecutar Comparativa de Modelos (Fase 4)
    # Esto internamente usará los pipelines que definimos
    best_model_name = run_model_comparison(X, y)
    
    print(f"\nSiguiente paso: Optimización de Hiperparámetros para {best_model_name}")

if __name__ == "__main__":
    main()