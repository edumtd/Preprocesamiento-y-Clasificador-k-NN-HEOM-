import csv
import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder
import os

def procesar_dataset(input_file, output_dir='folds'):
    # Crear directorio si no existe
    os.makedirs(output_dir, exist_ok=True)
    
    # Leer el archivo CSV original
    with open(input_file, 'r', encoding='utf-8') as f:
        reader = csv.reader(f)
        headers = next(reader)
        data = [row for row in reader if row]
    
    # Separar características y etiquetas
    X = [row[:-1] for row in data]
    y = [row[-1] for row in data]
    
    # Convertir etiquetas a numéricas si son strings
    if isinstance(y[0], str):
        le = LabelEncoder()
        y = le.fit_transform(y)
    else:
        y = [float(val) if val != '' else 0.0 for val in y]
    
    # Identificar columnas numéricas y nominales
    numeric_indices = []
    nominal_indices = []
    header_info = []
    
    for col_idx in range(len(headers)-1):  # Excluir la columna de clase
        col_data = [row[col_idx] for row in X]
        try:
            # Intentar convertir a float
            _ = [float(x) if x != '' else 0.0 for x in col_data]
            numeric_indices.append(col_idx)
            header_info.append(0)  # 0 para numéricas
        except ValueError:
            nominal_indices.append(col_idx)
            # Contar categorías únicas para nominales
            unique_cats = len(set([x for x in col_data if x != '']))
            header_info.append(unique_cats)
    
    # Procesar todas las columnas a numéricas
    processed_X = []
    for col_idx in range(len(headers)-1):
        col_data = [row[col_idx] for row in X]
        if col_idx in numeric_indices:
            processed_col = [float(x) if x != '' else 0.0 for x in col_data]
        else:
            le = LabelEncoder()
            processed_col = le.fit_transform([x if x != '' else 'missing' for x in col_data])
        processed_X.append(processed_col)
    
    # Transponer para tener formato de filas
    processed_X = np.array(processed_X).T
    processed_data = [list(processed_X[i]) + [y[i]] for i in range(len(y))]
    
    # Configurar validación cruzada (5 folds)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    
    # Generar archivos para cada fold
    for fold, (train_idx, test_idx) in enumerate(skf.split(processed_X, y)):
        # Datos de entrenamiento y prueba
        train_data = [processed_data[i] for i in train_idx]
        test_data = [processed_data[i] for i in test_idx]
        
        # Nombres de archivos
        train_file = os.path.join(output_dir, f'train_fold_{fold+1}.csv')
        test_file = os.path.join(output_dir, f'test_fold_{fold+1}.csv')
        header_file = os.path.join(output_dir, 'headers.csv')
        
        # Guardar archivos
        with open(train_file, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerows(train_data)
        
        with open(test_file, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerows(test_data)
        
        # Guardar cabeceras (solo una vez)
        if fold == 0:
            with open(header_file, 'w', newline='', encoding='utf-8') as f:
                writer = csv.writer(f)
                writer.writerow(header_info)
    
    print(f"Procesamiento completado. Archivos guardados en el directorio '{output_dir}'")
    print("Archivos generados:")
    print(f"- headers.csv (información de columnas: 0=numérica, N=nominal con N categorías)")
    print("- train_fold_1.csv a train_fold_5.csv (datos de entrenamiento para cada fold)")
    print("- test_fold_1.csv a test_fold_5.csv (datos de prueba para cada fold)")

# Ejemplo de uso
if __name__ == "__main__":
    input_file = 'CarEvaluation.csv'  # Cambia por tu archivo de entrada
    output_dir = 'knn_folds'         # Directorio para los archivos de salida
    
    procesar_dataset(input_file, output_dir)