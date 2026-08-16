import pandas as pd
from sklearn.model_selection import StratifiedKFold
import os

def generar_folds_stratificados(ruta_csv, num_folds=5, fold_seleccionado=0):
    # Verificar si el archivo existe
    if not os.path.exists(ruta_csv):
        print(f"Error: El archivo '{ruta_csv}' no existe.")
        return

    # Leer archivo CSV completo, asegurando que las cabeceras estén correctas
    data = pd.read_csv(ruta_csv)

    # Extraer las clases (última columna)
    y = data.iloc[:, -1]
    
    # Si las clases son cadenas, convertirlas a valores numéricos
    if y.dtypes == 'object':
        clases_unicas = y.unique()
        clase_a_numero = {clase: idx for idx, clase in enumerate(clases_unicas)}
        y = y.map(clase_a_numero)
        data.iloc[:, -1] = y  # Actualizar la columna en el DataFrame

    # Crear los folds estratificados
    skf = StratifiedKFold(n_splits=num_folds, shuffle=True, random_state=42)
    folds = list(skf.split(data.iloc[:, :-1], y))

    # Validar si el fold seleccionado está dentro del rango
    if fold_seleccionado < 0 or fold_seleccionado >= num_folds:
        print(f"Error: El número de fold seleccionado ({fold_seleccionado}) no está en el rango de 0 a {num_folds-1}.")
        return

    # Seleccionar el fold deseado
    train_idx, test_idx = folds[fold_seleccionado]

    train_df = data.iloc[train_idx]
    test_df = data.iloc[test_idx]

    # Guardar los archivos CSV con las cabeceras
    train_df.to_csv('studentCVF_train.csv', index=False)
    test_df.to_csv('studentCVF_test.csv', index=False)
    
    print(f"Archivos 'studentCVF_train.csv' y 'studentCVF_test.csv' generados para fold {fold_seleccionado} de {num_folds}.")

# Ejemplo de uso:
if __name__ == "__main__":
    generar_folds_stratificados('studentC.csv', num_folds=5, fold_seleccionado=2)
