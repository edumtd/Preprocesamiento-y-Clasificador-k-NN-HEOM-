import csv
import os
import numpy as np
from collections import Counter

class HEOM_KNN:
    def __init__(self, k=5):
        self.k = k
        self.X_train = None
        self.y_train = None
        self.numeric_indices = None
        self.nominal_indices = None
        self.ranges = None

    def fit(self, X_train, y_train, numeric_indices=None):
        self.X_train = np.array(X_train)
        self.y_train = np.array(y_train)

        # Determina tipos de atributos
        if numeric_indices is None:
            self.numeric_indices = []
            self.nominal_indices = []
            for i in range(self.X_train.shape[1]):
                try:
                    _ = [float(x) for x in self.X_train[:, i] if x != '']
                    self.numeric_indices.append(i)
                except ValueError:
                    self.nominal_indices.append(i)
        else:
            self.numeric_indices = numeric_indices
            self.nominal_indices = [i for i in range(self.X_train.shape[1]) if i not in numeric_indices]

        # Calcular rangos
        self.ranges = []
        for i in self.numeric_indices:
            col = np.array([float(x) if x != '' else 0 for x in self.X_train[:, i]])
            col_range = np.ptp(col)
            self.ranges.append(col_range if col_range != 0 else 1)

    def heom_distance(self, a, b):
        distancia = 0
        for i, idx in enumerate(self.numeric_indices):
            try:
                val_a = float(a[idx]) if a[idx] != '' else 0
                val_b = float(b[idx]) if b[idx] != '' else 0
                diff = val_a - val_b
                distancia += (diff / self.ranges[i])**2
            except ValueError:
                distancia += 1  # Penalizar datos no válidos
        for idx in self.nominal_indices:
            distancia += 0 if a[idx] == b[idx] else 1
        return np.sqrt(distancia)

    def predict(self, X_test):
        X_test = np.array(X_test)
        predicciones = []
        for test_instance in X_test:
            distancias = [self.heom_distance(test_instance, x) for x in self.X_train]
            k_indices = np.argsort(distancias)[:self.k]
            k_labels = [self.y_train[i] for i in k_indices]
            most_common = Counter(k_labels).most_common(1)
            predicciones.append(most_common[0][0])
        return predicciones

    def evaluate(self, X_test, y_test):
        y_pred = self.predict(X_test)
        return np.mean(np.array(y_pred) == np.array(y_test))

def load_csv(filename, has_header=True):
    with open(filename, 'r', newline='', encoding='utf-8') as file:
        reader = csv.reader(file)
        headers = next(reader) if has_header else None
        data = [row for row in reader if row]

    X = [row[:-1] for row in data]
    y = [row[-1] for row in data]
    return (X, y, headers) if has_header else (X, y, None)

def knn_menu():
    print("\n=== CLASIFICADOR k-NN CON MÉTRICA HEOM ===")

    archivo_entrenamiento = input("\nIngrese el archivo de entrenamiento (CSV): ").strip()
    if not os.path.exists(archivo_entrenamiento):
        print(f"Error: Archivo '{archivo_entrenamiento}' no encontrado")
        return

    X_train, y_train, headers = load_csv(archivo_entrenamiento)

    archivo_prueba = input("Ingrese el archivo de prueba (CSV): ").strip()
    if not os.path.exists(archivo_prueba):
        print(f"Error: Archivo '{archivo_prueba}' no encontrado")
        return

    X_test, y_test, _ = load_csv(archivo_prueba)

    if len(X_train[0]) != len(X_test[0]):
        print("Error: Dimensiones inconsistentes entre entrenamiento y prueba.")
        return

    while True:
        try:
            k = int(input("Ingrese el valor de k (número de vecinos): "))
            if k > 0:
                break
            print("k debe ser mayor que cero.")
        except ValueError:
            print("Por favor ingrese un número válido.")

    columnas_numericas = input("Ingrese índices de columnas numéricas (ej. '0,2,3' o vacío para autodetección): ")
    indices_numericos = [int(i) for i in columnas_numericas.split(',')] if columnas_numericas else None

    knn = HEOM_KNN(k=k)
    knn.fit(X_train, y_train, indices_numericos)
    exactitud = knn.evaluate(X_test, y_test)

    print(f"\nExactitud del clasificador: {exactitud:.2%}")

    while True:
        print("\n1. Probar con un nuevo ejemplo")
        print("2. Salir")
        opcion = input("Seleccione una opción: ")

        if opcion == '1':
            entrada = input("Ingrese valores separados por comas: ").split(',')
            if len(entrada) != len(X_train[0]):
                print(f"Error: Se esperaban {len(X_train[0])} valores")
                continue
            prediccion = knn.predict([entrada])
            print(f"Predicción: {prediccion[0]}")
        elif opcion == '2':
            break
        else:
            print("Opción no válida.")

if __name__ == "__main__":
    knn_menu()
