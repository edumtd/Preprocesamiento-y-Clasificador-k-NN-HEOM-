import csv
import os
import numpy as np
from collections import Counter
from sklearn.tree import DecisionTreeClassifier
import time
import threading

# KNN class (HEOM)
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
                distancia += 1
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


# Decision Tree Classifier
def decision_tree(X_train, y_train, X_test, y_test):
    clf = DecisionTreeClassifier()
    clf.fit(X_train, y_train)
    accuracy = clf.score(X_test, y_test)
    print(f"Exactitud del Árbol de Decisión: {accuracy:.2%}")
    return accuracy

# Función para cargar el archivo CSV
def load_csv(filename, has_header=True):
    with open(filename, 'r', newline='', encoding='utf-8') as file:
        reader = csv.reader(file)
        headers = next(reader) if has_header else None
        data = [row for row in reader if row]

    X = [row[:-1] for row in data]
    y = [row[-1] for row in data]
    return (X, y, headers) if has_header else (X, y, None)


# Función para ejecutar KNN
def run_knn(X_train, y_train, X_test, y_test, k):
    start_time = time.time()
    knn = HEOM_KNN(k=k)
    knn.fit(X_train, y_train)
    accuracy = knn.evaluate(X_test, y_test)
    knn_time = time.time() - start_time
    print(f"Exactitud del KNN: {accuracy:.2%}")
    print(f"Tiempo de ejecución del KNN: {knn_time:.4f} segundos")


# Función para ejecutar el Árbol de Decisión
def run_decision_tree(X_train, y_train, X_test, y_test):
    start_time = time.time()
    accuracy = decision_tree(X_train, y_train, X_test, y_test)
    tree_time = time.time() - start_time
    print(f"Tiempo de ejecución del Árbol de Decisión: {tree_time:.4f} segundos")
    return tree_time


# Función principal que ejecuta ambos clasificadores en paralelo
def run_models_in_parallel():
    archivo_entrenamiento = input("\nIngrese el archivo de entrenamiento (CSV): ").strip()
    if not os.path.exists(archivo_entrenamiento):
        print(f"Error: Archivo '{archivo_entrenamiento}' no encontrado")
        return

    X_train, y_train, _ = load_csv(archivo_entrenamiento)

    archivo_prueba = input("Ingrese el archivo de prueba (CSV): ").strip()
    if not os.path.exists(archivo_prueba):
        print(f"Error: Archivo '{archivo_prueba}' no encontrado")
        return

    X_test, y_test, _ = load_csv(archivo_prueba)

    k = int(input("Ingrese el valor de k (número de vecinos): "))

    # Ejecutar ambos clasificadores en paralelo
    knn_thread = threading.Thread(target=run_knn, args=(X_train, y_train, X_test, y_test, k))
    tree_thread = threading.Thread(target=run_decision_tree, args=(X_train, y_train, X_test, y_test))

    knn_thread.start()
    tree_thread.start()

    knn_thread.join()
    tree_thread.join()

if __name__ == "__main__":
    run_models_in_parallel()
