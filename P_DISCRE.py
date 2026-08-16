import csv
import numpy as np
import os

def calcular_ganancia(columna, clases):
    valores, cuentas = np.unique(clases, return_counts=True)
    total = len(clases)
    entropia_total = -sum((c/total) * np.log2(c/total) for c in cuentas if c > 0)

    valores_columna = np.unique(columna)
    mejor_ganancia = 0
    mejor_corte = None

    for i in range(1, len(valores_columna)):
        corte = (valores_columna[i-1] + valores_columna[i]) / 2
        izq = [clases[j] for j in range(len(columna)) if columna[j] <= corte]
        der = [clases[j] for j in range(len(columna)) if columna[j] > corte]

        entropia_izq = calcular_entropia(izq)
        entropia_der = calcular_entropia(der)

        peso_izq = len(izq) / total
        peso_der = len(der) / total

        ganancia = entropia_total - (peso_izq * entropia_izq + peso_der * entropia_der)

        if ganancia > mejor_ganancia:
            mejor_ganancia = ganancia
            mejor_corte = corte

    return mejor_corte, mejor_ganancia

def calcular_entropia(lista):
    valores, cuentas = np.unique(lista, return_counts=True)
    total = len(lista)
    return -sum((c/total) * np.log2(c/total) for c in cuentas if c > 0)

def discretizar_columna(columna, clases):
    corte, ganancia = calcular_ganancia(columna, clases)
    if corte is None:
        return [0]*len(columna), []
    return [0 if val <= corte else 1 for val in columna], [corte]

def discretization_menu():
    print("=== DISCRETIZACIÓN POR COTAS FRONTERA ===")
    archivo = input("Nombre del archivo CSV de entrada: ").strip()

    if not os.path.exists(archivo):
        print(f"Error: El archivo '{archivo}' no existe")
        return

    with open(archivo, 'r') as f:
        reader = csv.reader(f)
        headers = next(reader)
        datos = [row for row in reader if row]

    datos_float = []
    for fila in datos:
        try:
            datos_float.append([float(x) for x in fila])
        except ValueError:
            print(f"Fila inválida encontrada: {fila}")
            return

    datos_np = np.array(datos_float)
    columnas = datos_np.T
    clases = columnas[-1].tolist()

    print("\nLista de atributos disponibles:")
    for idx, nombre in enumerate(headers[:-1]):
        print(f"  {idx}: {nombre}")

    seleccion = input("\nIngrese los números de atributos a discretizar (ej. 0,2,3 o 'todos'): ").strip()
    if seleccion.lower() == 'todos':
        indices = list(range(len(headers) - 1))
    else:
        try:
            indices = [int(i.strip()) for i in seleccion.split(',') if i.strip().isdigit()]
        except ValueError:
            print("Error en la entrada de atributos.")
            return

    nuevas_columnas = []
    cortes_todos = []
    for i in range(len(headers)):
        if i in indices:
            col_discretizada, cortes = discretizar_columna(columnas[i], clases)
            nuevas_columnas.append(col_discretizada)
            cortes_todos.append(cortes)
        else:
            nuevas_columnas.append(columnas[i].tolist())
            cortes_todos.append(None)

    nuevas_filas = list(zip(*nuevas_columnas))

    nombre_salida = f"{os.path.splitext(archivo)[0]}_discretizado.csv"
    with open(nombre_salida, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(headers)
        writer.writerows(nuevas_filas)

    print(f"\nArchivo generado: {nombre_salida}")
    for i in indices:
        print(f"\nAtributo '{headers[i]}' - Corte: {cortes_todos[i]}")

if __name__ == '__main__':
    discretization_menu()
