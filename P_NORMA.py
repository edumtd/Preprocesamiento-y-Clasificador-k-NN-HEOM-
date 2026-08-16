import csv
from datetime import datetime
import os

def min_max_normalization(data, new_min, new_max):
    min_val = min(data)
    max_val = max(data)
    if min_val == max_val:
        return [new_min] * len(data)
    return [(new_min + ((x - min_val) / (max_val - min_val)) * (new_max - new_min)) for x in data]

def get_valid_file():
    while True:
        filename = input("\nIngrese el nombre del archivo CSV a normalizar (ej: 'datos.csv'): ").strip()
        if not filename:
            print("Error: Debe ingresar un nombre de archivo.")
            continue
        
        if not os.path.exists(filename):
            print(f"Error: El archivo '{filename}' no existe en el directorio actual.")
            print(f"Archivos CSV disponibles: {[f for f in os.listdir() if f.endswith('.csv')]}")
        else:
            return filename

def display_attributes(data, headers, attributes='all'):

    print("\n=== Estadísticas de Atributos ===")
    
    if attributes.lower() == 'all':
        print("Mostrando todos los atributos:")
        indices = range(len(headers)-1)  # Excluye la última columna (clase)
    else:
        try:
            indices = [int(idx.strip())-1 for idx in attributes.split(',')]
            print(f"Mostrando atributos seleccionados: {', '.join(str(i+1) for i in indices)}")
        except ValueError:
            print("Error: Formato inválido. Use números separados por comas (ej: '1,3,5')")
            return

    for i in indices:
        if 0 <= i < len(headers)-1:  # Asegura que el índice es válido
            col = data[i]
            print(f"{i+1}. {headers[i]}:")
            print(f"   Min = {min(col):.6f}")
            print(f"   Max = {max(col):.6f}")
            print(f"   Rango normalizado = [{min(col):.6f}, {max(col):.6f}]")
        else:
            print(f"El índice {i+1} no existe en los datos!")

def process_data(new_min, new_max, file_path):
    
    try:
        with open(file_path, 'r') as file:
            reader = csv.reader(file)
            headers = next(reader)  # Leer encabezados
            A = []
            for row in reader:
                if row:
                    try:
                        A.append(list(map(float, row)))
                    except ValueError:
                        print(f"\nError: Fila con datos no numéricos: {row}")
                        return None
    except Exception as e:
        print(f"\nError leyendo archivo: {e}")
        return None

    if not A:
        print("\nError: Archivo vacío o sin datos válidos (solo contiene encabezados)")
        return None

    A_T = list(map(list, zip(*A)))  # Transponer datos
    
    # Mostrar atributos (todos o seleccionados)
    display_choice = input("\n¿Mostrar todos los atributos? (s/n): ").lower()
    if display_choice == 's':
        display_attributes(A_T, headers, 'all')
    else:
        attr_input = input("Ingrese números de atributos a mostrar (ej: '1,3,5'): ")
        display_attributes(A_T, headers, attr_input)
    
    # Normalizar solo las columnas de atributos (excluyendo la última columna)
    normalized_columns = [min_max_normalization(col, new_min, new_max) for col in A_T[:-1]]
    normalized_columns.append(A_T[-1])  # Añadir columna de clase sin normalizar
    normalized_data = list(map(list, zip(*normalized_columns)))

    # Generar nombre de archivo de salida
    base_name = os.path.splitext(os.path.basename(file_path))[0]
    output_file = f"{base_name}_normalizado.csv"
    
    try:
        with open(output_file, 'w', newline='') as file:
            writer = csv.writer(file)
            writer.writerow(headers)
            writer.writerows(normalized_data)
        print(f"\n¡Normalización completada!")
        print(f"Resultados guardados en: {output_file}")
        return output_file
    except Exception as e:
        print(f"\nError guardando archivo: {e}")
        return None

def main():
    print("\n=== NORMALIZACIÓN MIN-MAX DE ARCHIVOS CSV ===")
    print("Este programa normalizará los datos numéricos de un archivo CSV")
    
    # Solicitar parámetros de normalización
    while True:
        try:
            new_min = float(input("\nIngrese el valor mínimo del nuevo rango (ej: 0): "))
            new_max = float(input("Ingrese el valor máximo del nuevo rango (ej: 1): "))
            if new_min >= new_max:
                print("Error: El valor mínimo debe ser menor que el máximo")
                continue
            break
        except ValueError:
            print("Error: Por favor ingrese valores numéricos válidos")
    
    # Solicitar nombre del archivo
    filename = get_valid_file()
    
    # Procesar archivo
    process_data(new_min, new_max, filename)

if __name__ == "__main__":
    main()