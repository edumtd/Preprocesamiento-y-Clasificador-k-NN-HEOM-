import pandas as pd

def discretizar_por_cotas(ruta_csv, indice_valor, indice_clase, nombre_salida="discretizado.csv"):
    # Leer CSV ignorando encabezado falso (primera fila)
    df = pd.read_csv(ruta_csv, header=None, skiprows=1)

    # Renombrar columnas para facilitar el acceso
    df.columns = [f'col_{i}' for i in range(df.shape[1])]

    col_valor = f'col_{indice_valor}'
    col_clase = f'col_{indice_clase}'

    # Ordenar por la columna del valor
    df_ordenado = df.sort_values(by=col_valor).reset_index(drop=True)

    # Encontrar cotas de frontera
    cotas_frontera = []
    for i in range(len(df_ordenado) - 1):
        v1, c1 = df_ordenado.loc[i, col_valor], df_ordenado.loc[i, col_clase]
        v2, c2 = df_ordenado.loc[i + 1, col_valor], df_ordenado.loc[i + 1, col_clase]
        if c1 != c2:
            frontera = (v1 + v2) / 2
            cotas_frontera.append(frontera)

    # Agregar los extremos para crear intervalos completos
    minimo = df[col_valor].min()
    maximo = df[col_valor].max()
    cotas_frontera = [minimo - 1] + sorted(cotas_frontera) + [maximo + 1]

    # Crear etiquetas para los intervalos
    etiquetas = [f'I{i+1}' for i in range(len(cotas_frontera) - 1)]

    # Asignar categoría a cada fila según el intervalo
    df["Categoria"] = pd.cut(df[col_valor], bins=cotas_frontera, labels=etiquetas, include_lowest=True)

    # Mostrar resumen de cotas de frontera y etiquetas
    print("\n🔹 Cotas de frontera:", cotas_frontera)
    print("🔹 Etiquetas asignadas:", etiquetas)

    # Guardar el DataFrame con la nueva columna 'Categoria' en un archivo CSV
    df.to_csv(nombre_salida, index=False)
    print(f"\n✅ Archivo con categorías guardado como: {nombre_salida}")

    return df[["Categoria", col_valor, col_clase]]

# Llamada a la función para el archivo Forest1.csv, con la primera columna como atributo (índice 0) y la última como clase (índice 6)
discretizar_por_cotas("Forest1.csv", 0, 6)
