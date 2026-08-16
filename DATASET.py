import pandas as pd
from sklearn.preprocessing import LabelEncoder

# Cambia este nombre por el de tu archivo original
archivo_entrada = 'iris_train.csv'  # o 'datos_originales.csv'
archivo_salida = 'irisTrainConv.csv'

# Leer el archivo original
df = pd.read_csv(archivo_entrada)

# Convertir todas las columnas a valores numéricos
for col in df.columns:
    if df[col].dtype == 'object':
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col].astype(str))

# Crear la primera fila (encabezado numérico)
num_columnas = df.shape[1]
indice_clase = num_columnas - 1
fila_encabezado = [0] * num_columnas
fila_encabezado[indice_clase] = 2  # o 1, según tu necesidad

# Guardar en el nuevo archivo
with open(archivo_salida, 'w') as f:
    f.write(','.join(map(str, fila_encabezado)) + '\n')
    for _, row in df.iterrows():
        f.write(','.join(map(str, row.tolist())) + '\n')

print(f'Dataset convertido guardado como {archivo_salida}')
