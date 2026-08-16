# Herramientas de Preprocesamiento y Clasificador k-NN (HEOM)

Este repositorio contiene un conjunto de herramientas desarrolladas en Python para el preprocesamiento de conjuntos de datos (datasets) en formato CSV y la implementación de un clasificador K-Nearest Neighbors (k-NN) adaptado para manejar datos heterogéneos.

## Características Principales

El proyecto se divide en tres módulos independientes:

1. **Normalización Min-Max (`normalizacion.py`)**
   - Escala los atributos numéricos de un dataset a un nuevo rango definido por el usuario (ej. de 0 a 1).
   - Incluye un menú interactivo para visualizar las estadísticas (mínimo, máximo) de todos los atributos o de una selección específica antes y después de normalizar.
   - Conserva intacta la columna de clase (variable objetivo).

2. **Discretización por Cotas Frontera (`discretizacion.py`)**
   - Transforma variables continuas en discretas (binarias) basándose en la **Ganancia de Información (Entropía)**.
   - Calcula automáticamente el punto de corte óptimo que maximiza la separación de las clases.
   - Permite seleccionar qué columnas específicas discretizar, dejando el resto intacto.

3. **Clasificador k-NN con Métrica HEOM (`knn_clasificador.py`)**
   - Implementa el algoritmo de K-Vecinos Más Cercanos desde cero.
   - Utiliza la **distancia HEOM (Heterogeneous Euclidean-Overlap Metric)**, lo que le permite procesar conjuntos de datos que mezclan atributos numéricos continuos y categóricos (nominales) sin necesidad de codificación previa (One-Hot, Label Encoding, etc.).
   - Detecta automáticamente el tipo de dato de cada columna o permite su configuración manual.
   - Incluye evaluación de exactitud (accuracy) dividiendo los datos en archivos de entrenamiento y prueba, y permite predicciones en tiempo real con nuevos ejemplos.

## 🛠️ Tecnologías y Requisitos

- **Lenguaje:** Python 3.x
- **Librerías principales:** `numpy`, `csv`, `os`, `collections`

Para instalar las dependencias necesarias, puedes ejecutar:
\`\`\`bash
pip install numpy
\`\`\`

## Uso del Proyecto

Cada script funciona como una herramienta de línea de comandos interactiva. Para utilizarlos, ejecuta el archivo deseado y sigue las instrucciones en la terminal.

**Para Normalizar datos:**
\`\`\`bash
python normalizacion.py
\`\`\`
*(El programa pedirá el rango deseado y el nombre del archivo CSV local).*

**Para Discretizar datos:**
\`\`\`bash
python discretizacion.py
\`\`\`
*(Generará un nuevo archivo con el sufijo `_discretizado.csv`).*

**Para Entrenar y Evaluar el Clasificador:**
\`\`\`bash
python knn_clasificador.py
\`\`\`
*(Requerirá que proporciones la ruta de un CSV de entrenamiento y uno de prueba que compartan la misma estructura).*

## Estructura de Datos Esperada

Los scripts están diseñados para leer archivos `.csv` donde:
- La primera fila contiene los encabezados (nombres de los atributos).
- Las siguientes filas contienen las instancias.
- **La última columna** siempre se asume que es la **clase** o etiqueta (variable a predecir), por lo que recibe un trato especial en la normalización y discretización.
