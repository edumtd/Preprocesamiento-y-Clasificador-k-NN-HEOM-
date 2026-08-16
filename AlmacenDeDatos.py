import numpy as np
import csv
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from datetime import datetime
from sklearn.decomposition import PCA

# Función para normalización Min-Max
def min_max_normalization(data, new_min, new_max):
    min_val = min(data)
    max_val = max(data)
    if min_val == max_val:
        return [new_min] * len(data)
    return [(new_min + ((x - min_val) / (max_val - min_val)) * (new_max - new_min)) for x in data]

# Función para elegir el archivo de entrada
def choose_file():
    file_path = filedialog.askopenfilename(title="Seleccione el archivo CSV de entrada", filetypes=[("CSV files", "*.csv")])
    return file_path

# Función para procesar los datos
def process_data():
    try:
        new_min = float(entry_min.get())
        new_max = float(entry_max.get())
        n_components = int(entry_pca.get())
    except ValueError:
        messagebox.showerror("Error", "Ingrese valores numéricos válidos.")
        return

    file_path = choose_file()
    if not file_path:
        messagebox.showwarning("Advertencia", "No se seleccionó ningún archivo.")
        return

    try:
        with open(file_path, 'r') as file:
            reader = csv.reader(file)
            A = [list(map(float, row)) for row in reader if row]
    except ValueError:
        messagebox.showerror("Error", "El archivo contiene valores no numéricos.")
        return
    except Exception as e:
        messagebox.showerror("Error", f"Ocurrió un error al leer el archivo: {e}")
        return

    if not A:
        messagebox.showerror("Error", "El conjunto de datos está vacío.")
        return

    A_T = list(map(list, zip(*A)))
    normalized_columns = [min_max_normalization(col, new_min, new_max) for col in A_T]
    normalized_data = list(map(list, zip(*normalized_columns)))

    now = datetime.now()
    output_file_name = f"normalizados_{now.strftime('%Y%m%d_%H%M%S')}.csv"

    try:
        with open(output_file_name, 'w', newline='') as file:
            writer = csv.writer(file)
            writer.writerows(normalized_data)
        messagebox.showinfo("Éxito", f"Datos normalizados guardados en: {output_file_name}")
    except Exception as e:
        messagebox.showerror("Error", f"Error al guardar archivo: {e}")
        return

    # Aplicar PCA
    try:
        pca = PCA(n_components=n_components)
        transformed_data = pca.fit_transform(normalized_data)
        pca_output_file = f"pca_reduction_{now.strftime('%Y%m%d_%H%M%S')}.csv"

        with open(pca_output_file, 'w', newline='') as file:
            writer = csv.writer(file)
            writer.writerows(transformed_data)
        messagebox.showinfo("Éxito", f"Datos reducidos guardados en: {pca_output_file}")
    except Exception as e:
        messagebox.showerror("Error", f"Error al aplicar PCA: {e}")

# Crear la interfaz gráfica
root = tk.Tk()
root.title("Normalización y PCA")
root.geometry("400x350")
root.resizable(False, False)

main_frame = ttk.Frame(root, padding="20")
main_frame.pack(fill=tk.BOTH, expand=True)

title_label = ttk.Label(main_frame, text="Normalización y PCA", font=("Arial", 14, "bold"))
title_label.pack(pady=10)

input_frame = ttk.Frame(main_frame)
input_frame.pack(pady=10)

label_min = ttk.Label(input_frame, text="Valor mínimo del rango:")
label_min.grid(row=0, column=0, padx=5, pady=5, sticky=tk.W)
entry_min = ttk.Entry(input_frame)
entry_min.grid(row=0, column=1, padx=5, pady=5)

label_max = ttk.Label(input_frame, text="Valor máximo del rango:")
label_max.grid(row=1, column=0, padx=5, pady=5, sticky=tk.W)
entry_max = ttk.Entry(input_frame)
entry_max.grid(row=1, column=1, padx=5, pady=5)

label_pca = ttk.Label(input_frame, text="Número de componentes PCA:")
label_pca.grid(row=2, column=0, padx=5, pady=5, sticky=tk.W)
entry_pca = ttk.Entry(input_frame)
entry_pca.grid(row=2, column=1, padx=5, pady=5)

button_process = ttk.Button(main_frame, text="Procesar y aplicar PCA", command=process_data)
button_process.pack(pady=20)

root.mainloop()