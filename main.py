import modelo 
import os
from tensorflow import keras
import tensorflow as tf


Ruta_modelo="modelo_entrenado.keras"

def guardar_modelo(modelo_entrenado, ruta=Ruta_modelo):
    modelo_entrenado.save(ruta)
    print(f"Modelo guardado en {os.path.abspath(ruta)}")

def cargar_modelo(ruta=Ruta_modelo):
    if os.path.exists(ruta):
        print(f"Cargando modelo desde {os.path.abspath(ruta)}")
        return tf.keras.models.load_model(ruta)
    return None




def prediccion(modelo_entrenado):
    resultado = modelo_entrenado.predict([100.0])
    print(f"La temperatura 100.0°C es igual a {resultado[0][0]:.2f}°F")

if __name__ == "__main__":
    modelo_entrenado = cargar_modelo()

    if modelo_entrenado is None:
        print("No hay modelo guarda. Entrenando...")
        modelo_entrenado, historial = modelo.entrenar_modelo()
        guardar_modelo(modelo_entrenado)
