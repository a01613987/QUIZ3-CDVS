import streamlit as st
import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression

st.title('Predicción de la eficiencia energética de una turbina eólica')
st.image('turbina.jpg')
st.write('Esta aplicación predice la eficiencia energética (kWh) de una turbina según la velocidad del viento, la temperatura y la presión atmosférica.')

st.header('Datos de entrada')

def user_input_features():
  # Entrada
  Velocidad = st.number_input('Velocidad del viento (m/s):', min_value=0.0, max_value=30.0, value=10.0, step=0.1)
  Temperatura = st.number_input('Temperatura ambiente (°C):', min_value=-10.0, max_value=50.0, value=20.0, step=0.1)
  Presion = st.number_input('Presión atmosférica (hPa):', min_value=950.0, max_value=1050.0, value=1010.0, step=0.1)

  user_input_data = {'Velocidad_Viento_ms': Velocidad,
                     'Temperatura_Ambiente_C': Temperatura,
                     'Presion_Atmosferica_hPa': Presion,
                     }

  features = pd.DataFrame(user_input_data, index=[0])

  return features

df = user_input_features()

# Cargar datos y entrenar el modelo
datos = pd.read_csv('Energia_eolica_ODS7.csv')
datos = datos.dropna()

X = pd.DataFrame(datos, columns=['Velocidad_Viento_ms', 'Temperatura_Ambiente_C', 'Presion_Atmosferica_hPa'])
y = datos['Eficiencia_Energetica_kWh']

LR = LinearRegression()
LR.fit(X, y)

b1 = LR.coef_
b0 = LR.intercept_
prediccion = b0 + b1[0]*df['Velocidad_Viento_ms'] + b1[1]*df['Temperatura_Ambiente_C'] + b1[2]*df['Presion_Atmosferica_hPa']

st.subheader('Cálculo de la eficiencia energética')
st.write('La eficiencia energética esperada es de ', round(prediccion[0], 2), 'kWh')
