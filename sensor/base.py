"""Interfaz del sensor: sensor(datos) -> p

p es una Series con el mismo indice que `datos`, con valores entre 0 y 1.
p[t] solo puede usar informacion disponible al cierre del dia t.
La LSTM debe respetar esta misma interfaz.
"""
import numpy as np
import pandas as pd


def sensor(datos: pd.DataFrame, corta: int = 10, larga: int = 50, escala: float = 50.0) -> pd.Series:
    # Senal simple provisoria, cruce de medias moviles llevado a (0, 1)
    cierre = datos["Close"]
    diferencia = cierre.rolling(corta).mean() / cierre.rolling(larga).mean() - 1
    p = 1 / (1 + np.exp(-escala * diferencia))
    return p.fillna(0.5).rename("p")  # 0.5 = sin opinion mientras no hay historia
