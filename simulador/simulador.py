"""Backtesting: la senal se calcula al cierre de t y se ejecuta en la apertura de t+1.

Stop-loss y take-profit tambien se revisan al cierre, asi que la perdida real
puede superar el stop-loss. Una posicion abierta al final se valora al ultimo cierre.
"""
from dataclasses import dataclass

import pandas as pd

from agente.agente import Theta, decidir


@dataclass
class Resultado:
    capital: pd.Series  # valor al cierre de cada dia; el capital inicial es 1.0
    compras: int


def simular(datos: pd.DataFrame, p: pd.Series, theta: Theta,
            comision: float = 0.001, deslizamiento: float = 0.0005) -> Resultado:
    if not datos.index.equals(p.index):
        raise ValueError("datos y p deben tener el mismo indice")
    efectivo, unidades, entrada = 1.0, 0.0, 0.0
    orden, compras, capital = None, 0, []
    for apertura, cierre, prob in zip(datos["Open"].to_numpy(), datos["Close"].to_numpy(), p.to_numpy()):
        if orden == "comprar":
            entrada = apertura * (1 + deslizamiento)
            monto = efectivo * theta.fraccion
            unidades = monto * (1 - comision) / entrada
            efectivo -= monto
            compras += 1
        elif orden == "vender":
            efectivo += unidades * apertura * (1 - deslizamiento) * (1 - comision)
            unidades = 0.0
        capital.append(efectivo + unidades * cierre)
        comprado = unidades > 0
        ganancia = cierre / entrada - 1 if comprado else 0.0
        orden = decidir(prob, comprado, ganancia, theta)
    return Resultado(pd.Series(capital, index=datos.index, name="capital"), compras)
