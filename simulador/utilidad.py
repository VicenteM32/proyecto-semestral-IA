# Metricas y funcion de utilidad U(theta) = Sharpe - lambda * MDD - penalizacion
import numpy as np
import pandas as pd

from simulador.simulador import simular

DIAS_POR_ANIO = 365  # BTC se transa todos los dias


def sharpe(capital: pd.Series) -> float:
    #Sharpe anualizado con tasa libre de riesgo 0. El capital inicial es 1.0
    c = np.concatenate([[1.0], capital.to_numpy()])
    r = c[1:] / c[:-1] - 1
    if len(r) < 2 or r.std(ddof=1) == 0:
        return 0.0
    return float(r.mean() / r.std(ddof=1) * np.sqrt(DIAS_POR_ANIO))


def max_drawdown(capital: pd.Series) -> float:
    #Mayor caida desde un maximo previo, como fraccion positiva
    c = np.concatenate([[1.0], capital.to_numpy()])
    return float((1 - c / np.maximum.accumulate(c)).max())


def utilidad(theta, datos, p, lam: float = 1.0, min_compras: int = 10, **costos) -> float:
    res = simular(datos, p, theta, **costos)
    # Penaliza hasta 1 punto las soluciones que casi no operan.
    penalizacion = max(0, min_compras - res.compras) / min_compras if min_compras else 0.0
    return sharpe(res.capital) - lam * max_drawdown(res.capital) - penalizacion
