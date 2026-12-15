"""Simulated Annealing.

Acepta soluciones peores con probabilidad exp(Delta U / T), lo que permite
escapar de minimos locales. El enfriamiento es geometrico y la temperatura se
escala con el rango de utilidad observado, de modo que el algoritmo funciona
igual sea cual sea la escala de U.
"""
import time

import numpy as np
import pandas as pd

from agente.agente import LIMITES, Theta
from optimizadores.base import Evaluador, ResultadoOptimizacion
from optimizadores.vecindad import mover_aleatorio, mover_coordenada


def annealing(datos: pd.DataFrame, p: pd.Series, lam: float = 1.0,
              max_evaluaciones: int = 5000, semilla: int = 0,
              t_inicial: float = 1.0, t_final: float = 0.01,
              paso: float = 0.25, **costos) -> ResultadoOptimizacion:
    """Maximiza la utilidad(theta, datos, p, lam) con acceptance tipo Metropolis.

    max_evaluaciones  presupuesto total de evaluaciones de la funcion objetivo
    t_inicial         temperatura inicial como fraccion del rango de utilidad
    t_final           temperatura final como fraccion del rango de utilidad
    paso              fraccion del ancho de la coordenada que se mueve
    """
    rng = np.random.default_rng(semilla)
    evaluador = Evaluador(datos, p, lam=lam, **costos)
    inicio = time.perf_counter()

    n_coords = LIMITES.shape[0]
    actual = np.array([(LIMITES[i, 0] + LIMITES[i, 1]) / 2 for i in range(n_coords)])
    valor_actual = evaluador(actual)

    mejor = actual.copy()
    mejor_valor = valor_actual
    historial = [(evaluador.n_evaluaciones, mejor_valor)]

    # La temperatura se escala con el rango observado, no con valores absolutos
    rango = evaluador.rango_utilidad
    temp_ini = max(t_inicial * rango, 1e-9)
    temp_fin = max(t_final * rango, 1e-12)

    # Enfriamiento geometrico interpolado sobre el numero de iteraciones
    n_iteraciones = max(1, max_evaluaciones - evaluador.n_evaluaciones)
    cooling = (temp_fin / temp_ini) ** (1.0 / n_iteraciones)

    temperatura = temp_ini
    while evaluador.n_evaluaciones < max_evaluaciones:
        # Alterna movimiento de una coordenada y movimiento multiple
        if rng.random() < 0.5:
            candidato = mover_coordenada(actual, rng.integers(0, n_coords), paso, rng)
        else:
            candidato = mover_aleatorio(actual, paso, rng)

        valor_candidato = evaluador(candidato)
        delta = valor_candidato - valor_actual

        if delta >= 0 or rng.random() < np.exp(delta / temperatura):
            actual = candidato
            valor_actual = valor_candidato
            if valor_actual > mejor_valor:
                mejor_valor = valor_actual
                mejor = actual.copy()
                historial.append((evaluador.n_evaluaciones, mejor_valor))

        temperatura = max(temperatura * cooling, temp_fin)

    segundos = time.perf_counter() - inicio
    return ResultadoOptimizacion(
        theta=Theta.desde_vector(mejor),
        utilidad=float(mejor_valor),
        historial=historial,
        n_evaluaciones=evaluador.n_evaluaciones,
        segundos=segundos,
    )
