"""Hill Climbing con reinicios.

En cada iteracion se prueban las 5 coordenadas, una por una, y se toma la
mejor mejora (steepest ascent). Si no hay mejora se reinicia desde una
perturbacion del optimo actual, conservando siempre el mejor global.
"""
import time

import numpy as np
import pandas as pd

from agente.agente import LIMITES, Theta
from optimizadores.base import Evaluador, ResultadoOptimizacion
# `import ... as ...` en vez de `from ... import nombre`: al inicializarse el
# paquete, `optimizadores.vecindad` puede estar a medio cargar y la forma
# `from ... import` falla. Con el modulo importado, los atributos se
# resuelven en tiempo de uso.
import optimizadores.vecindad as vecindad


def hill_climbing(datos: pd.DataFrame, p: pd.Series, lam: float = 1.0,
                  max_evaluaciones: int = 5000, semilla: int = 0,
                  paso: float = 0.25, reinicios: int = 5,
                  stagnation: int = 20, **costos) -> ResultadoOptimizacion:
    """Maximiza la utilidad(theta, datos, p, lam) moviendo una coordenada a la vez.

    max_evaluaciones  presupuesto total de evaluaciones de la funcion objetivo
    paso              fraccion del ancho de la coordenada que se mueve en cada intento
    reinicios         numero maximo de reinicios por estancamiento
    stagnation        iteraciones sin mejora antes de reiniciar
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

    sin_mejora = 0
    reinicios_usados = 0

    while evaluador.n_evaluaciones < max_evaluaciones:
        # Steepest ascent: prueba las 5 coordenadas y quédate con la mejor
        mejor_vecino = None
        mejor_vecino_valor = valor_actual
        for i in range(n_coords):
            if evaluador.n_evaluaciones >= max_evaluaciones:
                break
            vecino = vecindad.mover_coordenada(actual, i, paso, rng)
            valor_vecino = evaluador(vecino)
            if valor_vecino > mejor_vecino_valor:
                mejor_vecino = vecino
                mejor_vecino_valor = valor_vecino

        if mejor_vecino is not None:
            actual = mejor_vecino
            valor_actual = mejor_vecino_valor
            sin_mejora = 0
            if valor_actual > mejor_valor:
                mejor_valor = valor_actual
                mejor = actual.copy()
                historial.append((evaluador.n_evaluaciones, mejor_valor))
        else:
            sin_mejora += 1
            if sin_mejora >= stagnation and reinicios_usados < reinicios:
                # Reinicio: perturbacion del optimo actual, no aleatorio del todo
                reinicios_usados += 1
                sin_mejora = 0
                actual = vecindad.perturbacion_aletoria(actual, paso, rng)
                valor_actual = evaluador(actual)
                if valor_actual > mejor_valor:
                    mejor_valor = valor_actual
                    mejor = actual.copy()
                    historial.append((evaluador.n_evaluaciones, mejor_valor))

    segundos = time.perf_counter() - inicio
    return ResultadoOptimizacion(
        theta=Theta.desde_vector(mejor),
        utilidad=float(mejor_valor),
        historial=historial,
        n_evaluaciones=evaluador.n_evaluaciones,
        segundos=segundos,
    )
