"""Simulated Annealing.

Acepta soluciones peores con probabilidad exp(Delta U / T), lo que permite
escapar de minimos locales. El enfriamiento es geometrico y la temperatura se
escala con la amplitud ESTIMADA de la utilidad (se muestrea antes de empezar),
para que el algoritmo se comporte igual sea cual sea la escala de U.

Importante: si la temperatura se escalara con el rango observado tras una
sola evaluacion, ese rango seria 0 y el SA se comportaria exactamente como un
Hill Climbing (nunca aceptaria un empeoramiento).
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

    # La temperatura se escala con la amplitud de la utilidad, pero esa
    # amplitud hay que ESTIMARLA antes de empezar: el rango observado tras
    # una sola evaluacion es 0, y con T = 0 el criterio de Metropolis nunca
    # acepta un empeoramiento (el SA seria un Hill Climbing).
    # Se gastan unas cuantas evaluaciones aleatorias en estimarla; cuentan
    # contra el presupuesto.
    rango = evaluador.estimar_rango(rng, n_muestras=min(30, max_evaluaciones // 5),
                                     minimo=1e-3)

    valor_actual = evaluador(actual)

    mejor = actual.copy()
    mejor_valor = valor_actual
    historial = [(evaluador.n_evaluaciones, mejor_valor)]

    temp_ini = max(t_inicial * rango, 1e-9)
    temp_fin = max(t_final * rango, 1e-12)

    # Enfriamiento geometrico interpolado sobre el numero de iteraciones
    n_iteraciones = max(1, max_evaluaciones - evaluador.n_evaluaciones)
    cooling = (temp_fin / temp_ini) ** (1.0 / n_iteraciones)

    temperatura = temp_ini
    while evaluador.n_evaluaciones < max_evaluaciones:
        # Alterna movimiento de una coordenada y movimiento multiple
        if rng.random() < 0.5:
            candidato = vecindad.mover_coordenada(
                actual, rng.integers(0, n_coords), paso, rng)
        else:
            candidato = vecindad.mover_aleatorio(actual, paso, rng)

        valor_candidato = evaluador(candidato)
        delta = valor_candidato - valor_actual

        if delta >= 0:
            aceptar = True
        else:
            # Proteccion numerica: con temperaturas muy pequeñas, delta/T
            # puede desbordar a -inf. exp(-inf) = 0 es el limite correcto
            # (probabilidad de aceptar ~0), pero se evita la advertencia.
            with np.errstate(over="ignore", under="ignore"):
                exponente = delta / temperatura
            aceptar = exponente > -700.0 and rng.random() < np.exp(exponente)

        if aceptar:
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
