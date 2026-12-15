# Algoritmo Genetico: Poblacion de vectores de parametros, seleccion por
# torneo, crossover y mutacion, con elitismo.
#
# El presupuesto se descuenta en cada evaluacion, no en cada generacion,
# para que el AG no gaste su presupuesto solo en evaluar.
#
# La poblacion inicial se centra en el punto medio del espacio de busqueda
# (igual que HC y SA) y se dispersa alrededor con amplitud creciente, en vez
# de ser completamente aleatoria.
import time

import numpy as np
import pandas as pd

from agente.agente import LIMITES, Theta
from optimizadores.base import Evaluador, ResultadoOptimizacion
# Se importa el modulo con `import ... as ...` (no `from ... import nombre`):
# durante la inicializacion del paquete, `optimizadores.vecindad` puede estar
# a medio cargar en sys.modules y `from optimizadores.vecindad import recorte`
# falla con ImportError porque el atributo aun no existe. Importando el
# modulo completo, sus atributos se resuelven en tiempo de uso.
import optimizadores.vecindad as vecindad


def genetico(datos: pd.DataFrame, p: pd.Series, lam: float = 1.0,
             max_evaluaciones: int = 5000, semilla: int = 0,
             tam_poblacion: int = 40, elitismo: int = 2,
             prob_crossover: float = 0.9, prob_mutacion: float = 0.2,
             magnitud_mutacion: float = 0.1,
             prob_reset: float = 0.1, **costos) -> ResultadoOptimizacion:
    """ Maximiza la utilidad(theta, datos, p, lam) con un algoritmo genetico.

    max_evaluaciones: presupuesto total de evaluaciones de la funcion objetivo
    tam_poblacion: numero de individuos por generacion
    elitismo: numero de mejores que pasan intactos a la siguiente generacion
    prob_crossover: probabilidad de aplicar crossover a un par
    prob_mutacion: probabilidad de mutar cada coordenada de un hijo
    magnitud_mutacion: desviacion de la mutacion, en fracciones del ancho
    prob_reset: probabilidad de generar un hijo aleatorio en vez de crossover
    """
    rng = np.random.default_rng(semilla)
    evaluador = Evaluador(datos, p, lam=lam, **costos)
    inicio = time.perf_counter()

    # Poblacion inicial: el primer individuo parte del CENTRO del espacio de
    # busqueda, igual que HC y SA, y el resto se genera alrededor de el con
    # amplitud creciente. Antes era totalmente aleatoria, lo que hacia que el
    # AG no exploitara la misma region inicial que los otros dos metodos.
    centro = np.array([(LIMITES[i, 0] + LIMITES[i, 1]) / 2
                       for i in range(LIMITES.shape[0])])
    poblacion = [centro.copy()]
    for k in range(1, tam_poblacion):
        # La amplitud crece con la posicion: el primero esta pegado al centro
        amplitud = 0.25 * (k / max(tam_poblacion - 1, 1))
        offset = rng.normal(0.0, 1.0, size=centro.shape) * amplitud * vecindad.ANCHOS
        poblacion.append(vecindad.recortar(centro + offset))
    valores = [evaluador(ind) for ind in poblacion]

    # El mejor global:
    idx_mejor = int(np.argmax(valores))
    mejor = poblacion[idx_mejor].copy()
    mejor_valor = valores[idx_mejor]
    historial = [(evaluador.n_evaluaciones, mejor_valor)]

    while evaluador.n_evaluaciones < max_evaluaciones:
        # Seleccion por torneo: no depende del signo de U, que puede ser negativo
        hijos = []
        for _ in range(tam_poblacion - elitismo):
            if evaluador.n_evaluaciones >= max_evaluaciones:
                break
            padre_a= _seleccionar(poblacion, valores, rng)
            padre_b = _seleccionar(poblacion, valores, rng)

            if rng.random() < prob_reset:
                hijo = vecindad.uniforme_en_limites(rng)
            else:
                if rng.random() < prob_crossover:
                    crossover = (vecindad.crossover_un_punto if rng.random() < 0.5
                                 else vecindad.crossover_blend)
                    hijo = crossover(padre_a, padre_b, rng)
                else:
                    hijo = padre_a.copy()
                hijo = vecindad.mutar(hijo, magnitud_mutacion, prob_mutacion, rng)
            hijos.append(hijo)

        # Elitismo: los mejores pasan intactos y su fitness ya se conoce, asi que no se vuelve a evaluar
        orden = np.argsort(valores)[::-1]
        elite = [poblacion[i] for i in orden[:elitismo]]
        elite_valores = [valores[i] for i in orden[:elitismo]]

        valores_hijos = [evaluador(hijo) for hijo in hijos]
        poblacion = elite + hijos
        valores = elite_valores + valores_hijos

        idx_mejor = int(np.argmax(valores))
        if valores[idx_mejor] > mejor_valor:
            mejor_valor = valores[idx_mejor]
            mejor = poblacion[idx_mejor].copy()
            historial.append((evaluador.n_evaluaciones, mejor_valor))

    segundos = time.perf_counter() - inicio
    return ResultadoOptimizacion(
        theta=Theta.desde_vector(mejor),
        utilidad=float(mejor_valor),
        historial=historial,
        n_evaluaciones=evaluador.n_evaluaciones,
        segundos=segundos,
    )


def _seleccionar(poblacion, valores, rng, k: int = 3):
    # Seleccion por torneo de tamano k. Devuelve un individuo
    candidatos = rng.integers(0, len(poblacion), size=k)
    mejor = candidatos[0]
    for c in candidatos[1:]:
        if valores[c] > valores[mejor]:
            mejor = c
    return poblacion[mejor]