"""Optimizadores de Theta para el agente de trading.

Tres metodos metaheuristicos que comparten la misma funcion objetivo
utilidad(theta, datos, p, lam) y el mismo presupuesto medido en evaluaciones.

Este paquete exporta las FUNCIONES de optimizacion, no los modulos:
`from optimizadores import hill_climbing` da la funcion, no el archivo.

Para usar las utilidades de vecindad:
    from optimizadores import vecindad
    vecindad.mover_coordenada(...)

o, equivalentemente, despues de haber importado este paquete:
    from optimizadores.vecindad import mover_coordenada
"""
from optimizadores.base import Evaluador, ResultadoOptimizacion
from optimizadores.annealing import annealing
from optimizadores.genetico import genetico
from optimizadores.hill_climbing import hill_climbing

# `import optimizadores.vecindad as vecindad` y NO `from optimizadores
# import vecindad`: la segunda forma es un import de ATRIBUTO desde un paquete
# a medio inicializar. Si el paquete se importa por primera vez como
# `from optimizadores.vecindad import recorte`, el atributo `vecindad` todavia
# no existe en el paquete, Python deja un marcador en su lugar y nunca
# carga el modulo real: el import falla con un ImportError confuso.
import optimizadores.vecindad as vecindad

__all__ = [
    "ResultadoOptimizacion",
    "Evaluador",
    "hill_climbing",
    "annealing",
    "genetico",
    "vecindad",
]
