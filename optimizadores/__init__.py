"""Optimizadores de Theta para el agente de trading.

Tres metodos metaheuristicos que comparten la misma funcion objetivo
utilidad(theta, datos, p, lam) y el mismo presupuesto medido en evaluaciones.

Este paquete exporta las FUNCIONES de optimizacion, no los modulos:
`from optimizadores import hill_climbing` da la funcion, no el archivo.
"""
from optimizadores.base import Evaluador, ResultadoOptimizacion
from optimizadores.annealing import annealing
from optimizadores.genetico import genetico
from optimizadores.hill_climbing import hill_climbing

__all__ = [
    "ResultadoOptimizacion",
    "Evaluador",
    "hill_climbing",
    "annealing",
    "genetico",
]
