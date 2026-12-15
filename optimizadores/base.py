"""Contrato comun de los optimizadores.

Todos maximizan la misma funcion: utilidad(theta, datos, p, lam).
El presupuesto se mide en EVALUACIONES de la funcion objetivo, no en
iteraciones, para que la comparacion entre algoritmos sea justa.
"""
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from agente.agente import Theta
from simulador.utilidad import utilidad

# Numero maximo de coordenadas de Theta (compra, venta, stop_loss, take_profit, fraccion)
N_COORDENADAS = 5


@dataclass
class ResultadoOptimizacion:
    """Salida de un optimizador.

    historial: lista de (n_evaluaciones, mejor_utilidad) en orden creciente de
    n_evaluaciones. Sirve para dibujar la curva de convergencia.
    """
    theta: Theta
    utilidad: float
    historial: list = field(default_factory=list)
    n_evaluaciones: int = 0
    segundos: float = 0.0

    def curva(self) -> pd.Series:
        """Historial como Serie indexada por n_evaluaciones."""
        if not self.historial:
            return pd.Series(dtype=float, name="utilidad")
        return pd.Series(
            [u for _, u in self.historial],
            index=[n for n, _ in self.historial],
            name="utilidad",
        ).sort_index()


class Evaluador:
    """Envoltura de la funcion objetivo.

    Recorta SIEMPRE el vector a LIMITES antes de evaluar. Theta.a_vector()
    no recorta, asi que sin esta proteccion un optimizador podria evaluar
    parametros fuera de rango y las metricas serian invalidas.
    """

    def __init__(self, datos: pd.DataFrame, p: pd.Series, lam: float = 1.0, **costos):
        self.datos = datos
        self.p = p
        self.lam = lam
        self.costos = costos
        self.n_evaluaciones = 0
        # Rango de utilidad observado, util para escalar temperaturas y pasos
        self.minimo = float("inf")
        self.maximo = float("-inf")

    def __call__(self, vector) -> float:
        theta = Theta.desde_vector(vector)
        valor = utilidad(theta, self.datos, self.p, lam=self.lam, **self.costos)
        self.n_evaluaciones += 1
        self.minimo = min(self.minimo, valor)
        self.maximo = max(self.maximo, valor)
        return valor

    @property
    def rango_utilidad(self) -> float:
        """Amplitud de los valores de utilidad vistos. 0 si solo hubo uno."""
        if not np.isfinite(self.minimo) or not np.isfinite(self.maximo):
            return 1.0
        return max(self.maximo - self.minimo, 1e-9)

    def estimar_rango(self, rng: np.random.Generator, n_muestras: int = 30,
                       minimo: float = 0.0) -> float:
        """Estima la amplitud de la utilidad con evaluaciones aleatorias.

        Es necesario porque el rango OBSERVADO no sirve para escalar
        temperaturas al principio: tras una sola evaluacion el rango
        observado es 0, y con T = 0 el criterio de Metropolis nunca acepta un
        empeoramiento, convirtiendo el SA en un Hill Climbing.

        Se evaluan `n_muestras` vectores aleatorios dentro de los limites y se
        devuelve la amplitud observada. Esas evaluaciones consumen presupuesto,
        asi que se descuentan del total.

        minimo  amplitud minima devuelta, para no tener temperaturas de 0
        """
        import optimizadores.vecindad as vecindad

        valores = []
        for _ in range(n_muestras):
            valores.append(self(vecindad.uniforme_en_limites(rng)))
        if not valores:
            return 1.0
        amplitud = max(valores) - min(valores)
        return max(amplitud, minimo)
