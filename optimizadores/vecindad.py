"""Movimientos sobre el vector de parametros de Theta.

Los 5 parametros tienen anchuras muy distintas (compra 0.20, stop_loss 0.14,
fraccion 0.90). Un paso uniforme en espacio absoluto desperdicia movimiento en
`fraccion` y casi no mueve `stop_loss`, asi que aqui cada movimiento se escala
por el ancho relativo de la coordenada.
"""
import numpy as np

from agente.agente import LIMITES

# Ancho de cada coordenada (max - min). Se usa para escalar los pasos.
ANCHOS = LIMITES[:, 1] - LIMITES[:, 0]


def recortar(v) -> np.ndarray:
    """Recorta un vector a los limites de cada coordenada."""
    v = np.asarray(v, dtype=float)
    return np.clip(v, LIMITES[:, 0], LIMITES[:, 1])


def mover_coordenada(vector, coordenada: int, magnitud: float,
                    rng: np.random.Generator) -> np.ndarray:
    """Mueve una sola coordenada en una cantidad aleatoria proporcional a su ancho.

    magnitud es una fraccion del ancho: 0.1 mueve hasta el 10 % del rango.
    """
    vector = np.asarray(vector, dtype=float).copy()
    paso = rng.uniform(-magnitud, magnitud) * ANCHOS[coordenada]
    vector[coordenada] += paso
    return recortar(vector)


def mover_aleatorio(vector, magnitud: float, rng: np.random.Generator) -> np.ndarray:
    """Mueve varias coordenadas a la vez (tipo random walk)."""
    vector = np.asarray(vector, dtype=float).copy()
    pasos = rng.uniform(-magnitud, magnitud, size=vector.shape) * ANCHOS
    return recortar(vector + pasos)


def mutar(vector, magnitud: float, prob_mutacion: float,
          rng: np.random.Generator) -> np.ndarray:
    """Mutacion gaussiana por coordenada, con una chance de resetear la coordenada.

    El reset permite escapar de un valle estrecho donde la perturbacion
    gaussiana normal no llega.
    """
    vector = np.asarray(vector, dtype=float).copy()
    for i in range(len(vector)):
        if rng.random() < prob_mutacion:
            vector[i] += rng.normal(0, magnitud) * ANCHOS[i]
            if rng.random() < 0.1:
                vector[i] = rng.uniform(LIMITES[i, 0], LIMITES[i, 1])
    return recortar(vector)


def crossover_un_punto(a, b, rng: np.random.Generator) -> np.ndarray:
    """Crossover de un punto: toma de `a` hasta el corte y de `b` despues."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    corte = rng.integers(1, len(a)) if len(a) > 1 else 1
    hijo = np.concatenate([a[:corte], b[corte:]])
    return recortar(hijo)


def crossover_blend(a, b, rng: np.random.Generator) -> np.ndarray:
    """Crossover aritmetico: mezcla lineal de los dos padres."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    peso = rng.uniform(0.0, 1.0, size=a.shape)
    return recortar(peso * a + (1 - peso) * b)


def perturbacion_aletoria(vector, magnitud: float, rng: np.random.Generator) -> np.ndarray:
    """Perturba un vector para reiniciar un hill climbing estancado."""
    return mover_aleatorio(vector, magnitud, rng)


def uniforme_en_limites(rng: np.random.Generator) -> np.ndarray:
    """Vector aleatorio dentro de los limites."""
    return rng.uniform(LIMITES[:, 0], LIMITES[:, 1])
