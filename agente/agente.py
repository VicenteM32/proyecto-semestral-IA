from dataclasses import astuple, dataclass

import numpy as np

# Limites de cada parametro, en el mismo orden que Theta (se puede ir ajustando)
LIMITES = np.array([
    (0.50, 0.70),  # umbral de compra
    (0.30, 0.50),  # umbral de venta
    (0.01, 0.15),  # stop-loss
    (0.02, 0.30),  # take-profit
    (0.10, 1.00),  # fraccion del capital por operacion
])


@dataclass(frozen=True)
class Theta:
    compra: float = 0.55
    venta: float = 0.45
    stop_loss: float = 0.05
    take_profit: float = 0.15
    fraccion: float = 1.0

    def a_vector(self) -> np.ndarray:
        return np.array(astuple(self))

    @classmethod
    def desde_vector(cls, v) -> "Theta":
        # Recorta a LIMITES; los optimizadores trabajan con vectores
        return cls(*map(float, np.clip(v, LIMITES[:, 0], LIMITES[:, 1])))


def decidir(p: float, comprado: bool, ganancia: float, theta: Theta):
    # Devuelve "comprar", "vender" o None. `ganancia` es relativa al precio de entrad
    if not comprado:
        return "comprar" if p > theta.compra else None
    if p < theta.venta or ganancia <= -theta.stop_loss or ganancia >= theta.take_profit:
        return "vender"
    return None
