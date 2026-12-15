"""Particion de los datos en train, validacion y test.

El split es por fecha (no aleatorio) porque es una serie temporal: los datos
futuros no pueden entrar en el entrenamiento. El test es el ultimo 20 % y no
debe tocarse hasta la evaluacion final.

    python -m datos.particiones
"""
from dataclasses import dataclass

import pandas as pd

from datos.descargar import cargar

# Proporciones por defecto: 60 % train, 20 % validacion, 20 % test.
PROP_TRAIN = 0.60
PROP_VALIDACION = 0.20
PROP_TEST = 0.20


@dataclass
class Particion:
    """Tres subconjuntos de datos con sus senales."""

    train: pd.DataFrame
    validacion: pd.DataFrame
    test: pd.DataFrame

    def resumen(self) -> str:
        lineas = []
        for nombre, df in (("train", self.train), ("validacion", self.validacion),
                           ("test", self.test)):
            if len(df) == 0:
                lineas.append(f"{nombre:11s} (vacio)")
            else:
                lineas.append(f"{nombre:11s} {df.index[0].date()} -> {df.index[-1].date()} "
                              f"({len(df)} dias)")
        return "\n".join(lineas)


def particionar(datos: pd.DataFrame,
                prop_train: float = PROP_TRAIN,
                prop_validacion: float = PROP_VALIDACION) -> Particion:
    """Corta la serie en train, validacion y test por fecha.

    prop_train + prop_validacion debe ser menor que 1; el resto es el test.
    """
    if not 0 < prop_train < 1:
        raise ValueError("prop_train debe estar entre 0 y 1")
    if not 0 <= prop_validacion < 1:
        raise ValueError("prop_validacion debe estar entre 0 y 1")
    if prop_train + prop_validacion >= 1:
        raise ValueError("train + validacion no puede llegar a 1")

    n = len(datos)
    corte_train = int(n * prop_train)
    corte_validacion = corte_train + int(n * prop_validacion)
    return Particion(
        train=datos.iloc[:corte_train],
        validacion=datos.iloc[corte_train:corte_validacion],
        test=datos.iloc[corte_validacion:],
    )


def particion_por_defecto() -> Particion:
    """Particion del dataset completo descargado."""
    return particionar(cargar())


if __name__ == "__main__":
    p = particion_por_defecto()
    print(p.resumen())
