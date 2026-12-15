"""Compara Hill Climbing, Simulated Annealing y Algoritmo Genetico.

Los tres reciben el mismo presupuesto de evaluaciones y la misma semilla, para
que la comparacion sea justa. Cada uno se optimiza SOLO sobre el train; la
validacion y el test se usan despues, sin volver a optimizar.

    python -m experimentos.comparar
    python -m experimentos.comparar --evaluaciones 10000 --semillas 5 --lam 1.0
"""
import argparse
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from agente.agente import Theta
from datos.particiones import Particion, particion_por_defecto
from optimizadores import annealing, genetico, hill_climbing
from sensor.base import sensor
from simulador.simulador import simular
from simulador.utilidad import max_drawdown, sharpe, utilidad

# Carpeta donde se guardan los graficos.
CARPETA_GRAFICOS = Path(__file__).resolve().parent.parent / "resultados"

# Nombre -> funcion. Todos comparten la misma firma.
METODOS = {
    "Hill Climbing": hill_climbing,
    "Simulated Annealing": annealing,
    "Algoritmo Genetico": genetico,
}


@dataclass
class Corrida:
    """Resultado de un optimizador en una semilla."""

    metodo: str
    semilla: int
    theta: Theta
    utilidad: float
    n_evaluaciones: int
    segundos: float
    historial: list = field(default_factory=list)


@dataclass
class Evaluacion:
    """Metricas de un theta sobre un conjunto de datos."""

    metodo: str
    conjunto: str
    utilidad: float
    sharpe: float
    mdd: float
    retorno: float
    compras: int


def optimizar(metodo: str, fn, train: pd.DataFrame, p_train: pd.Series,
              max_evaluaciones: int, semilla: int, lam: float) -> Corrida:
    """Ejecuta un optimizador sobre el train."""
    resultado = fn(train, p_train, lam=lam,
                   max_evaluaciones=max_evaluaciones, semilla=semilla)
    return Corrida(
        metodo=metodo,
        semilla=semilla,
        theta=resultado.theta,
        utilidad=resultado.utilidad,
        n_evaluaciones=resultado.n_evaluaciones,
        segundos=resultado.segundos,
        historial=resultado.historial,
    )


def evaluar_theta(theta: Theta, metodo: str, conjunto: str,
                  datos: pd.DataFrame, p: pd.Series, lam: float) -> Evaluacion:
    """Mide un theta sobre un conjunto de datos."""
    res = simular(datos, p, theta)
    return Evaluacion(
        metodo=metodo,
        conjunto=conjunto,
        utilidad=utilidad(theta, datos, p, lam=lam),
        sharpe=sharpe(res.capital),
        mdd=max_drawdown(res.capital),
        retorno=float(res.capital.iloc[-1] - 1),
        compras=res.compras,
    )


def ejecutar(particion: Particion, max_evaluaciones: int = 5000,
             semillas: int = 3, lam: float = 1.0, verbose: bool = True) -> dict:
    """Corre los tres metodos con varias semillas y devuelve todo.

    Devuelve un dict con:
      corridas     lista de Corrida (una por metodo y semilla)
      evaluaciones lista de Evaluacion (train, validacion y test)
      curvas       dict metodo -> DataFrame de la curva de convergencia media
      mejores      dict metodo -> Corrida con la mejor utilidad en train
    """
    p_train = sensor(particion.train)
    p_validacion = sensor(particion.validacion)
    p_test = sensor(particion.test)

    corridas: list = []
    for metodo, fn in METODOS.items():
        for semilla in range(semillas):
            t0 = time.perf_counter()
            c = optimizar(metodo, fn, particion.train, p_train,
                          max_evaluaciones, semilla, lam)
            if verbose:
                print(f"  {metodo:22s} semilla {semilla}: "
                      f"U={c.utilidad:+.4f}  ({c.n_evaluaciones} evals, "
                      f"{time.perf_counter() - t0:.1f}s)")
            corridas.append(c)

    # Evaluacion de cada corrida en los tres conjuntos
    evaluaciones: list = []
    for c in corridas:
        evaluaciones.append(evaluar_theta(c.theta, c.metodo, "train",
                                           particion.train, p_train, lam))
        evaluaciones.append(evaluar_theta(c.theta, c.metodo, "validacion",
                                           particion.validacion, p_validacion, lam))
        evaluaciones.append(evaluar_theta(c.theta, c.metodo, "test",
                                           particion.test, p_test, lam))

    # Mejor corrida por metodo segun utilidad en train
    mejores = {}
    for metodo in METODOS:
        candidatas = [c for c in corridas if c.metodo == metodo]
        mejores[metodo] = max(candidatas, key=lambda c: c.utilidad)

    # Curva de convergencia media por metodo, reindexada al presupuesto comun
    curvas = {}
    for metodo in METODOS:
        series = []
        for c in corridas:
            if c.metodo != metodo:
                continue
            s = pd.Series([u for _, u in c.historial],
                          index=[n for n, _ in c.historial], dtype=float)
            s = s.groupby(level=0).max()
            series.append(s.reindex(s.index.union(range(1, max_evaluaciones + 1)),
                                    method="ffill").interpolate(limit_direction="both"))
        if series:
            df = pd.concat(series, axis=1)
            df.columns = [f"semilla {i}" for i in range(len(series))]
            curvas[metodo] = df

    return {
        "corridas": corridas,
        "evaluaciones": evaluaciones,
        "curvas": curvas,
        "mejores": mejores,
    }


def tabla_resumen(resultados: dict) -> pd.DataFrame:
    """Tabla de resultados sobre validacion y test, con media y desviacion."""
    filas = []
    for metodo in METODOS:
        for conjunto in ("train", "validacion", "test"):
            evals = [e for e in resultados["evaluaciones"]
                     if e.metodo == metodo and e.conjunto == conjunto]
            if not evals:
                continue
            u = np.array([e.utilidad for e in evals])
            s = np.array([e.sharpe for e in evals])
            m = np.array([e.mdd for e in evals])
            r = np.array([e.retorno for e in evals])
            c = np.array([e.compras for e in evals])
            filas.append({
                "metodo": metodo,
                "conjunto": conjunto,
                "U media": u.mean(),
                "U std": u.std(ddof=1) if len(u) > 1 else 0.0,
                "Sharpe": s.mean(),
                "MDD": m.mean(),
                "Retorno": r.mean(),
                "Compras": c.mean(),
            })
    return pd.DataFrame(filas)


def tabla_parametros(resultados: dict) -> pd.DataFrame:
    """Theta elegido por cada metodo (el de mejor corrida en train)."""
    filas = []
    for metodo, c in resultados["mejores"].items():
        filas.append({
            "metodo": metodo,
            "compra": c.theta.compra,
            "venta": c.theta.venta,
            "stop_loss": c.theta.stop_loss,
            "take_profit": c.theta.take_profit,
            "fraccion": c.theta.fraccion,
            "U train": c.utilidad,
        })
    return pd.DataFrame(filas)


def graficar_curvas(resultados: dict, ruta: str = None) -> str:
    """Dibuja la curva de convergencia de los tres metodos."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(9, 5.5))
    for metodo, df in resultados["curvas"].items():
        media = df.mean(axis=1)
        ax.plot(media.index, media.values, label=metodo, linewidth=2)
        if df.shape[1] > 1:
            ax.fill_between(media.index, df.min(axis=1), df.max(axis=1),
                            alpha=0.15)
    ax.set_xlabel("Numero de evaluaciones")
    ax.set_ylabel("Utilidad U")
    ax.set_title("Convergencia de los optimizadores (train)")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()

    if ruta is None:
        CARPETA_GRAFICOS.mkdir(parents=True, exist_ok=True)
        ruta = str(CARPETA_GRAFICOS / "curvas_convergencia.png")
    fig.savefig(ruta, dpi=140)
    plt.close(fig)
    return ruta


def graficar_equity(resultados: dict, particion: Particion, ruta: str = None) -> str:
    """Dibuja la curva de capital en test de cada metodo."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    p_test = sensor(particion.test)
    fig, ax = plt.subplots(figsize=(9, 5.5))
    for metodo, c in resultados["mejores"].items():
        res = simular(particion.test, p_test, c.theta)
        ax.plot(res.capital.index, res.capital.values, label=metodo, linewidth=2)
    # Referencia: buy and hold
    bh = particion.test["Close"] / particion.test["Close"].iloc[0]
    ax.plot(bh.index, bh.values, label="Buy and hold", linestyle="--",
            color="gray", linewidth=1.5)
    ax.set_xlabel("Fecha")
    ax.set_ylabel("Capital (inicial = 1.0)")
    ax.set_title("Curva de capital en test")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()

    if ruta is None:
        CARPETA_GRAFICOS.mkdir(parents=True, exist_ok=True)
        ruta = str(CARPETA_GRAFICOS / "curvas_test.png")
    fig.savefig(ruta, dpi=140)
    plt.close(fig)
    return ruta


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluaciones", type=int, default=5000)
    parser.add_argument("--semillas", type=int, default=3)
    parser.add_argument("--lam", type=float, default=1.0)
    parser.add_argument("--graficos", action="store_true",
                        help="Guarda las curvas en PNG")
    args = parser.parse_args()

    particion = particion_por_defecto()
    print("Particiones:")
    print(particion.resumen())
    print(f"\nOptimizando con {args.evaluaciones} evaluaciones, "
          f"{args.semillas} semillas, lambda={args.lam}")

    resultados = ejecutar(particion, max_evaluaciones=args.evaluaciones,
                          semillas=args.semillas, lam=args.lam)

    print("\nParametros encontrados (mejor corrida en train):")
    print(tabla_parametros(resultados).to_string(index=False,
                                                  float_format=lambda x: f"{x:.4f}"))

    print("\nResultados por conjunto (media de las semillas):")
    print(tabla_resumen(resultados).to_string(index=False,
                                              float_format=lambda x: f"{x:.4f}"))

    print("\nTiempo y evaluaciones (media de las semillas):")
    filas = []
    for metodo in METODOS:
        cs = [c for c in resultados["corridas"] if c.metodo == metodo]
        filas.append({
            "metodo": metodo,
            "evaluaciones": np.mean([c.n_evaluaciones for c in cs]),
            "segundos": np.mean([c.segundos for c in cs]),
        })
    print(pd.DataFrame(filas).to_string(index=False,
                                         float_format=lambda x: f"{x:.2f}"))

    if args.graficos:
        print(f"\nGrafico 1: {graficar_curvas(resultados)}")
        print(f"Grafico 2: {graficar_equity(resultados, particion)}")


if __name__ == "__main__":
    main()
