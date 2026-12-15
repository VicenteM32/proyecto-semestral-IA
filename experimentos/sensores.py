"""Compara el sensor de medias moviles con el sensor LSTM.

El objetivo no es que la LSTM gane, sino medir si un modelo con mas capacidad
predice mejor el mercado y si eso se traduce en una utilidad mayor. Se usa el
mismo protocolo que en el comparativo de optimizadores: train / validacion /
test, y el test solo se consulta al final.

    python -m experimentos.sensores
"""
import argparse
import time

import numpy as np
import pandas as pd

from datos.particiones import particion_por_defecto
from optimizadores import genetico, hill_climbing
from sensor.base import sensor as sensor_mm
from sensor.lstm import sensor_lstm
from simulador.simulador import simular
from simulador.utilidad import max_drawdown, sharpe, utilidad

# Solo se usa un optimizador para el comparativo de sensores: aqui la
# pregunta es si el sensor cambia algo, no cual optimizador es mejor.
METODO = hill_climbing


def evaluar_sensor(nombre: str, sensor_fn, train: pd.DataFrame,
                   validacion: pd.DataFrame, test: pd.DataFrame,
                   max_evaluaciones: int = 3000, semilla: int = 0,
                   lam: float = 1.0) -> dict:
    """Optimiza sobre train con un sensor dado y evalua en los tres conjuntos."""
    t0 = time.perf_counter()
    p_train = sensor_fn(train)
    p_val = sensor_fn(validacion)
    p_test = sensor_fn(test)
    segundos_sensor = time.perf_counter() - t0

    # Calidad predictiva: correlacion entre p y el movimiento real
    calidad = calidad_predictiva(p_train, train)

    # Optimiza solo con train
    t1 = time.perf_counter()
    r = METODO(train, p_train, lam=lam, max_evaluaciones=max_evaluaciones,
               semilla=semilla)
    segundos_opt = time.perf_counter() - t1

    filas = []
    for conjunto, datos, p in (("train", train, p_train),
                               ("validacion", validacion, p_val),
                               ("test", test, p_test)):
        res = simular(datos, p, r.theta)
        filas.append({
            "sensor": nombre,
            "conjunto": conjunto,
            "utilidad": utilidad(r.theta, datos, p, lam=lam),
            "sharpe": sharpe(res.capital),
            "mdd": max_drawdown(res.capital),
            "retorno": float(res.capital.iloc[-1] - 1),
            "compras": res.compras,
        })

    return {
        "sensor": nombre,
        "filas": filas,
        "theta": r.theta,
        "calidad": calidad,
        "segundos_sensor": segundos_sensor,
        "segundos_opt": segundos_opt,
    }


def calidad_predictiva(p: pd.Series, datos: pd.DataFrame) -> dict:
    """Mide el poder predictivo de la senal.

    ALINEACION: la interfaz del sensor dice que p[t] solo usa informacion
    disponible al cierre del dia t, y el simulador ejecuta esa senal en la
    APERTURA de t+1. Por tanto p[t] es la probabilidad de que el precio suba
    de t a t+1, y hay que compararla con el retorno de t a t+1:

        retorno_futuro[t] = Close[t+1] / Close[t] - 1

    Compararla con pct_change() (retorno de t-1 a t) seria medir un dia
    desfasado: la senal no pretende predecir el movimiento que ya ocurrio.

    Se mide:
      - exactitud direccional: fraccion de dias en que el signo coincide
      - AUC aproximada: chance de que un dia positivo tenga p mayor que uno
        negativo
      - correlacion de la senal continua con el retorno futuro
    """
    cierre = datos["Close"]
    # Retorno de t a t+1: es lo que la senal p[t] intenta anticipar.
    movimiento = (cierre.shift(-1) / cierre - 1).fillna(0.0)
    # Se ignoran los dias sin senal (p == 0.5 significa "sin opinion"), los
    # dias sin movimiento (donde no hay direccion que acertar) y el ultimo
    # dia (no hay cierre siguiente).
    mascara = ((p > 0.0) & (p < 1.0) & (p != 0.5)
               & (movimiento != 0) & movimiento.notna())
    if mascara.sum() < 10:
        return {"exactitud": float("nan"), "auc": float("nan"),
                "correlacion": float("nan"), "n": int(mascara.sum())}

    p_v = p[mascara].to_numpy()
    mov = movimiento[mascara].to_numpy()

    # Exactitud direccional (predice subida con p > 0.5)
    exactitud = float(np.mean((p_v > 0.5) == (mov > 0)))

    # AUC: proporcion de pares (positivo, negativo) bien ordenados
    positivos = p_v[mov > 0]
    negativos = p_v[mov < 0]
    if len(positivos) == 0 or len(negativos) == 0:
        auc = float("nan")
    else:
        # Para cada positivo, la proporcion de negativos menores
        comparaciones = (positivos[:, None] > negativos[None, :]).mean()
        auc = float(comparaciones)

    correlacion = float(np.corrcoef(p_v, mov)[0, 1]) if len(p_v) > 2 else float("nan")

    return {"exactitud": exactitud, "auc": auc,
            "correlacion": correlacion, "n": int(mascara.sum())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluaciones", type=int, default=3000)
    parser.add_argument("--semilla", type=int, default=0)
    parser.add_argument("--lam", type=float, default=1.0)
    parser.add_argument("--ventana", type=int, default=20)
    parser.add_argument("--unidades", type=int, default=32)
    parser.add_argument("--epocas", type=int, default=3)
    parser.add_argument("--graficos", action="store_true")
    args = parser.parse_args()

    particion = particion_por_defecto()
    print("Particiones:")
    print(particion.resumen())
    print(f"\nOptimizador: {METODO.__name__}, {args.evaluaciones} evaluaciones")

    sensores = {
        "Medias moviles": sensor_mm,
        "LSTM": lambda d: sensor_lstm(d, ventana=args.ventana,
                                      unidades=args.unidades,
                                      epocas=args.epocas),
    }

    resultados = []
    for nombre, fn in sensores.items():
        print(f"\n--- {nombre} ---")
        r = evaluar_sensor(nombre, fn, particion.train, particion.validacion,
                            particion.test, max_evaluaciones=args.evaluaciones,
                            semilla=args.semilla, lam=args.lam)
        resultados.append(r)
        c = r["calidad"]
        print(f"  calidad en train: exactitud={c['exactitud']:.3f} "
              f"AUC={c['auc']:.3f} correlacion={c['correlacion']:+.4f} "
              f"(n={c['n']})")
        for f in r["filas"]:
            print(f"  {f['conjunto']:11s} U={f['utilidad']:+.4f} "
                  f"Sharpe={f['sharpe']:+.4f} "
                  f"MDD={f['mdd']:.2%} retorno={f['retorno']:+.2%} "
                  f"compras={f['compras']}")
        print(f"  tiempo: sensor={r['segundos_sensor']:.1f}s "
              f"optimizacion={r['segundos_opt']:.1f}s")

    tabla = pd.DataFrame([f for r in resultados for f in r["filas"]])
    print("\nTabla comparativa:")
    print(tabla.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    calidad = pd.DataFrame([
        {"sensor": r["sensor"], **r["calidad"]} for r in resultados])
    print("\nCalidad predictiva (train):")
    print(calidad.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    if args.graficos:
        graficar(resultados, particion)


def graficar(resultados, particion):
    """Grafico de las curvas de capital en test de cada sensor."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(9, 5.5))
    for r in resultados:
        if r["sensor"] == "Medias moviles":
            p = sensor_mm(particion.test)
        else:
            p = sensor_lstm(particion.test, ventana=20, unidades=32, epocas=3)
        res = simular(particion.test, p, r["theta"])
        ax.plot(res.capital.index, res.capital.values, label=r["sensor"],
                linewidth=2)
    bh = particion.test["Close"] / particion.test["Close"].iloc[0]
    ax.plot(bh.index, bh.values, label="Buy and hold", linestyle="--",
            color="gray", linewidth=1.5)
    ax.set_xlabel("Fecha")
    ax.set_ylabel("Capital (inicial = 1.0)")
    ax.set_title("Sensores en test")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()

    from experimentos.comparar import CARPETA_GRAFICOS
    CARPETA_GRAFICOS.mkdir(parents=True, exist_ok=True)
    ruta = str(CARPETA_GRAFICOS / "sensores_test.png")
    fig.savefig(ruta, dpi=140)
    plt.close(fig)
    print(f"\nGrafico: {ruta}")


if __name__ == "__main__":
    main()
