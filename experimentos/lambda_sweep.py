"""Barrido de lambda: como cambia el balance Sharpe - lambda * MDD.

lambda pesa el max drawdown contra el Sharpe en la funcion de utilidad.
Valores altos priorizan sobrevivir; valores bajos priorizan rentabilidad.
Ademas calcula intervalos de confianza (bootstrap) para no leer ruido.

    python -m experimentos.lambda_sweep
    python -m experimentos.lambda_sweep --semillas 10 --evaluaciones 5000
"""
import argparse

import numpy as np
import pandas as pd

from datos.particiones import particion_por_defecto
from experimentos.comparar import METODOS
from experimentos.estadistica import bootstrap_diferencia, bootstrap_media
from optimizadores import annealing, genetico, hill_climbing
from sensor.base import sensor
from simulador.simulador import simular
from simulador.utilidad import max_drawdown, sharpe, utilidad

# Valores de lambda a explorar.
LAMBDAS = (0.0, 0.25, 0.5, 1.0, 2.0, 4.0)


def barrido_lambda(particion, lambdas=LAMBDAS, max_evaluaciones=5000,
                   semillas=5, verbose=True) -> dict:
    """Optimiza para cada lambda y mide el resultado en train/validacion/test.

    Cada optimizador se ejecuta de nuevo para cada lambda, porque lambda
    cambia la funcion objetivo: un theta optimo para lambda=1 no lo es para
    lambda=4.

    Devuelve:
      resultados  DataFrame con una fila por (metodo, lambda, conjunto)
      detalle    lista de Corrida por (metodo, lambda, semilla)
      ic         DataFrame con intervalos de confianza por (metodo, lambda, conjunto)
    """
    p_train = sensor(particion.train)
    p_validacion = sensor(particion.validacion)
    p_test = sensor(particion.test)

    filas = []
    detalle = []
    valores_por_celda = {}

    for lam in lambdas:
        if verbose:
            print(f"\nlambda = {lam}")
        for metodo, fn in METODOS.items():
            for semilla in range(semillas):
                r = fn(particion.train, p_train, lam=lam,
                       max_evaluaciones=max_evaluaciones, semilla=semilla)
                detalle.append({
                    "metodo": metodo, "lambda": lam, "semilla": semilla,
                    "theta": r.theta, "utilidad": r.utilidad,
                    "n_evaluaciones": r.n_evaluaciones, "segundos": r.segundos,
                })

            # Evalua la mejor corrida de este (metodo, lambda) en los 3 conjuntos
            cors = [d for d in detalle if d["metodo"] == metodo and d["lambda"] == lam]
            mejor = max(cors, key=lambda c: c["utilidad"])
            theta = mejor["theta"]

            # Cada semilla aporta una fila por conjunto, para que los
            # intervalos de confianza se calculen sobre n = semillas y no
            # sobre el unico theta ganador.
            for c in cors:
                for conjunto, datos, p in (("train", particion.train, p_train),
                                           ("validacion", particion.validacion, p_validacion),
                                           ("test", particion.test, p_test)):
                    res = simular(datos, p, c["theta"])
                    fila = {
                        "metodo": metodo,
                        "lambda": lam,
                        "conjunto": conjunto,
                        "semilla": c["semilla"],
                        "utilidad": utilidad(c["theta"], datos, p, lam=lam),
                        "sharpe": sharpe(res.capital),
                        "mdd": max_drawdown(res.capital),
                        "retorno": float(res.capital.iloc[-1] - 1),
                        "compras": res.compras,
                        "es_mejor": c is mejor,
                    }
                    filas.append(fila)
                    clave = (metodo, lam, conjunto)
                    valores_por_celda.setdefault(clave, []).append(fila["utilidad"])

            if verbose:
                u_tr = valores_por_celda[(metodo, lam, "train")][-1]
                print(f"  {metodo:22s} U_train(ultima semilla)={u_tr:+.4f} "
                      f"mejor={mejor['utilidad']:+.4f}")

    resultados = pd.DataFrame(filas)

    # Intervalos de confianza por celda
    filas_ic = []
    for (metodo, lam, conjunto), valores in valores_por_celda.items():
        media, inf, sup = bootstrap_media(valores)
        filas_ic.append({
            "metodo": metodo, "lambda": lam, "conjunto": conjunto,
            "media": media, "inferior": inf, "superior": sup,
            "n": len(valores),
        })
    ic = pd.DataFrame(filas_ic)

    return {"resultados": resultados, "detalle": detalle, "ic": ic,
            "valores": valores_por_celda}


def tabla_resumen_lambda(resultados: dict) -> pd.DataFrame:
    """Resumen por lambda: promedio de los tres metodos en cada conjunto."""
    res = resultados["resultados"]
    filas = []
    for lam in sorted(res["lambda"].unique()):
        for conjunto in ("train", "validacion", "test"):
            sub = res[(res["lambda"] == lam) & (res["conjunto"] == conjunto)]
            if len(sub) == 0:
                continue
            filas.append({
                "lambda": lam,
                "conjunto": conjunto,
                "U": sub["utilidad"].mean(),
                "Sharpe": sub["sharpe"].mean(),
                "MDD": sub["mdd"].mean(),
                "Retorno": sub["retorno"].mean(),
                "Compras": sub["compras"].mean(),
            })
    return pd.DataFrame(filas)


def tabla_mejor_theta(resultados: dict) -> pd.DataFrame:
    """Resultado del theta ganador de cada (metodo, lambda).

    Es la cifra que se cita en el informe: el mejor theta de cada metodo
    para cada lambda, con sus metricas en los tres conjuntos.
    """
    res = resultados["resultados"]
    mejores = res[res["es_mejor"]]
    filas = []
    for _, r in mejores.iterrows():
        filas.append({
            "metodo": r["metodo"],
            "lambda": r["lambda"],
            "conjunto": r["conjunto"],
            "U": r["utilidad"],
            "Sharpe": r["sharpe"],
            "MDD": r["mdd"],
            "Retorno": r["retorno"],
            "Compras": r["compras"],
        })
    return pd.DataFrame(filas)


def comparar_metodos(resultados: dict, conjunto="test") -> pd.DataFrame:
    """Diferencias entre metodos con bootstrap, para saber si son ruido."""
    filas = []
    for lam in sorted(resultados["resultados"]["lambda"].unique()):
        metodos = list(METODOS)
        for i, m1 in enumerate(metodos):
            for m2 in metodos[i + 1:]:
                v1 = resultados["valores"].get((m1, lam, conjunto), [])
                v2 = resultados["valores"].get((m2, lam, conjunto), [])
                if not v1 or not v2:
                    continue
                d = bootstrap_diferencia(v1, v2)
                filas.append({
                    "lambda": lam,
                    "conjunto": conjunto,
                    "metodo A": m1,
                    "metodo B": m2,
                    "dif U": d["diferencia"],
                    "IC inf": d["inferior"],
                    "IC sup": d["superior"],
                    "significativo": d["significativo"],
                })
    return pd.DataFrame(filas)


def graficar_lambda(resultados: dict, ruta=None) -> str:
    """Utilidad en test frente a lambda, por metodo."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    res = resultados["resultados"]
    test = res[res["conjunto"] == "test"]
    fig, ax = plt.subplots(figsize=(9, 5.5))
    for metodo in METODOS:
        sub = test[test["metodo"] == metodo].groupby("lambda")["utilidad"].mean()
        ax.plot(sub.index, sub.values, marker="o", linewidth=2, label=metodo)
    ax.set_xlabel("lambda (peso del max drawdown)")
    ax.set_ylabel("Utilidad U en test")
    ax.set_title("Sensibilidad de la utilidad a lambda (test)")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()

    if ruta is None:
        from experimentos.comparar import CARPETA_GRAFICOS
        CARPETA_GRAFICOS.mkdir(parents=True, exist_ok=True)
        ruta = str(CARPETA_GRAFICOS / "lambda_sweep.png")
    fig.savefig(ruta, dpi=140)
    plt.close(fig)
    return ruta


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluaciones", type=int, default=5000)
    parser.add_argument("--semillas", type=int, default=5)
    parser.add_argument("--lambdas", type=float, nargs="+", default=list(LAMBDAS))
    parser.add_argument("--graficos", action="store_true")
    args = parser.parse_args()

    particion = particion_por_defecto()
    print("Particiones:")
    print(particion.resumen())

    resultados = barrido_lambda(particion, lambdas=tuple(args.lambdas),
                                 max_evaluaciones=args.evaluaciones,
                                 semillas=args.semillas)

    print("\nResumen por lambda (promedio de los 3 metodos y las semillas):")
    print(tabla_resumen_lambda(resultados).to_string(index=False,
                                                     float_format=lambda x: f"{x:.4f}"))

    print("\nMejor theta de cada metodo y lambda (utilidad por conjunto):")
    mt = tabla_mejor_theta(resultados)
    pivote = mt.pivot_table(index=["metodo", "lambda"], columns="conjunto",
                             values="U")
    print(pivote.to_string(float_format=lambda x: f"{x:+.4f}"))

    print("\nIntervalos de confianza del 95 % (utilidad en test):")
    ic = resultados["ic"]
    ic_test = ic[ic["conjunto"] == "test"].copy()
    ic_test["IC 95%"] = (ic_test["inferior"].map(lambda x: f"{x:+.3f}") + ", "
                         + ic_test["superior"].map(lambda x: f"{x:+.3f}"))
    print(ic_test[["metodo", "lambda", "media", "IC 95%", "n"]].to_string(
        index=False, float_format=lambda x: f"{x:.4f}"))

    print("\nDiferencias entre metodos en test (bootstrap, 10000 muestras):")
    print(comparar_metodos(resultados, "test").to_string(
        index=False, float_format=lambda x: f"{x:+.4f}"))

    if args.graficos:
        print(f"\nGrafico: {graficar_lambda(resultados)}")


if __name__ == "__main__":
    main()
