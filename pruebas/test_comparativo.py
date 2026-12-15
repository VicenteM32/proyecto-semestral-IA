# Pruebas del split y del experimento comparativo.
import io
import unittest
from contextlib import redirect_stdout
from datetime import timedelta

import numpy as np
import pandas as pd

from datos.particiones import Particion, particionar
from experimentos.comparar import (METODOS, Corrida, Evaluacion, tabla_parametros,
                                   tabla_resumen)
from sensor.base import sensor

FECHAS = pd.date_range("2020-01-01", periods=300)
RNG = np.random.default_rng(11)
PRECIOS = 100 * np.exp(np.cumsum(RNG.normal(0.0002, 0.03, size=len(FECHAS))))
DATOS = pd.DataFrame(
    {"Open": PRECIOS * (1 + RNG.normal(0, 0.002, len(FECHAS))),
     "Close": PRECIOS,
     "High": PRECIOS * 1.01,
     "Low": PRECIOS * 0.99,
     "Volume": RNG.integers(1000, 5000, len(FECHAS))},
    index=FECHAS,
)


class PruebasParticiones(unittest.TestCase):
    def test_particiones_no_se_solapan(self):
        p = particionar(DATOS)
        self.assertEqual(len(p.train), 180)
        self.assertEqual(len(p.validacion), 60)
        self.assertEqual(len(p.test), 60)
        self.assertEqual(len(p.train) + len(p.validacion) + len(p.test), len(DATOS))

    def test_particiones_son_contiguas_y_ordenadas(self):
        p = particionar(DATOS)
        # El final de train es el dia anterior al inicio de validacion.
        # Se usa datetime.timedelta y no pd.Timedelta: con numpy 2.x,
        # pd.Timedelta(days=1) emite un DeprecationWarning.
        self.assertEqual(p.train.index[-1],
                         p.validacion.index[0] - timedelta(days=1))
        self.assertEqual(p.validacion.index[-1],
                         p.test.index[0] - timedelta(days=1))

    def test_train_precede_a_test(self):
        # Sin look-ahead: todo el train es anterior al test
        p = particionar(DATOS)
        self.assertLess(p.train.index[-1], p.test.index[0])
        self.assertLess(p.validacion.index[-1], p.test.index[0])

    def test_proporciones_invalidas(self):
        with self.assertRaises(ValueError):
            particionar(DATOS, prop_train=0.0)
        with self.assertRaises(ValueError):
            particionar(DATOS, prop_train=1.5)
        with self.assertRaises(ValueError):
            particionar(DATOS, prop_train=0.6, prop_validacion=0.5)
        with self.assertRaises(ValueError):
            particionar(DATOS, prop_validacion=-0.1)

    def test_resumen_texto(self):
        p = particionar(DATOS)
        texto = p.resumen()
        self.assertIn("train", texto)
        self.assertIn("validacion", texto)
        self.assertIn("test", texto)

    def test_particion_vacia_no_rompe(self):
        p = Particion(train=DATOS, validacion=DATOS.iloc[:0], test=DATOS.iloc[:0])
        texto = p.resumen()
        self.assertIn("vacio", texto)


class PruebasComparativo(unittest.TestCase):
    def test_metodos_definidos(self):
        self.assertEqual(set(METODOS), {"Hill Climbing", "Simulated Annealing",
                                        "Algoritmo Genetico"})
        for fn in METODOS.values():
            self.assertTrue(callable(fn))

    def test_todos_comparten_firma(self):
        # Todos deben aceptar los mismos argumentos basicos
        for fn in METODOS.values():
            with self.subTest(metodo=fn.__name__):
                r = fn(DATOS.iloc[:150], sensor(DATOS.iloc[:150]),
                       max_evaluaciones=100, semilla=1)
                self.assertGreater(r.n_evaluaciones, 0)
                self.assertGreater(r.segundos, 0)

    def test_tabla_parametros(self):
        # Estructura de la tabla con Corridas fabricated
        from agente.agente import Theta
        corridas = [Corrida(metodo=m, semilla=0, theta=Theta(), utilidad=1.0,
                            n_evaluaciones=100, segundos=1.0)
                    for m in METODOS]
        tabla = tabla_parametros({"mejores": {m: c for m, c in zip(METODOS, corridas)}})
        self.assertEqual(len(tabla), 3)
        for columna in ("metodo", "compra", "venta", "stop_loss", "take_profit",
                        "fraccion"):
            self.assertIn(columna, tabla.columns)

    def test_tabla_resumen_agrega(self):
        from agente.agente import Theta
        evals = []
        for m in METODOS:
            for c in ("train", "validacion", "test"):
                evals.append(Evaluacion(metodo=m, conjunto=c, utilidad=1.0,
                                        sharpe=1.0, mdd=0.1, retorno=0.2, compras=10))
        tabla = tabla_resumen({"evaluaciones": evals})
        self.assertEqual(len(tabla), len(METODOS) * 3)
        self.assertIn("U media", tabla.columns)


class PruebasDemo(unittest.TestCase):
    def test_demo_no_se_ejecuta_al_importar(self):
        # Importar el modulo no debe correr el backtest ni imprimir nada:
        # el codigo va dentro de main() y se llama solo con __main__.
        import importlib

        import experimentos.demo as demo

        buffer = io.StringIO()
        with redirect_stdout(buffer):
            importlib.reload(demo)
        self.assertEqual(buffer.getvalue(), "")

    def test_demo_tiene_main(self):
        from experimentos import demo
        self.assertTrue(callable(demo.main))


if __name__ == "__main__":
    unittest.main()
