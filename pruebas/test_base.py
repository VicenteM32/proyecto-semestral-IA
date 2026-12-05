# Casos calculados a mano.  Usar python -m unittest -v
import unittest

import numpy as np
import pandas as pd

from agente.agente import LIMITES, Theta, decidir
from sensor.base import sensor
from simulador.simulador import simular
from simulador.utilidad import max_drawdown, sharpe, utilidad

FECHAS = pd.date_range("2020-01-01", periods=3)
DATOS = pd.DataFrame({"Open": [100.0, 100.0, 120.0], "Close": [100.0, 110.0, 120.0]}, index=FECHAS)
P = pd.Series([0.9, 0.1, 0.5], index=FECHAS)
THETA = Theta(stop_loss=0.15, take_profit=0.30)


class Pruebas(unittest.TestCase):
    def test_sin_costos(self):
        # Compra a 100 (apertura dia 2) y vende a 120 (apertura dia 3).
        res = simular(DATOS, P, THETA, comision=0, deslizamiento=0)
        np.testing.assert_allclose(res.capital, [1.0, 1.1, 1.2])
        self.assertEqual(res.compras, 1)

    def test_comision(self):
        res = simular(DATOS, P, THETA, comision=0.001, deslizamiento=0)
        self.assertAlmostEqual(res.capital.iloc[-1], 0.999 * 1.2 * 0.999)

    def test_fraccion(self):
        theta = Theta(stop_loss=0.15, take_profit=0.30, fraccion=0.5)
        res = simular(DATOS, P, theta, comision=0, deslizamiento=0)
        self.assertAlmostEqual(res.capital.iloc[-1], 1.1)

    def test_stop_loss_y_take_profit(self):
        self.assertEqual(decidir(0.9, True, -0.20, THETA), "vender")
        self.assertEqual(decidir(0.9, True, 0.40, THETA), "vender")
        self.assertIsNone(decidir(0.9, True, 0.10, THETA))

    def test_metricas(self):
        self.assertAlmostEqual(max_drawdown(pd.Series([1.0, 1.2, 0.9, 1.0])), 0.25)
        self.assertEqual(sharpe(pd.Series([1.0, 1.0, 1.0])), 0.0)
        # Retornos +10 % y 0 %: media 0.05, desviacion 0.1/raiz(2).
        self.assertAlmostEqual(sharpe(pd.Series([1.1, 1.1])), 0.05 / (0.1 / np.sqrt(2)) * np.sqrt(365))

    def test_sin_operaciones_se_penaliza(self):
        self.assertEqual(utilidad(THETA, DATOS, pd.Series(0.5, index=FECHAS)), -1.0)

    def test_sensor_no_usa_futuro(self):
        fechas = pd.date_range("2020-01-01", periods=200)
        datos = pd.DataFrame({"Close": 100 + np.random.default_rng(0).normal(size=200).cumsum()}, index=fechas)
        pd.testing.assert_series_equal(sensor(datos).iloc[:120], sensor(datos.iloc[:120]))

    def test_theta_respeta_limites(self):
        np.testing.assert_allclose(Theta.desde_vector([9] * 5).a_vector(), LIMITES[:, 1])


if __name__ == "__main__":
    unittest.main()
