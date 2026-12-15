# Pruebas del sensor LSTM y del comparativo de sensores.
import unittest
import numpy as np
import pandas as pd
from experimentos.sensores import calidad_predictiva
from sensor.lstm import _normalizar_ventanas, _preparar


def datos(n: int = 120, semilla: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(semilla)
    pasos = rng.normal(0.0003, 0.02, size=n)
    cierre = 100 * np.exp(np.cumsum(pasos))
    indices = pd.date_range("2021-01-01", periods=n)
    return pd.DataFrame(
        {"Open": cierre * (1 + rng.normal(0, 0.001, n)),
         "High": cierre * 1.01, "Low": cierre * 0.99, "Close": cierre,
         "Volume": rng.integers(1000, 9000, n).astype(float)},
        index=indices,
    )

class PruebasPreprocesado(unittest.TestCase):
    def test_preparar_devuelve_tres_features(self):
        X = _preparar(datos(50))
        self.assertEqual(X.shape, (50, 3))

    def test_preparar_sin_high_low_volume(self):
        d = datos(50)[["Open", "Close"]]
        X = _preparar(d)
        self.assertEqual(X.shape, (50, 3))
        self.assertTrue(np.isfinite(X).all())

    def test_normalizar_ventanas_no_usa_futuro(self):
        # Cambiar el futuro no debe alterar las ventanas ya formadas
        d = datos(100, semilla=1)
        d2 = d.copy()
        d2.iloc[60:, d2.columns.get_loc("Close")] *= 3.0

        X1 = _preparar(d)
        X2 = _preparar(d2)
        V = 15
        W1 = _normalizar_ventanas(X1, V)
        W2 = _normalizar_ventanas(X2, V)

        # Las ventanas que terminan antes del dia 60 no deben cambiar
        n_antes = 60 - V + 1
        np.testing.assert_allclose(W1[:n_antes], W2[:n_antes], atol=1e-9)

    def test_normalizar_ventanas_centrada(self):
        X = _preparar(datos(80, semilla=2))
        W = _normalizar_ventanas(X, 15)
        # Cada ventana debe tener media ~0 en cada feature
        for i in range(0, len(W), 7):
            np.testing.assert_allclose(W[i].mean(axis=0), 0.0, atol=1e-8)

    def test_normalizar_ventanas_forma(self):
        X = _preparar(datos(80))
        W = _normalizar_ventanas(X, 15)
        self.assertEqual(W.shape, (80 - 15 + 1, 15, 3))

    def test_normalizar_ventanas_serie_corta(self):
        X = _preparar(datos(10))
        W = _normalizar_ventanas(X, 20)
        self.assertEqual(len(W), 0)


class PruebasCalidadPredictiva(unittest.TestCase):
    def test_senal_buena_alta_calidad(self):
        # Señal que predice perfectamente: p = 0.9 si el precio sube de t a
        # t+1, 0.1 si baja. Esa es la alineacion correcta de la interfaz.
        d = datos(200, semilla=4)
        cierre = d["Close"]
        movimiento_futuro = (cierre.shift(-1) / cierre - 1).fillna(0.0)
        p = pd.Series(np.where(movimiento_futuro > 0, 0.9, 0.1), index=d.index)
        c = calidad_predictiva(p, d)
        self.assertAlmostEqual(c["exactitud"], 1.0, places=6)
        self.assertGreater(c["auc"], 0.99)

    def test_alineacion_usa_retorno_futuro(self):
        # p[t] predecir el retorno de t-1 a t debe dar una calidad MALILLA:
        # es un dia de desfase. Con la alineacion correcta (t a t+1) da 1.0.
        d = datos(200, semilla=8)
        cierre = d["Close"]
        # Retardo de un dia: p[t] = movimiento de t-1 a t
        movimiento_lag1 = cierre.pct_change().fillna(0.0)
        p_desfasada = pd.Series(
            np.where(movimiento_lag1 > 0, 0.9, 0.1), index=d.index)
        c = calidad_predictiva(p_desfasada, d)
        # Con la alineacion correcta esta senal no vale: no es la que dice
        # predecir, asi que la exactitud debe ser baja.
        self.assertLess(c["exactitud"], 0.6)

    def test_senal_aleatoria_baja_calidad(self):
        d = datos(200, semilla=5)
        rng = np.random.default_rng(0)
        p = pd.Series(rng.uniform(0.2, 0.8, len(d)), index=d.index)
        c = calidad_predictiva(p, d)
        self.assertLess(c["exactitud"], 0.65)
        self.assertLess(c["auc"], 0.65)

    def test_senal_constante(self):
        d = datos(100, semilla=6)
        p = pd.Series(0.5, index=d.index)
        c = calidad_predictiva(p, d)
        self.assertEqual(c["n"], 0)
        self.assertTrue(np.isnan(c["exactitud"]))

    def test_pocos_datos_no_falla(self):
        d = datos(5, semilla=7)
        p = pd.Series(0.6, index=d.index)
        c = calidad_predictiva(p, d)
        self.assertTrue(np.isnan(c["exactitud"]) or c["exactitud"] >= 0)


if __name__ == "__main__":
    unittest.main()
