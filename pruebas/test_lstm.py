# Pruebas del sensor LSTM. Usar python -m unittest -v
import unittest
import numpy as np
import pandas as pd

from sensor.lstm import SensorLSTM, sensor_lstm

try:
    import jax  # noqa: F401
    HAY_JAX = True
except ImportError:
    HAY_JAX = False


def datos_sinteticos(n: int = 160, semilla: int = 0) -> pd.DataFrame:
    # Serie con tendencia y volatilidad, con las columnas que usa el LSTM
    rng = np.random.default_rng(semilla)
    pasos = rng.normal(0.0003, 0.02, size=n)
    cierre = 100 * np.exp(np.cumsum(pasos))
    indices = pd.date_range("2021-01-01", periods=n)
    return pd.DataFrame(
        {"Open": cierre * (1 + rng.normal(0, 0.001, n)),
         "High": cierre * 1.01,
         "Low": cierre * 0.99,
         "Close": cierre,
         "Volume": rng.integers(1000, 9000, n).astype(float)},
        index=indices,
    )

@unittest.skipUnless(HAY_JAX, "jax no esta instalado")
class PruebasSensorLSTM(unittest.TestCase):
    def test_devuelve_series_con_mismo_indice(self):
        d = datos_sinteticos()
        p = sensor_lstm(d, ventana=15, unidades=8, epocas=1)
        self.assertIsInstance(p, pd.Series)
        self.assertTrue(p.index.equals(d.index))
        self.assertEqual(len(p), len(d))

    def test_valores_en_rango_unitario(self):
        d = datos_sinteticos()
        p = sensor_lstm(d, ventana=15, unidades=8, epocas=1)
        self.assertTrue((p >= 0).all())
        self.assertTrue((p <= 1).all())

    def test_primeros_dias_sin_opinion(self):
        # Sin histórico suficiente no hay prediccion: 0.5
        d = datos_sinteticos()
        ventana = 15
        p = sensor_lstm(d, ventana=ventana, unidades=8, epocas=1)
        np.testing.assert_allclose(p.iloc[:ventana].to_numpy(), 0.5)

    def test_no_usa_futuro(self):
        # La versión con menos historial debe coincidir en la parte comun:
        # las predicciones no pueden depender de los dias posteriores.
        d = datos_sinteticos(n=200, semilla=3)
        corto = sensor_lstm(d.iloc[:120], ventana=15, unidades=8, epocas=2,
                            semilla=1)
        largo = sensor_lstm(d, ventana=15, unidades=8, epocas=2, semilla=1)
        # En la zona comun ambas deben coincidir (el walk-forward solo ve el
        # pasado, y el entrenamiento es determinista con la misma semilla).
        pd.testing.assert_series_equal(corto, largo.iloc[:120], check_names=False)

    def test_reproducible_con_misma_semilla(self):
        d = datos_sinteticos(n=120, semilla=5)
        a = sensor_lstm(d, ventana=12, unidades=8, epocas=1, semilla=7)
        b = sensor_lstm(d, ventana=12, unidades=8, epocas=1, semilla=7)
        pd.testing.assert_series_equal(a, b, check_names=False)

    def test_ventana_mas_corta_que_datos(self):
        d = datos_sinteticos(n=30)
        p = sensor_lstm(d, ventana=10, unidades=4, epocas=1)
        self.assertEqual(len(p), 30)

    def test_datos_muy_cortos_no_fallan(self):
        d = datos_sinteticos(n=8)
        p = sensor_lstm(d, ventana=20, unidades=4, epocas=1)
        self.assertEqual(len(p), 8)
        np.testing.assert_allclose(p.to_numpy(), 0.5)

    def test_predicciones_no_son_constantes(self):
        # Si el modelo colapsara, la señal no serviría de nada
        d = datos_sinteticos(n=140, semilla=9)
        p = sensor_lstm(d, ventana=15, unidades=8, epocas=2)
        cola = p.iloc[15:]
        self.assertGreater(cola.std(), 0.0)

    def test_clase_usable_directamente(self):
        d = datos_sinteticos(n=100)
        modelo = SensorLSTM(ventana=12, unidades=6, epocas=1)
        p = modelo.entrenar_y_predecir(d)
        self.assertTrue(p.index.equals(d.index))

    def test_acepta_columnas_minimas(self):
        # Solo Open y Close: el sensor debe funcionar sin High/Low/Volume
        d = datos_sinteticos(n=100)
        d = d[["Open", "Close"]]
        p = sensor_lstm(d, ventana=12, unidades=6, epocas=1)
        self.assertEqual(len(p), 100)
        self.assertTrue((p >= 0).all() and (p <= 1).all())


if __name__ == "__main__":
    unittest.main()
