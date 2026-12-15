# Pruebas del modulo de estadistica (bootstrap e intervalos).
import unittest

import numpy as np

from experimentos.estadistica import (bootstrap_diferencia, bootstrap_media,
                                      intervalo_tradicional)


class PruebasBootstrap(unittest.TestCase):
    def test_bootstrap_media_centro_en_media(self):
        rng = np.random.default_rng(0)
        valores = rng.normal(5.0, 2.0, size=200)
        media, inf, sup = bootstrap_media(valores)
        self.assertAlmostEqual(media, valores.mean(), places=10)
        self.assertLess(inf, media)
        self.assertGreater(sup, media)

    def test_bootstrap_contiene_la_media(self):
        valores = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        media, inf, sup = bootstrap_media(valores)
        self.assertLessEqual(inf, media)
        self.assertGreaterEqual(sup, media)

    def test_bootstrap_un_valor(self):
        media, inf, sup = bootstrap_media([3.0])
        self.assertEqual(media, 3.0)
        self.assertEqual(inf, 3.0)
        self.assertEqual(sup, 3.0)

    def test_bootstrap_vacio(self):
        media, inf, sup = bootstrap_media([])
        self.assertTrue(np.isnan(media))

    def test_bootstrap_reproducible(self):
        valores = np.array([1.0, 5.0, 3.0, 8.0, 2.0])
        a = bootstrap_media(valores, semilla=42)
        b = bootstrap_media(valores, semilla=42)
        self.assertEqual(a, b)

    def test_bootstrap_mas_datos_mas_estrecho(self):
        rng = np.random.default_rng(1)
        pequeno = rng.normal(0, 1, size=10)
        grande = rng.normal(0, 1, size=1000)
        _, inf1, sup1 = bootstrap_media(pequeno)
        _, inf2, sup2 = bootstrap_media(grande)
        self.assertLess((sup2 - inf2), (sup1 - inf1))

    def test_bootstrap_mediana_casi_igual(self):
        # Con datos simetricos, el bootstrap debe recuperar la media
        rng = np.random.default_rng(2)
        valores = rng.normal(10.0, 1.0, size=500)
        media, _, _ = bootstrap_media(valores)
        self.assertAlmostEqual(media, 10.0, delta=0.3)


class PruebasDiferencia(unittest.TestCase):
    def test_diferencia_entre_grupos_distintos(self):
        rng = np.random.default_rng(3)
        a = rng.normal(5.0, 1.0, size=100)
        b = rng.normal(0.0, 1.0, size=100)
        d = bootstrap_diferencia(a, b)
        self.assertAlmostEqual(d["diferencia"], 5.0, delta=0.3)
        self.assertTrue(d["significativo"])
        self.assertGreater(d["inferior"], 0)

    def test_diferencia_entre_grupos_iguales(self):
        rng = np.random.default_rng(4)
        a = rng.normal(0.0, 1.0, size=50)
        b = rng.normal(0.0, 1.0, size=50)
        d = bootstrap_diferencia(a, b)
        # Con grupos iguales, el IC debe contener al 0
        self.assertFalse(d["significativo"])
        self.assertLessEqual(d["inferior"], 0)
        self.assertGreaterEqual(d["superior"], 0)

    def test_diferencia_con_un_solo_valor(self):
        d = bootstrap_diferencia([1.0], [2.0])
        self.assertAlmostEqual(d["diferencia"], -1.0)
        self.assertFalse(d["significativo"])

    def test_diferencia_vacia(self):
        d = bootstrap_diferencia([], [1.0])
        self.assertTrue(np.isnan(d["diferencia"]))

    def test_diferencia_reproducible(self):
        rng = np.random.default_rng(5)
        a = rng.normal(1.0, 1.0, size=30)
        b = rng.normal(0.0, 1.0, size=30)
        x = bootstrap_diferencia(a, b, semilla=7)
        y = bootstrap_diferencia(a, b, semilla=7)
        self.assertEqual(x, y)


class PruebasIntervaloTradicional(unittest.TestCase):
    def test_intervalo_tradicional(self):
        valores = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        r = intervalo_tradicional(valores)
        if r is None:
            self.skipTest("scipy no instalado")
        media, inf, sup = r
        self.assertAlmostEqual(media, 3.0)
        self.assertLess(inf, media)
        self.assertGreater(sup, media)

    def test_intervalo_un_valor(self):
        r = intervalo_tradicional([2.0])
        self.assertEqual(r, (2.0, 2.0, 2.0))


if __name__ == "__main__":
    unittest.main()
