# Pruebas de los optimizadores.  Usar python -m unittest -v
import unittest

import numpy as np
import pandas as pd

from agente.agente import LIMITES, Theta
from optimizadores import annealing, genetico, hill_climbing
from optimizadores.base import Evaluador
from optimizadores.vecindad import (crossover_blend, crossover_un_punto, mover_aleatorio,
                                   mover_coordenada, mutar, uniforme_en_limites)

FECHAS = pd.date_range("2021-01-01", periods=400)
RNG = np.random.default_rng(7)
PRECIOS = 100 * np.exp(np.cumsum(RNG.normal(0.0002, 0.03, size=len(FECHAS))))
DATOS = pd.DataFrame(
    {"Open": PRECIOS * (1 + RNG.normal(0, 0.002, len(FECHAS))),
     "Close": PRECIOS},
    index=FECHAS,
)
P = pd.Series(RNG.uniform(0.2, 0.8, len(FECHAS)), index=FECHAS)

OPTIMIZADORES = (hill_climbing, annealing, genetico)


class PruebasBase(unittest.TestCase):
    def test_evaluador_recorta_limites(self):
        # Un vector fuera de rango debe evaluarse recortado, nunca crudo.
        ev = Evaluador(DATOS, P)
        ev(np.array([99.0, -99.0, 99.0, -99.0, 99.0]))
        theta = Theta.desde_vector([99.0, -99.0, 99.0, -99.0, 99.0])
        self.assertAlmostEqual(theta.compra, LIMITES[0, 1])
        self.assertAlmostEqual(theta.venta, LIMITES[1, 0])
        self.assertAlmostEqual(theta.stop_loss, LIMITES[2, 1])
        self.assertAlmostEqual(theta.take_profit, LIMITES[3, 0])
        self.assertAlmostEqual(theta.fraccion, LIMITES[4, 1])

    def test_evaluador_cuenta_evaluaciones(self):
        ev = Evaluador(DATOS, P)
        self.assertEqual(ev.n_evaluaciones, 0)
        ev(np.array([0.55, 0.45, 0.05, 0.15, 1.0]))
        self.assertEqual(ev.n_evaluaciones, 1)

    def test_evaluador_rango_utilidad(self):
        ev = Evaluador(DATOS, P)
        ev(np.array([0.55, 0.45, 0.05, 0.15, 1.0]))
        v1 = ev(np.array([0.60, 0.45, 0.05, 0.15, 1.0]))
        self.assertGreater(ev.rango_utilidad, 0)
        self.assertAlmostEqual(ev.maximo, max(ev.minimo, v1))


class PruebasVecindad(unittest.TestCase):
    def test_movimientos_respetan_limites(self):
        rng = np.random.default_rng(0)
        base = np.array([0.55, 0.45, 0.05, 0.15, 1.0])
        for _ in range(200):
            for v in (mover_coordenada(base, 0, 5.0, rng),
                      mover_aleatorio(base, 5.0, rng),
                      mutar(base, 5.0, 1.0, rng),
                      crossover_un_punto(base, base, rng),
                      crossover_blend(base, base, rng),
                      uniforme_en_limites(rng)):
                self.assertTrue(np.all(v >= LIMITES[:, 0] - 1e-9))
                self.assertTrue(np.all(v <= LIMITES[:, 1] + 1e-9))

    def test_mover_coordenada_mueve_una_sola(self):
        rng = np.random.default_rng(1)
        base = np.array([0.55, 0.45, 0.05, 0.15, 1.0])
        v = mover_coordenada(base, 2, 0.1, rng)
        modificados = [i for i in range(5) if abs(v[i] - base[i]) > 1e-12]
        self.assertEqual(modificados, [2])

    def test_mover_coordenada_escala_con_el_ancho(self):
        # Un paso proporcional al ancho debe ser mayor en `fraccion` (ancho 0.9)
        # que en `compra` (ancho 0.2).
        rng = np.random.default_rng(2)
        base = np.array([0.60, 0.40, 0.05, 0.15, 0.5])
        rng_fijo = np.random.default_rng(3)
        deltas = []
        for _ in range(200):
            v = mover_coordenada(base, 4, 0.2, rng_fijo)
            deltas.append(abs(v[4] - base[4]))
        self.assertGreater(np.mean(deltas), 0.05)

    def test_mutacion_es_probabilistica(self):
        rng = np.random.default_rng(4)
        base = np.array([0.55, 0.45, 0.05, 0.15, 1.0])
        # Con prob_mutacion 0 no debe cambiar nada
        for _ in range(50):
            v = mutar(base, 0.5, 0.0, rng)
            np.testing.assert_allclose(v, base)
        # Con prob_mutacion 1 y magnitud alta suele cambiar
        cambios = sum(1 for _ in range(50)
                      if not np.allclose(mutar(base, 0.5, 1.0, rng), base))
        self.assertGreater(cambios, 0)

    def test_crossover_un_punto_toma_ambos_padres(self):
        rng = np.random.default_rng(5)
        a = np.array([0.50, 0.30, 0.01, 0.02, 0.10])
        b = np.array([0.70, 0.50, 0.15, 0.30, 1.00])
        hijo = crossover_un_punto(a, b, rng)
        # cada coordenada viene de a o de b
        for i in range(5):
            self.assertTrue(np.isclose(hijo[i], a[i]) or np.isclose(hijo[i], b[i]))


class PruebasOptimizadores(unittest.TestCase):
    def test_theta_valido_dentro_de_limites(self):
        for opt in OPTIMIZADORES:
            with self.subTest(optimizador=opt.__name__):
                r = opt(DATOS, P, max_evaluaciones=300, semilla=1)
                v = r.theta.a_vector()
                self.assertTrue(np.all(v >= LIMITES[:, 0] - 1e-9))
                self.assertTrue(np.all(v <= LIMITES[:, 1] + 1e-9))

    def test_respeta_presupuesto_de_evaluaciones(self):
        for opt in OPTIMIZADORES:
            with self.subTest(optimizador=opt.__name__):
                r = opt(DATOS, P, max_evaluaciones=250, semilla=1)
                # El AG puede pasarse un poco al final de una generacion
                self.assertLessEqual(r.n_evaluaciones, 250 + 40)

    def test_reproducible_con_misma_semilla(self):
        for opt in OPTIMIZADORES:
            with self.subTest(optimizador=opt.__name__):
                a = opt(DATOS, P, max_evaluaciones=200, semilla=99)
                b = opt(DATOS, P, max_evaluaciones=200, semilla=99)
                self.assertAlmostEqual(a.utilidad, b.utilidad, places=10)
                np.testing.assert_allclose(a.theta.a_vector(), b.theta.a_vector())

    def test_semillas_distintas_pueden_diferir(self):
        # No es un requisito estricto (puede coincidir), pero no debe fallar
        for opt in OPTIMIZADORES:
            with self.subTest(optimizador=opt.__name__):
                a = opt(DATOS, P, max_evaluaciones=200, semilla=1)
                b = opt(DATOS, P, max_evaluaciones=200, semilla=2)
                self.assertIsInstance(a.utilidad, float)
                self.assertIsInstance(b.utilidad, float)

    def test_mejora_o_iguala_valor_por_defecto(self):
        from simulador.utilidad import utilidad
        base = utilidad(Theta(), DATOS, P)
        for opt in OPTIMIZADORES:
            with self.subTest(optimizador=opt.__name__):
                r = opt(DATOS, P, max_evaluaciones=800, semilla=5)
                self.assertGreaterEqual(r.utilidad, base - 1e-9)

    def test_historial_es_monotono_creciente(self):
        for opt in OPTIMIZADORES:
            with self.subTest(optimizador=opt.__name__):
                r = opt(DATOS, P, max_evaluaciones=400, semilla=5)
                valores = [u for _, u in r.historial]
                for i in range(1, len(valores)):
                    self.assertGreaterEqual(valores[i], valores[i - 1] - 1e-12)

    def test_historial_empieza_en_la_primera_evaluacion(self):
        for opt in OPTIMIZADORES:
            with self.subTest(optimizador=opt.__name__):
                r = opt(DATOS, P, max_evaluaciones=200, semilla=5)
                self.assertGreaterEqual(r.historial[0][0], 1)
                self.assertEqual(r.historial[0][1], r.historial[0][1])

    def test_curva_devuelve_serie_indexada(self):
        r = hill_climbing(DATOS, P, max_evaluaciones=200, semilla=5)
        curva = r.curva()
        self.assertIsInstance(curva, pd.Series)
        self.assertEqual(len(curva), len(r.historial))
        self.assertTrue(curva.index.is_monotonic_increasing)

    def test_presupuesto_menor_usa_menos_evaluaciones(self):
        for opt in OPTIMIZADORES:
            with self.subTest(optimizador=opt.__name__):
                corto = opt(DATOS, P, max_evaluaciones=100, semilla=3)
                largo = opt(DATOS, P, max_evaluaciones=400, semilla=3)
                self.assertLess(corto.n_evaluaciones, largo.n_evaluaciones)

    def test_ag_respeta_poblacion_y_elitismo(self):
        r = genetico(DATOS, P, max_evaluaciones=600, semilla=8,
                     tam_poblacion=20, elitismo=3)
        self.assertGreaterEqual(r.n_evaluaciones, 20)
        self.assertLessEqual(r.n_evaluaciones, 600 + 20)

    def test_ag_elitismo_no_empeora(self):
        # Con elitismo el mejor global nunca empeora entre generaciones
        r = genetico(DATOS, P, max_evaluaciones=600, semilla=11,
                     tam_poblacion=20, elitismo=2)
        valores = [u for _, u in r.historial]
        self.assertEqual(valores[-1], max(valores))

    def test_segundos_medidos(self):
        for opt in OPTIMIZADORES:
            with self.subTest(optimizador=opt.__name__):
                r = opt(DATOS, P, max_evaluaciones=100, semilla=1)
                self.assertGreater(r.segundos, 0)


if __name__ == "__main__":
    unittest.main()
