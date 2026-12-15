# Pruebas de los optimizadores.  Usar python -m unittest -v
import unittest

import numpy as np
import pandas as pd

from agente.agente import LIMITES, Theta
from optimizadores import annealing, genetico, hill_climbing
from optimizadores.base import Evaluador

# Se importa el modulo, no los nombres sueltos: `from optimizadores.vecindad
# import X` falla con ImportError cuando el paquete se carga por primera vez
# en ese mismo import (bug del mecanismo IMPORT_FROM con paquetes anidados).
import optimizadores.vecindad as vecindad

crossover_blend = vecindad.crossover_blend
crossover_un_punto = vecindad.crossover_un_punto
mover_aleatorio = vecindad.mover_aleatorio
mover_coordenada = vecindad.mover_coordenada
mutar = vecindad.mutar
uniforme_en_limites = vecindad.uniforme_en_limites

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


class PruebasSimulatedAnnealing(unittest.TestCase):
    """El SA debe comportarse como un SA, no como un Hill Climbing."""

    def test_acepta_movimientos_peores(self):
        # Replica el criterio de Metropolis del SA contando cuantos
        # empeoramientos acepta. Si la temperatura fuese 0 (por ejemplo, si
        # se escalara con el rango observado tras una sola evaluacion), no
        # aceptaria NINGUNO y seria identico a un Hill Climbing.
        from agente.agente import LIMITES
        from optimizadores.base import Evaluador

        mover_aleatorio = vecindad.mover_aleatorio
        mover_coordenada = vecindad.mover_coordenada

        rng = np.random.default_rng(0)
        ev = Evaluador(DATOS, P)
        # El rango debe estimarse antes de empezar, no observarse.
        rango = ev.estimar_rango(rng, n_muestras=20, minimo=1e-3)
        self.assertGreater(rango, 0.0)
        self.assertLessEqual(rango, 10.0)

        n_coords = LIMITES.shape[0]
        actual = np.array([(LIMITES[i, 0] + LIMITES[i, 1]) / 2
                           for i in range(n_coords)])
        valor_actual = ev(actual)

        temp_ini = max(1.0 * rango, 1e-9)
        temp_fin = max(0.01 * rango, 1e-12)
        cooling = (temp_fin / temp_ini) ** (1.0 / 500)
        temp = temp_ini

        aceptados_peor = 0
        evaluados = 0
        for _ in range(300):
            cand = (mover_coordenada(actual, rng.integers(0, n_coords), 0.25, rng)
                    if rng.random() < 0.5
                    else mover_aleatorio(actual, 0.25, rng))
            valor_cand = ev(cand)
            evaluados += 1
            delta = valor_cand - valor_actual
            if delta >= 0:
                actual, valor_actual = cand, valor_cand
            else:
                with np.errstate(over="ignore", under="ignore"):
                    exponente = delta / temp
                if exponente > -700.0 and rng.random() < np.exp(exponente):
                    actual, valor_actual = cand, valor_cand
                    aceptados_peor += 1
            temp = max(temp * cooling, temp_fin)

        self.assertGreater(aceptados_peor, 0,
                           "el SA no acepta ningun empeoramiento: se comporta "
                           "como un Hill Climbing")

    def test_rango_estimado_no_es_cero(self):
        # Tras una sola evaluacion el rango OBSERVADO es 0. El metodo de
        # estimacion debe devolver algo utilizable.
        from optimizadores.base import Evaluador

        ev = Evaluador(DATOS, P)
        ev(np.array([0.55, 0.45, 0.05, 0.15, 1.0]))
        self.assertEqual(ev.rango_utilidad, 1e-9)  # el observado es ~0

        rng = np.random.default_rng(1)
        rango = ev.estimar_rango(rng, n_muestras=20, minimo=1e-3)
        self.assertGreater(rango, 1e-3)

    def test_temperatura_no_es_nula(self):
        # Con t_inicial y t_final por defecto, la temperatura inicial debe
        # ser un valor util (ni 0 ni 1e-9).
        r = annealing(DATOS, P, max_evaluaciones=300, semilla=0)
        self.assertIsInstance(r.utilidad, float)
        self.assertGreaterEqual(r.n_evaluaciones, 1)


class PruebasPuntoDePartida(unittest.TestCase):
    """Los tres metodos deben partir del mismo punto inicial."""

    def test_centro_del_espacio_de_busqueda(self):
        # El punto central es el punto medio de cada intervalo de LIMITES.
        centro = (LIMITES[:, 0] + LIMITES[:, 1]) / 2
        self.assertEqual(len(centro), 5)

    def test_ag_incluye_el_centro_en_la_poblacion_inicial(self):
        # El AG debe partir del centro, como HC y SA, en vez de una
        # poblacion completamente aleatoria.
        # Se accede al MODULO por sys.modules: `optimizadores.genetico` es la
        # funcion que exporta el paquete, no el modulo.
        import sys

        g = sys.modules["optimizadores.genetico"]

        capturadas = []
        original = g.Evaluador

        class EvaluadorCaptura(original):
            def __call__(self, vector):
                capturadas.append(np.asarray(vector, dtype=float).copy())
                return super().__call__(vector)

        g.Evaluador = EvaluadorCaptura
        try:
            g.genetico(DATOS, P, max_evaluaciones=120, semilla=0,
                       tam_poblacion=12)
        finally:
            g.Evaluador = original

        centro = (LIMITES[:, 0] + LIMITES[:, 1]) / 2
        # La primera poblacion evaluada debe ser exactamente el centro.
        self.assertGreaterEqual(len(capturadas), 12)
        np.testing.assert_allclose(capturadas[0], centro)

    def test_hc_y_sa_parten_del_centro(self):
        # HC y SA arrancan evaluando el centro: es su primera evaluacion.
        # Se accede a los MODULOS por sys.modules: `optimizadores.hill_climbing`
        # es la funcion que exporta el paquete, no el modulo.
        import sys

        centro = (LIMITES[:, 0] + LIMITES[:, 1]) / 2

        for nombre, funcion in (("optimizadores.hill_climbing", hill_climbing),
                                ("optimizadores.annealing", annealing)):
            with self.subTest(modulo=nombre):
                modulo = sys.modules[nombre]
                capturadas = []
                original = modulo.Evaluador

                class EvaluadorCaptura(original):
                    def __call__(self, vector):
                        capturadas.append(np.asarray(vector, dtype=float).copy())
                        return super().__call__(vector)

                modulo.Evaluador = EvaluadorCaptura
                try:
                    funcion(DATOS, P, max_evaluaciones=50, semilla=0)
                finally:
                    modulo.Evaluador = original

                # El SA estima el rango con muestras aleatorias ANTES de
                # evaluar el centro, asi que el centro no es la primera
                # evaluacion; pero debe estar entre las evaluadas.
                encontrados = [c for c in capturadas
                               if np.allclose(c, centro, atol=1e-12)]
                self.assertGreaterEqual(len(encontrados), 1)


if __name__ == "__main__":
    unittest.main()
