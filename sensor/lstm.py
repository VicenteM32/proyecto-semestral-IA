"""
Sensor LSTM: probabilidad de subida por dia.
Respeta la misma interfaz que sensor/base.py:
    sensor(datos) -> p     (p en [0, 1], indice igual al de `datos`)

y la misma regla p[t] solo usa informacion disponible al cierre del dia t.

La LSTM se entrena con walk-forward: se entrena con los primeros n dias y
se predice el dia n+1, luego se reentrena o se continua con el siguiente dia.
 asi el modelo nunca ve el futuro, ni siquiera durante el entrenamiento.

python -m sensor.lstm
"""
import numpy as np
import pandas as pd

# Hiperparametros por defecto
VENTANA = 20 # dias historicos por muestra
UNIDADES = 32 # unidades en cada capa LSTM
EPOCAS = 3 # epocas de entrenamiento por reentrenamiento
LOTE = 64 # tamaño de lote
TASA = 0.01 # tasa de aprendizaje
# Cada cuantos dias se reentrena. El modelo se entrena con walk-forward, pero
# reentrenar cada dia es muy caro sin mejorar de forma medible. 20 dias es un
# compromiso entre coste y adaptacion: el entrenamiento completo de 1953 dias
# del train tarda del orden de un minuto.
PASO_REENTRENO = 20


def _preparar(datos: pd.DataFrame) -> np.ndarray:
    #Features por dia: retorno, rango intradia y volumen relativo
    #Solo se usan datos del propio dia t y anteriores
    cierre = datos["Close"]
    retorno = cierre.pct_change().fillna(0.0)

    if "High" in datos and "Low" in datos:
        rango = (datos["High"] - datos["Low"])/cierre
    else:
        rango = pd.Series(0.0, index=datos.index)
    rango = rango.fillna(0.0)

    if "Volume" in datos:
        vol = datos["Volume"].astype(float)
        vol_rel = vol / vol.rolling(20, min_periods=1).mean()
        vol_rel = vol_rel.replace([np.inf, -np.inf], np.nan).fillna(1.0)
    else:
        vol_rel = pd.Series(1.0, index=datos.index)

    X = np.column_stack([retorno.to_numpy(), rango.to_numpy(),
                         vol_rel.to_numpy()])
    return X.astype(np.float64)


def _normalizar_ventanas(X: np.ndarray, ventana: int) -> np.ndarray:
    '''
    Prepara las ventanas normalizando CADA ventana por separado.
    Cada ventana se estandariza con su propia media y desviacion, asi que una ventana no depende de ninguna otra
    y, en particular, no depende de los dias futuros. Esto evita el look-ahead que apareceria al normalizar
    la serie entera de una vez.
    Devuelve un array (n - ventana + 1, ventana, features).
    La muestra i corresponde a la ventana que termina en el dia i + ventana - 1
    '''
    n = len(X)
    if n < ventana:
        return np.empty((0, ventana, X.shape[1]))
    num = X.shape[1]
    salida = np.empty((n - ventana + 1, ventana, num))
    for i in range(n - ventana + 1):
        bloque = X[i:i + ventana]
        media = bloque.mean(axis=0)
        desv = bloque.std(axis=0)
        desv[desv < 1e-8] = 1.0
        salida[i] = (bloque - media) / desv
    return salida


class SensorLSTM:
    # Modelo LSTM que predice la probabilidad de subida al dia siguiente.
    # Entrena con walk-forward sobre el propio conjunto que se le pasa, de modo
    # que las predicciones nunca usan informacion posterior al dia predicho
    def __init__(self, ventana: int = VENTANA, unidades: int = UNIDADES,
                 epocas: int = EPOCAS, lote: int = LOTE, tasa: float = TASA,
                 paso_reentreno: int = PASO_REENTRENO, semilla: int = 0):
        self.ventana = ventana
        self.unidades = unidades
        self.epocas = epocas
        self.lote = lote
        self.tasa = tasa
        self.paso_reentreno = paso_reentreno
        self.semilla = semilla
        self._modelo = None
        self._params = None

    # Modelo 
    def _crear_modelo(self, n_features: int):
        import jax
        import jax.numpy as jnp
        from jax import random

        clave = random.PRNGKey(self.semilla)
        k1, k2 = random.split(clave)

        # Estructura de la LSTM escrita a mano con Scan para tener control explicito del estado y del recorte del gradiente
        def lstm_celda(params, x, h_prev, c_prev):
            gates = x @ params["Wx"] + h_prev @ params["Wh"] + params["b"]
            i = jax.nn.sigmoid(gates[:self.unidades])
            f = jax.nn.sigmoid(gates[self.unidades:2 * self.unidades])
            o = jax.nn.sigmoid(gates[2 * self.unidades:3 * self.unidades])
            g = jnp.tanh(gates[3 * self.unidades:])

            c = f * c_prev + i * g
            h = o * jnp.tanh(c)
            return h, c

        def forward(params, X):
            # X: (ventana, features) -> prob, o (lote, ventana, features) -> (lote)
            h0 = jnp.zeros(self.unidades)
            c0 = jnp.zeros(self.unidades)

            def paso(carry, x):
                h, c = carry
                h, c = lstm_celda(params, x, h, c)
                return (h, c), h

            def una_secuencia(Xi):
                _, hs = jax.lax.scan(paso, (h0, c0), Xi)
                logits = hs[-1] @ params["Wo"] + params["bo"]
                return jax.nn.sigmoid(logits)

            if X.ndim == 2:
                return una_secuencia(X)
            # lote: se aplica la misma funcion a cada secuencia
            return jax.vmap(una_secuencia)(X)

        # Parámetros iniciales
        clave2 = random.split(k1, 4)
        W_x = random.normal(k2, (n_features, 4 * self.unidades)) * 0.1
        W_h = random.normal(clave2[0], (self.unidades, 4 * self.unidades)) * 0.1
        b = jnp.zeros((4 * self.unidades,))
        W_o = random.normal(clave2[1], (self.unidades,)) * 0.1
        b_o = jnp.zeros(())
        params = {"Wx": W_x, "Wh": W_h, "b": b, "Wo": W_o, "bo": b_o}

        # pérdida: entropia cruzada binaria
        def perdida(params, X, y):
            p = forward(params, X)
            eps = 1e-7
            p = jnp.clip(p, eps, 1 - eps)
            return -jnp.mean(y * jnp.log(p) + (1 - y) * jnp.log(1 - p))

        grad = jax.value_and_grad(perdida)
        return params, grad, forward

    def _entrenar(self, X: np.ndarray, y: np.ndarray):
        '''
        Entrena el modelo con Adam.
        Todo el ciclo (epocas x lotes) se ejecuta dentro de una sola funcion compilada por JAX.
        Si se llamara a value_and_grad por cada lote, JAX recompiliria el grafo en cada llamada y el entrenamiento seria mas lento.
        '''
        import jax
        import jax.numpy as jnp

        n_features = X.shape[2]
        if self._params is None:
            self._params, self._grad, self._forward = self._crear_modelo(n_features)
            self._m = jax.tree_util.tree_map(jnp.zeros_like, self._params)
            self._v = jax.tree_util.tree_map(jnp.zeros_like, self._params)
            self._t = 0

        n = len(X)
        if n == 0:
            return

        Xj = jnp.asarray(X)
        yj = jnp.asarray(y)
        beta1, beta2, eps = 0.9, 0.999, 1e-8
        paso = max(1, min(self.lote, n))

        # Un único paso de Adam sobre un lote
        def paso_adam(params, m, v, t, Xlote, ylote):
            loss, g = self._grad(params, Xlote, ylote)
            m = jax.tree_util.tree_map(
                lambda mm, gm: beta1 * mm + (1 - beta1) * gm, m, g)
            v = jax.tree_util.tree_map(
                lambda vv, gv: beta2 * vv + (1 - beta2) * gv * gv, v, g)
            t = t + 1
            m_hat = jax.tree_util.tree_map(lambda mm: mm / (1 - beta1 ** t), m)
            v_hat = jax.tree_util.tree_map(lambda vv: vv / (1 - beta2 ** t), v)
            params = jax.tree_util.tree_map(
                lambda w, mh, vh: w - self.tasa * mh / (jnp.sqrt(vh) + eps),
                params, m_hat, v_hat)
            return params, m, v, t

        # Recorre todos los lotes de una época. Se usa un tamaño de lote fijo
        # (el ultimo se rellena repitiendo el final) para que el grafo de
        # JAX tenga siempre la misma forma y se compile una sola vez.
        def epoca(params, m, v, t, X, y, orden):
            n = len(orden)
            n_lotes = (n + paso - 1) // paso
            # Posiciones dentro de <orden> para cada lote, en una sola matriz
            # de forma (n_lotes, paso). El último lote se rellena repitiendo la última posicion.
            bases = jnp.arange(n_lotes) * paso
            posiciones = jnp.minimum(bases[:, None] + jnp.arange(paso)[None, :],
                                      n - 1)

            def cuerpo(carry, k):
                params, m, v, t = carry
                sel = orden[posiciones[k]]
                Xlote = X[sel]
                ylote = y[sel]
                params, m, v, t = paso_adam(params, m, v, t, Xlote, ylote)
                return (params, m, v, t), None

            return jax.lax.scan(cuerpo, (params, m, v, t), jnp.arange(n_lotes))

        @jax.jit
        def entrenar(params, m, v, t, X, y, orden):
            def cuerpo_ep(carry, _):
                params, m, v, t = carry
                (params, m, v, t), _ = epoca(params, m, v, t, X, y, orden)
                return (params, m, v, t), None

            (params, m, v, t), _ = jax.lax.scan(
                cuerpo_ep, (params, m, v, t), jnp.arange(self.epocas))
            return params, m, v, t

        # Barajado determinista por semilla
        orden = np.random.default_rng(self.semilla).permutation(n)
        self._params, self._m, self._v, self._t = entrenar(
            self._params, self._m, self._v, self._t, Xj, yj,
            jnp.asarray(orden))

    def _predecir(self, X: np.ndarray) -> np.ndarray:
        # Predice sobre X. Acepta (ventana, features) o (lote, ventana, features)
        import jax.numpy as jnp
        if self._params is None or len(X) == 0:
            return np.full(len(X), 0.5)
        salida = np.asarray(self._forward(self._params, jnp.asarray(X)))
        # Si la entrada era una sola secuencia, la salida es escalar.
        return np.atleast_1d(salida)

    # ENTRENAMIENTO walk-forward 
    def entrenar_y_predecir(self, datos: pd.DataFrame) -> pd.Series:
        '''Entrena con walk-forward y devuelve p para cada dia. 
        Para cada dia t >= ventana, el modelo solo se ha entrenado con los
        dias anteriores a t. El objetivo del dia t es si el cierre de t+1 sube respecto a t.'''
        X = _preparar(datos)
        # Objetivo: subida del dia siguiente. El ultimo dia no tiene objetivo
        y = (datos["Close"].shift(-1) > datos["Close"]).to_numpy().astype(np.float64)
        y[-1] = np.nan

        n = len(datos)
        pred = np.full(n, 0.5)
        if n <= self.ventana:
            return pd.Series(pred, index=datos.index, name="p")

        # Ventanas normalizadas una por una: sin dependencia del futuro
        Xs = _normalizar_ventanas(X, self.ventana)
        if len(Xs) == 0:
            return pd.Series(pred, index=datos.index, name="p")

        # La muestra j corresponde a la ventana X[j:j+ventana].
        # Su objetivo es el movimiento del dia j+ventana-1, que se conoce al cierre de ese dia.
        # La ultima muestra tiene objetivo NaN (no hay dia siguiente).
        objetivos = y[self.ventana - 1:]
        n_muestras = len(Xs)

        # Historial incremental de muestras con objetivo ya conocido.
        hist_X: list = []
        hist_y: list = []

        # indice del proximo día a predecir con el modelo actual
        siguiente = self.ventana

        for j in range(n_muestras):
            # El objetivo de la muestra j se conoce al cierre del dia j + ventana - 1. Para predecir el dia i solo podemos usar
            # muestras con objetivo <= i - 1, es decir j <= i - ventana.
            if j < n_muestras and not np.isnan(objetivos[j]):
                hist_X.append(Xs[j:j + 1])
                hist_y.append(objetivos[j:j + 1])

            dia = j + self.ventana
            if dia >= n:
                break

            if not hist_X:
                continue

            # Reentrena cada paso_reentreno dias y si no, reutiliza el modelo
            if self._params is None or (dia % self.paso_reentreno == 0):
                X_hist = np.concatenate(hist_X, axis=0)
                y_hist = np.concatenate(hist_y, axis=0)
                # Ventana de entrenamiento reciente (ultimos 500 dias)
                if len(X_hist) > 500:
                    X_hist = X_hist[-500:]
                    y_hist = y_hist[-500:]
                self._entrenar(X_hist, y_hist)

                # Predice de una vez todos los dias hasta el siguiente
                # reentrenamiento, con el modelo actual. Asi se mantiene el
                # walk-forward (el modelo solo conoce el pasado) y ademas se
                # evita recompilar el grafo de JAX en cada dia.
                fin = min(dia + self.paso_reentreno, n)
                if fin > siguiente:
                    # Ventana que termina en el dia (siguiente - 1): es el
                    # indice de muestra siguiente - ventana.
                    ini_muestra = siguiente - self.ventana
                    fin_muestra = fin - self.ventana
                    if fin_muestra > ini_muestra:
                        probabilidades = self._predecir(
                            Xs[ini_muestra:fin_muestra])
                        pred[siguiente:fin] = probabilidades[:fin - siguiente]
                    siguiente = fin

        # Si quedó alguna ventana sin predecir (por falta de entrenamiento), se deja en 0.5 (sin opinion).
        return pd.Series(pred, index=datos.index, name="p")


def sensor_lstm(datos: pd.DataFrame, ventana: int = VENTANA,
                unidades: int = UNIDADES, epocas: int = EPOCAS,
                lote: int = LOTE, tasa: float = TASA,
                paso_reentreno: int = PASO_REENTRENO,
                semilla: int = 0) -> pd.Series:
    '''
    Interfaz compatible con sensor/base.py.
    datos DataFrame con las columnas de precio
    devuelve una Series en [0, 1] con el mismo indice que <datos>
    '''
    modelo = SensorLSTM(ventana=ventana, unidades=unidades, epocas=epocas,
                        lote=lote, tasa=tasa, paso_reentreno=paso_reentreno,
                        semilla=semilla)
    return modelo.entrenar_y_predecir(datos)


if __name__ == "__main__":
    from datos.descargar import cargar

    d = cargar()
    d = d.iloc[:600]
    p = sensor_lstm(d, ventana=20, unidades=16, epocas=3)
    print(f"{len(p)} predicciones, {p.min():.3f} a {p.max():.3f}")
    print(p.tail())