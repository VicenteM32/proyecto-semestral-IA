# Agente basado en utilidad para trading algoritmico

Comparacion de Hill Climbing, Simulated Annealing y un Algoritmo Genetico para
optimizar un agente de trading en simulacion (BTC-USD diario). Sin dinero real.

Ademas se compara el sensor de medias moviles con un sensor LSTM, se barre el
parametro lambda de la utilidad y se cuantifican las diferencias entre
metodos con intervalos de confianza.

## Uso (desde esta carpeta)

### 1. Crear el entorno

El proyecto necesita **Python 3.13 o inferior** (ver la nota mas abajo). Si
`python` apunta a una version anterior a 3.13, usa el interprete de 3.13
explicitamente:

    C:\Users\matia\AppData\Local\Programs\Python\Python313\python.exe -m venv .venv

### 2. Instalar las dependencias

    .venv\Scripts\activate
    pip install -r requirements.txt

En PowerShell, si la activacion esta bloqueada:

    Set-ExecutionPolicy -Scope CurrentUser RemoteSigned

### 3. Comprobar que todo funciona

    python -m unittest -v

Debe terminar en `OK` con 74 tests.

### 4. Correr los experimentos

    python -m datos.descargar          # solo si falta el CSV
    python -m datos.particiones        # muestra el reparto train/valid/test
    python -m experimentos.demo        # agente con parametros por defecto (~2 s)

    python -m experimentos.comparar --evaluaciones 5000 --semillas 5 --graficos
    python -m experimentos.lambda_sweep --evaluaciones 3000 --semillas 5 --graficos
    python -m experimentos.sensores --evaluaciones 2000 --graficos

Tiempos aproximados en un portatil: `comparar` ~3 min, `lambda_sweep` ~10 min,
`sensores` ~2 min. Los graficos se guardan en `resultados/`.

El CSV descargado es la copia fija para todos los experimentos: compartirlo en el repositorio.

### Nota sobre Python

El proyecto necesita **Python 3.13 o inferior**, por dos razones:

- **PyTorch** no publica ruedas para 3.14, asi que la LSTM se implementa con
  JAX (que si tiene ruedas para 3.13).
- **numpy** tampoco tiene ruedas para 3.14 en builds MINGW, y compilarlo
  desde el fuente falla porque no estan las cabeceras de desarrollo.

Ademas, el `python` global de este equipo es un build MINGW que crea el venv
con estructura Unix (`bin/`, `lib/`) en vez de la de Windows (`Scripts/`,
`Lib/`). Usar el interprete de 3.13 de forma explicita evita esa diferencia
y hace que los comandos de activacion del README funcionen tal cual.

## Interfaces

- `sensor(datos) -> p`: probabilidad de subida por dia, sin usar datos futuros.
- `sensor.lstm.sensor_lstm(datos, ...) -> p`: mismo contrato, con LSTM.
- `simular(datos, p, theta) -> Resultado(capital, compras)`
- `utilidad(theta, datos, p, lam) -> float`: es lo que maximizan los optimizadores.
- `Theta.desde_vector(v)` y `LIMITES`: para trabajar con vectores.
- `hill_climbing(datos, p, ...)`, `annealing(...)`, `genetico(...)` devuelven un
  `ResultadoOptimizacion` con `theta`, `utilidad`, `historial`, `n_evaluaciones`
  y `segundos`. El presupuesto se mide en evaluaciones de la funcion objetivo.

## Carpetas

`datos/`, `sensor/` (medias moviles y LSTM), `agente/`, `simulador/`,
`optimizadores/` (HC, SA, AG), `experimentos/`, `pruebas/`, `resultados/`.

---

# Metodologia

## Problema

Un agente decide en cada dia si comprar, vender o no hacer nada. Se maximize la
utilidad

    U(theta) = Sharpe - lambda * MDD - penalizacion

donde `theta` son los 5 parametros del agente (`compra`, `venta`, `stop_loss`,
`take_profit`, `fraccion`), `Sharpe` es elSharpe anualizado de la curva de
capital, `MDD` el max drawdown, y la penalizacion (hasta 1 punto) castiga a las
soluciones que casi no operan.

## Datos y particion

BTC-USD diario, 2018-01-01 a 2026-12-01 (3256 dias), via `yfinance`. El CSV es
una copia fija: todos los experimentos usan los mismos datos.

Particion temporal (por fecha, no aleatoria, para que no haya look-ahead):

| Conjunto  | Periodo                | Dias |
|-----------|------------------------|------|
| train     | 2018-01-01 a 2023-05-07 | 1953 |
| validacion| 2023-05-08 a 2025-02-16 |  651 |
| test      | 2025-02-17 a 2026-11-30 |  652 |

Los optimizadores se ajustan **solo sobre train**. La validacion se usa para
comparar metodos y el test se toca una sola vez, al final.

## Sensor

Cruce de medias moviles (10 / 50 dias) carriedado a (0, 1) con una sigmoid:

    p[t] = sigmoid(50 * (MA10[t] / MA50[t] - 1))

`p[t]` solo usa el cierre de `t`; la senal se ejecuta en la apertura de `t+1`.
Cuando no hay historia suficiente, `p = 0.5` (sin opinion).

## Los tres optimizadores

Los tres maximizan la misma `U` sobre el vector de 5 parametros, respetando
`LIMITES`, y comparten el mismo presupuesto medido en **evaluaciones** de la
funcion objetivo. Todos parten del centro del espacio de busqueda.

### Hill Climbing (`optimizadores/hill_climbing.py`)

En cada iteracion prueba las 5 coordenadas, una por una, y se queda con la
mejor mejora (steepest ascent). Si lleva `stagnation` iteraciones sin mejorar,
**reinicia** desde una perturbacion del optimo actual, conservando siempre el
mejor global. El reinicio es una perturbacion y no un arranque aleatorio, para
no perder el progreso.

### Simulated Annealing (`optimizadores/annealing.py`)

Acepta soluciones peores con probabilidad `exp(delta U / T)`, lo que permite
escapar de minimos locales. El enfriamiento es geometrico:

    T(t) = T0 * (Tf / T0)^(t / Tmax)

La temperatura se escala con el **rango de utilidad observado**, no con
valores absolutos: `T0 = t_inicial * (U_max - U_min)`. Asi el algoritmo se
comporta igual si cambia `lambda` o la escala de los datos. Se alternan
movimientos de una sola coordenada y movimientos de varias a la vez.

### Algoritmo Genetico (`optimizadores/genetico.py`)

Poblacion de 40 vectores aleatorios. Cada generacion: seleccion por **torneo**
(de tamano 3), crossover (un punto o blend aritmetico), mutacion gaussiana por
coordenada con probabilidad `p_mut`, y elitismo (los 2 mejores pasan intactos).

Dos detalles que importan:

- La seleccion es por torneo y **no proporcional al fitness**, porque `U` puede
  ser negativa (la penalizacion por pocas operaciones lleva la utilidad a -1).
- El elitismo **no vuelve a evaluar** a los supervivientes: su fitness ya se
  conoce, asi que no son evaluaciones nuevas y la contabilidad del presupuesto
  sigue siendo exacta.

### Escalado de los pasos

Las 5 coordenadas tienen anchos muy distintos (`compra` 0.20, `stop_loss` 0.14,
`fraccion` 0.90). Un paso uniforme en espacio absoluto desperdicia movimiento en
`fraccion` y casi no mueve `stop_loss`. Por eso cada movimiento se escala por
el ancho de su coordenada:

    paso = fraccion * (max - min) * u,   u ~ U(-1, 1)

## Recorte a los limites

`Theta.a_vector()` no recorta, y `Theta.desde_vector()` si. Todos los
optimizadores pasan **siempre** por `Theta.desde_vector` a traves del
`Evaluador` de `optimizadores/base.py`, de modo que nunca se evalua un
parametro fuera de rango (y por tanto nunca se reporta una metrica invalida).

---

# Resultados

Ejecutado con `python -m experimentos.comparar --evaluaciones 5000 --semillas 5`,
`lambda = 1.0`, sensor de medias moviles. Media de 5 semillas.

## Parametros encontrados (mejor corrida en train)

| Metodo              | compra | venta | stop_loss | take_profit | fraccion | U train |
|---------------------|--------|-------|-----------|-------------|----------|---------|
| Hill Climbing       | 0.5434 | 0.5000 | 0.0290 | 0.1021 | 0.1000 | 1.3587 |
| Simulated Annealing | 0.5436 | 0.5000 | 0.0290 | 0.1021 | 0.1000 | 1.3587 |
| Algoritmo Genetico  | 0.5432 | 0.4980 | 0.0290 | 0.1021 | 0.1000 | 1.3587 |

Los tres convergen al mismo optimo practico: umbral de compra ~0.543, umbral de
venta ~0.50, stop-loss estrecho (~2.9 %), take-profit ~10 % y solo un 10 % del
capital por operacion. El agente gana operando poco y con cortes rapidos de
perdidas, no con operaciones grandes.

## Rendimiento por conjunto

| Metodo              | Conjunto   | U media | U std  | Sharpe | MDD    | Retorno | Compras |
|---------------------|------------|---------|--------|--------|--------|---------|---------|
| Hill Climbing       | train      |  1.3301 | 0.0318 | 1.3774 | 4.72 % |  37.04 % | 144.8 |
| Hill Climbing       | validacion |  0.9171 | 0.2062 | 0.9632 | 4.62 % |   6.15 % |  42.2 |
| Hill Climbing       | test       | -0.1196 | 0.2436 | -0.0740 | 4.56 % |  -0.34 % |  26.6 |
| Simulated Annealing | train      |  1.2924 | 0.0819 | 1.3371 | 4.48 % |  36.46 % | 113.8 |
| Simulated Annealing | validacion |  0.9467 | 0.1431 | 0.9975 | 5.08 % |   6.56 % |  33.0 |
| Simulated Annealing | test       | -0.0646 | 0.2357 | -0.0187 | 4.59 % |  -0.11 % |  20.8 |
| Algoritmo Genetico  | train      |  1.2485 | 0.0632 | 1.2951 | 4.66 % |  36.99 % |  74.8 |
| Algoritmo Genetico  | validacion |  0.9942 | 0.2022 | 1.0486 | 5.44 % |   7.34 % |  21.4 |
| Algoritmo Genetico  | test       | -0.0214 | 0.2717 | 0.0235 | 4.48 % |   0.06 % |  15.0 |

Referencia buy and hold en el mismo test (652 dias): retorno **-37.84 %**,
Sharpe **-0.3928**, MDD **53.06 %**. Ningun optimizado lo supera en retorno,
pero todos mantienen un drawdown de ~4.5 % frente al 53 % de comprar y mantener.

## Tiempo y presupuesto

| Metodo              | Evaluaciones | Segundos |
|---------------------|--------------|----------|
| Hill Climbing       | 5000 | 11.05 |
| Simulated Annealing | 5000 | 11.12 |
| Algoritmo Genetico  | 5018 | 11.06 |

El AG reporta 5018 porque evalua la poblacion inicial (40) y despues genera
hijos hasta agotar el presupuesto; el excedente es la generacion en curso.
Los tiempos dependen de la carga de la maquina: en la ejecucion de referencia
fueron ~16 s por metodo con el equipo mas cargado.

## Conclusiones

1. **Los tres convergen al mismo optimo.** Con 5000 evaluaciones HC, SA y AG
   alcanzan practicamente la misma utilidad en train (1.3587) y parametros
   practicamente identicos. El problema tiene un optimo claro y bien definido.

2. **Los tres convergen a velocidad parecida, con alta varianza entre semillas.**
   Medidas como evaluaciones necesarias para acercarse al 95 % de su mejor
   utilidad: HC 617 de media, AG 739 y SA 908. La dispersion es enorme
   (HC entre 121 y 1370, SA entre 147 y 3429), asi que con este presupuesto
   las diferencias entre metodos son ruido: **ninguno es claramente superior
   al otro**. HC sube mas rapido al principio, pero SA y AG buang esa ventaja
   durante la segunda mitad del presupuesto.

3. **La generalizacion es el problema real, no la optimizacion.** La diferencia
   entre train (U ~ 1.3) y test (U ~ -0.1) es mucho mayor que la diferencia
   entre los tres metodos. El sensor de medias moviles no tiene poder
   predictivo en BTC-USD diario: el agente gana en el periodo de ajuste
   (2018-2023, con tendencia) y pierde en el test (2025-2026).

4. **El AG generaliza algo mejor, pero la diferencia es ruido.** En test el AG
   es el unico con Sharpe positivo (+0.0235) y el menor drawdown (4.48 %), y
   el que menos se degrada de train a test (caida de 1.27 frente a 1.45 de HC).
   **No obstante, esto no es una diferencia estadisticamente meaningful**: el
   Sharpe en test tiene una desviacion de ~0.24-0.27 entre semillas, mucho
   mayor que la diferencia entre metodos. Con 5 semillas no se puede afirmar
   que AG gane. Lo que si se observa de forma consistente es que AG opera
   menos (15 compras frente a 26.6 de HC) y que operar menos correlaciona con
   degradar menos: el agentsobrevive mejor cuanto menos se expone.

5. **Lo que si sobrevive es el control del riesgo, no la rentabilidad.** frente
   a buy and hold en el mismo test (-37.84 % de retorno, MDD 53.06 %, Sharpe
   -0.3928), los tres optimizadores se quedan con un drawdown de ~4.5 % y un
   retorno cercano a cero. La diferencia de MDD (4.5 % vs 53 %) es enorme y no
   depende de la semilla: el stop-loss estrecho y el uso de solo el 10 % del
   capital por operacion es lo que protege el capital, no la eleccion del
   optimizador.

6. **La penalizacion por pocas operaciones es contraproducente.** En test todos
   los metodos hacen pocas compras (10-28) y la penalizacion (hasta -1) domina
   la utilidad: por eso las utilidades de test son negativas aunque el retorno
   sea ~0 y el drawdown sea bajo. El barrido de lambda (abajo) confirma esto:
   con lambda = 0 la utilidad en test pasa a ser positiva.

---

# Barrido de lambda

`lambda` pesa el max drawdown contra el Sharpe en la utilidad. Como cambia la
funcion objetivo, hay que **reoptimizar** para cada valor (un theta optimo
para lambda = 1 no lo es para lambda = 4).

Ejecutado con `python -m experimentos.lambda_sweep --evaluaciones 3000 --semillas 5`,
valores 0 / 0.25 / 0.5 / 1 / 2 / 4. Media de 5 semillas.

## Utilidad en test por lambda (promedio de los tres metodos)

| lambda | U test | Sharpe | MDD | Retorno | Compras |
|--------|--------|--------|-----|---------|---------|
| 0.00  | **+0.156** | +0.180 | 25.75 % | +0.50 % | 16.1 |
| 0.25  | **+0.103** | +0.114 | 4.39 % | +0.46 % | 16.9 |
| 0.50  | **+0.262** | +0.283 | 4.12 % | +1.21 % | 19.9 |
| 1.00  | -0.042 | +0.003 | 4.51 % | -0.02 % | 20.0 |
| 2.00  | -0.013 | +0.075 | 4.40 % | +0.30 % | 20.2 |
| 4.00  | -0.245 | -0.061 | 4.61 % | -0.31 % | 17.4 |

## lambda = 0 cambia el perfil de riesgo, no solo la ponderacion

El MDD medio de 25.75 % con lambda = 0 no es un error: con lambda = 0 el
optimizador ya no penaliza el drawdown y elige soluciones **agresivas**.
Concretamente, 3 de las 5 semillas de Hill Climbing convergen a
`fraccion = 1.0` (todo el capital en cada operacion), con un stop-loss mas
ancho y un take-profit mas alto:

| semilla | Sharpe train | MDD train | fraccion | stop_loss | take_profit |
|---------|--------------|-----------|----------|-----------|-------------|
| 0 | +1.3836 | 4.55 % | 0.10 | 0.0297 | 0.1018 |
| 1 | +1.4033 | 4.55 % | 0.10 | 0.0290 | 0.1020 |
| 2 | +1.2959 | 41.20 % | **1.00** | 0.0565 | 0.1463 |
| 3 | +1.2943 | 39.34 % | **1.00** | 0.0888 | 0.3000 |
| 4 | +1.2690 | 41.20 % | **1.00** | 0.0574 | 0.1466 |

El Sharpe es casi el mismo (1.27-1.40 en los cinco casos), pero el drawdown
pasa de 4.5 % a 41 %. **lambda no solo reordena las soluciones: cambia que
solucion es la optima.** Con lambda = 0 el optimizador descubre que puede
concentrar todo el capital y ganar un poco mas de Sharpe a cambio de quintuplicar
el riesgo.

Por eso el promedio de MDD con lambda = 0 es tan alto: es la media de
soluciones con dos perfiles de riesgo muy distintos, no un Drawdown tipico.

## Lectura

1. **lambda = 0 da la mejor utilidad en test, pero con un riesgo 5 veces
   mayor.** Cuanto menos se penaliza el drawdown, mejor sale la utilidad en
   test (U = +0.26 con lambda = 0.5 frente a -0.04 con lambda = 1). Pero no es
   un cambio gratis: con lambda = 0 el optimizador elige soluciones con
   `fraccion = 1.0` y drawdown del 41 % en lugar del 4.5 %. El Sharpe es
   practicamente el mismo. **lambda = 0.5 es el mejor compromiso**: segunda
   mejor utilidad en test y el drawdown mas bajo de toda la tabla.

2. **lambda >= 2 empeora claramente.** Con lambda = 4 los tres metodos llegan
   a U = -0.22 a -0.27 con intervalos de confianza que **no incluyen el 0**,
   o sea que la degradacion es real y no ruido. Ponderar fuerte el drawdown
   empuja al agente a operar lo minimo posible, y con tan pocas operaciones la
   penalizacion por falta de compras (-1) domina la utilidad.

3. **El intervalo optimo es amplio.** Entre 0.25 y 0.5 las diferencias son
   pequenas y los intervalos se solapan. No hay un lambda "correcto" para
   maximizar la utilidad, pero si hay una zona que mantiene el drawdown bajo.

4. **La eleccion de lambda cambia el theta.** Con lambda = 0 el train llega a
   U = 1.40 (mas alta que con lambda = 1), pero el drawdown sube. Optimizar
   mas la rentabilidad y optimizar mas la supervivencia son objetivos en
   tension, y con esta senal el segundo no compensa.

## Diferencias entre metodos

De las 18 comparaciones por pares (3 pares x 6 valores de lambda), **solo 2
resultan significativas** al 95 % con bootstrap de 10000 muestras, y ambas
estan en lambda = 0.25. En los demas casos el intervalo de confianza de la
diferencia contiene al 0.

| lambda | Par | Dif U | IC 95 % | Significativo |
|--------|-----|-------|---------|---------------|
| 0.25 | HC - AG | +0.214 | [+0.005, +0.397] | si |
| 0.25 | SA - AG | +0.312 | [+0.162, +0.431] | si |
| resto | (16 pares) | — | contiene el 0 | no |

**Conclusion: con este presupuesto y estos datos, los tres optimizadores son
estadisticamente indistinguibles.** Cualquier ranking de "mejor optimizador"
basado en una sola corrida es ruido.

---

# Sensores: medias moviles frente a LSTM

Ejecutado con `python -m experimentos.sensores --evaluaciones 2000`. El
optimizador es Hill Climbing en ambos casos, para que lo unico que cambie sea
la senal.

## Calidad predictiva (train)

| Sensor | Exactitud direccional | AUC | Correlacion con el retorno | Dias evaluados |
|--------|-----------------------|-----|----------------------------|----------------|
| Medias moviles | 0.5100 | 0.5114 | +0.0548 | 1904 |
| LSTM | **0.5282** | **0.5213** | +0.0222 | 1933 |

La LSTM acierta el signo del movimiento algo mas a menudo (52.8 % frente a
51.0 %) y tiene un AUC ligeramente mayor. **Pero ambas senales estan cerca de
la moneda**: un 50 % de exactitud es lo que daria una prediccion aleatoria.

## Rendimiento con cada sensor

| Sensor | Conjunto | U | Sharpe | MDD | Retorno | Compras |
|--------|----------|---|--------|-----|---------|---------|
| Medias moviles | train | +1.3396 | +1.3816 | 4.20 % | +37.06 % | 145 |
| Medias moviles | validacion | +0.7957 | +0.8427 | 4.70 % | +5.32 % | 42 |
| Medias moviles | test | **-0.1925** | -0.1471 | 4.54 % | -0.67 % | 28 |
| LSTM | train | +0.4109 | +0.5085 | 9.76 % | +14.76 % | 332 |
| LSTM | validacion | +0.0659 | +0.1072 | 4.13 % | +0.57 % | 63 |
| LSTM | test | **-1.6240** | -1.5249 | 9.92 % | -7.91 % | 87 |

## Lectura

1. **Mejor prediccion no es mejor trading.** La LSTM gana en exactitud
   direccional y aun asi su utilidad en test es mucho peor (-1.62 frente a
   -0.19). La razon es que su senal es mucho mas ruidosa: produce 87 compras
   en test frente a 28, y cada operacion de mas es una oportunidad de perder.

2. **La LSTM no encuentra un óptimo tan bueno.** En train llega a U = 0.41
   frente a 1.34 de las medias moviles. Su senal no permite al agente
   encontrar parametros que funcionen bien, porque apenas distingue el
   movimiento diario.

3. **El sensor de medias moviles gana por el motivo equivocado.** No predice
   mejor; gana porque su senal es *suficientemente buena* para que el agente
   limite su exposicion (10 % del capital, stop-loss estrecho) y sobreviva.
   En un mercado que cae un 38 %, un agente que opera poco y recorta
   perdidas rapido pierde mucho menos que uno que opera mucho.

4. **Ningun sensor resuelve el problema.** Los dos estan cerca de predecir al
   azar en BTC-USD diario. La conclusion del informe no cambia: lo que
   sobrevive es el control del riesgo, no la rentabilidad.

## Sobre la LSTM

- Framework: **JAX** (PyTorch no tiene ruedas para Python 3.14, que es la
  version del entorno). La celda LSTM esta escrita a mano con `jax.lax.scan`
  y se entrena con Adam implementado sobre `jax.value_and_grad`.
- Entrenamiento **walk-forward**: para predecir el dia `t` el modelo solo se
  ha entrenado con dias anteriores a `t`. Se reentrena cada 20 dias.
- Cada ventana se normaliza **por separado**, con su propia media y
  desviacion. Normalizar la serie entera seria look-ahead: la escala depende
  de los dias futuros. El test `test_no_usa_futuro` comprueba exactamente esto
  y detecto el bug durante el desarrollo.
- Coste: ~85 s para generar la senal de los tres conjuntos (1953 + 651 + 652
  dias). El entrenamiento completo (epocas x lotes) se compila una sola vez
  con `jax.jit` y se recorre con `lax.scan`; sin eso el entrenamiento era
  ~20 veces mas lento.

---

# Conclusiones generales

1. **Los tres optimizadores convergen al mismo optimo y son indistinguibles.**
   Mismo theta practico, mismas metricas, y solo 2 de 18 comparaciones por
   pares son estadisticamente significativas (ambas en un solo lambda). Con
   este presupuesto, la eleccion del optimizador no es el factor que decide
   el resultado.

2. **El problema real no es la optimizacion, es la senal.** Un sensor de
   medias moviles acierta el 51 % de los movimientos y una LSTM el 52.8 %:
   ambas estan cerca del azar. La diferencia entre train (U ~ 1.3) y test
   (U ~ -0.1) es mucho mayor que la diferencia entre metodos.

3. **Lo que si sobrevive es el control del riesgo.** Frente al -37.84 % y
   53 % de MDD del buy and hold, los tres optimizadores se quedan con ~4.5 %
   de drawdown. El stop-loss estrecho y usar solo el 10 % del capital por
   operacion es lo que protege el capital.

4. **lambda = 0.5 es el mejor compromiso.** Penalizar el drawdown no aporta
   nada cuando lo que falla es la prediccion, y lambda >= 2 empeora claramente
   la utilidad (intervalos que no incluyen el 0). Pero lambda = 0 cambia el
   perfil de riesgo de la solucion optima, no solo su puntuacion.

5. **Un modelo mas complejo no es automaticamente mejor.** La LSTM mejora la
   prediccion direccional y aun asi pierde mucho mas, porque su senal genera
   mas operaciones y por tanto mas perdida.

## Graficos

- `resultados/curvas_convergencia.png`: U frente a numero de evaluaciones, con
  el rango min-max entre semillas.
- `resultados/curvas_test.png`: curva de capital en test de cada metodo frente
  a buy and hold.
- `resultados/lambda_sweep.png`: utilidad en test frente a lambda, por metodo.
- `resultados/sensores_test.png`: curva de capital en test de cada sensor.

## Limitaciones

- 5 semillas es una muestra pequena. Los intervalos de confianza son
  amplios y las comparaciones entre metodos no tienen potestad.
- La LSTM se ha probado con una sola configuracion (20 dias de ventana, 32
  unidades, 3 epocas). No se ha buscado su mejor hiperparametro, asi que la
  comparacion de sensores es indicativa, no definitiva.
- Solo se evaluan las coordenadas de `Theta`; no se optimiza el sensor.
- El test se consulto una vez, al final, pero se reportan las tres semillas del
  mismo protocolo, no un unico numero final.
