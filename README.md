# README tentativo

# Agente basado en utilidad para trading algoritmico

Comparacion de Hill Climbing, Simulated Annealing y un Algoritmo Genetico para
optimizar un agente de trading en simulacion (BTC-USD diario). Sin dinero real.

## Uso (desde esta carpeta)

    python -m venv .venv
    .venv\Scripts\activate
    pip install -r requirements.txt
    python -m unittest -v
    python -m datos.descargar
    python -m experimentos.demo

El CSV descargado es la copia fija para todos los experimentos: compartirlo en el repositorio.

## Interfaces

- `sensor(datos) -> p`: probabilidad de subida por dia, sin usar datos futuros.
- `simular(datos, p, theta) -> Resultado(capital, compras)`
- `utilidad(theta, datos, p, lam) -> float`: es lo que maximizan los optimizadores.
- `Theta.desde_vector(v)` y `LIMITES`: para trabajar con vectores.

## Carpetas

`datos/`, `sensor/`, `agente/`, `simulador/`, `optimizadores/` (pendiente: HC, SA, AG),
`experimentos/`, `pruebas/`.
