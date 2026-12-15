"""Analisis estadistico de los resultados: intervalos y bootstrap.

Con pocas semillas la media no basta. Este modulo da intervalos de confianza
al 95 % del percentil (bootstrap) y compara dos grupos de resultados para
saber si la diferencia entre metodos es distinguishable del ruido.
"""
import numpy as np


def bootstrap_media(valores, n_muestras: int = 10000, semilla: int = 0,
                    alpha: float = 0.05) -> tuple:
    """Intervalo de confianza al (1 - alpha) de la media, por bootstrap.

    Devuelve (media, limite_inferior, limite_superior).
    """
    valores = np.asarray(valores, dtype=float)
    n = len(valores)
    if n == 0:
        return float("nan"), float("nan"), float("nan")
    if n == 1:
        v = float(valores[0])
        return v, v, v

    rng = np.random.default_rng(semilla)
    indices = rng.integers(0, n, size=(n_muestras, n))
    medias = valores[indices].mean(axis=1)
    inferior = float(np.percentile(medias, 100 * alpha / 2))
    superior = float(np.percentile(medias, 100 * (1 - alpha / 2)))
    return float(valores.mean()), inferior, superior


def bootstrap_diferencia(grupo_a, grupo_b, n_muestras: int = 10000,
                         semilla: int = 0, alpha: float = 0.05) -> dict:
    """Bootstrap de la diferencia de medias entre dos grupos independientes.

    Devuelve la diferencia observada y su intervalo. Si el intervalo contiene
    al 0, la diferencia no es distinguible del ruido.
    """
    a = np.asarray(grupo_a, dtype=float)
    b = np.asarray(grupo_b, dtype=float)
    if len(a) == 0 or len(b) == 0:
        return {"diferencia": float("nan"), "inferior": float("nan"),
                "superior": float("nan"), "significativo": False}

    rng = np.random.default_rng(semilla)
    dif_observada = float(a.mean() - b.mean())

    if len(a) == 1 and len(b) == 1:
        return {"diferencia": dif_observada, "inferior": dif_observada,
                "superior": dif_observada, "significativo": False}

    medias_a = a[rng.integers(0, len(a), size=(n_muestras, len(a)))].mean(axis=1)
    medias_b = b[rng.integers(0, len(b), size=(n_muestras, len(b)))].mean(axis=1)
    difs = medias_a - medias_b
    inferior = float(np.percentile(difs, 100 * alpha / 2))
    superior = float(np.percentile(difs, 100 * (1 - alpha / 2)))
    # Significativo si el intervalo del 95 % NO contiene el 0.
    significativo = (inferior > 0) or (superior < 0)
    return {"diferencia": dif_observada, "inferior": inferior,
            "superior": superior, "significativo": bool(significativo)}


def intervalo_tradicional(valores, alpha: float = 0.05) -> tuple:
    """Intervalo de confianza clasico (t de Student) de la media.

    Se incluye como contraste al bootstrap: con pocas muestras y datos que no
    son normales, el bootstrap suele ser mas fiable. Requiere scipy; si no esta
    instalado devuelve None.
    """
    valores = np.asarray(valores, dtype=float)
    n = len(valores)
    if n < 2:
        v = float(valores[0]) if n else float("nan")
        return v, v, v

    try:
        from scipy import stats
    except ImportError:
        return None

    sem = valores.std(ddof=1) / np.sqrt(n)
    crit = float(stats.t.ppf(1 - alpha / 2, df=n - 1))
    return float(valores.mean()), float(valores.mean() - crit * sem), \
        float(valores.mean() + crit * sem)
