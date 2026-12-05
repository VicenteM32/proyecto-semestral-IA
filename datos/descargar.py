# Descarga BTC-USD diario y lo guarda en CSV. python -m datos.descargar
from pathlib import Path
import pandas as pd

RUTA = Path(__file__).parent / "btc_usd_diario.csv"
INICIO, FIN = "2018-01-01", "2026-12-01"  # FIN no se incluye


def descargar():
    import yfinance as yf

    df = yf.Ticker("BTC-USD").history(start=INICIO, end=FIN, interval="1d", auto_adjust=True)
    if df.empty:
        raise RuntimeError("yfinance no devolvio datos; reintentar mas tarde.")
    df = df[["Open", "High", "Low", "Close", "Volume"]].dropna()
    df.index = pd.Index(df.index.strftime("%Y-%m-%d"), name="Date")
    df.to_csv(RUTA)
    print(f"{len(df)} filas ({df.index[0]} a {df.index[-1]}) guardadas en {RUTA}")


def cargar(ruta=RUTA):
    return pd.read_csv(ruta, index_col="Date", parse_dates=True)


if __name__ == "__main__":
    if RUTA.exists():
        print(f"Ya existe {RUTA}. Es la copia fija de los experimentos; no se sobrescribe.")
    else:
        descargar()
