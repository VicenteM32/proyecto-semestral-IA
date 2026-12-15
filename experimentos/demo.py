"""Corre el agente con parametros por defecto.  Uso: python -m experimentos.demo

Solo comprueba que el sistema funciona; usa el primer 60 % de los datos
para no mirar el periodo reservado a las pruebas.
"""
from agente.agente import Theta
from datos.descargar import cargar
from sensor.base import sensor
from simulador.simulador import simular
from simulador.utilidad import max_drawdown, sharpe, utilidad


def main():
    datos = cargar()
    datos = datos.iloc[: int(len(datos) * 0.6)]
    p, theta = sensor(datos), Theta()
    res = simular(datos, p, theta)
    print(f"Periodo: {datos.index[0].date()} a {datos.index[-1].date()}")
    print(f"Compras: {res.compras}")
    print(f"Retorno: {res.capital.iloc[-1] - 1:.1%}")
    print(f"Sharpe:  {sharpe(res.capital):.2f}")
    print(f"MDD:     {max_drawdown(res.capital):.1%}")
    print(f"U:       {utilidad(theta, datos, p):.2f}")


if __name__ == "__main__":
    main()
