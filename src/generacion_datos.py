import numpy as np
import pandas as pd
from src import config


def generar_datos(total=config.TOTAL_ENVIOS):
    print('\nGENERANDO DATOS DE ENVIOS...')
    np.random.seed(config.SEMILLA)

    distancia_km = np.random.uniform(1, 1500, total)
    peso_kg = np.random.uniform(0.1, 40, total)
    trafico = np.random.randint(1, 11, total)
    preparacion_horas = np.random.uniform(0.1, 12, total)
    paquetes = np.random.randint(1, 21, total)

    puntuacion = (
        -3.8
        + 0.85 * (distancia_km / 100)
        + 0.32 * (trafico - 5)
        + 0.55 * (preparacion_horas - 2)
        + 0.08 * ((peso_kg - 20) / 5)
        + 0.18 * (paquetes - 2)
    )
    probabilidad = 1 / (1 + np.exp(-puntuacion))
    retraso = (np.random.random(total) < probabilidad).astype(int)

    datos = pd.DataFrame({
        'distancia_km': distancia_km,
        'peso_kg': peso_kg,
        'trafico': trafico,
        'preparacion_horas': preparacion_horas,
        'paquetes': paquetes,
        'retraso': retraso,
    })

    print(datos.head())
    datos.info()
    print(datos.describe())
    print(datos['retraso'].value_counts())

    datos.to_csv(config.ruta(config.DIR_DATOS, 'envios_logistica.csv'), index=False)
    print('\nDATOS GENERADOS:', len(datos))
    return datos