import os
import numpy as np

SEMILLA = 42
TOTAL_ENVIOS = 1_000_000
EJECUTAR_CNN = True

DIR_DATOS = 'datos'
DIR_MODELOS = 'modelos'
DIR_RESULTADOS = 'resultados'

VARIABLES = ['distancia_km', 'peso_kg', 'trafico', 'preparacion_horas', 'paquetes']


def configurar():
    import torch
    print('=' * 65)
    print('SISTEMA INTELIGENTE DE LOGISTICA')
    print('LOGISTICA MEXICANA S.A. DE C.V.')
    print('=' * 65)
    np.random.seed(SEMILLA)
    torch.manual_seed(SEMILLA)
    for carpeta in (DIR_DATOS, DIR_MODELOS, DIR_RESULTADOS):
        os.makedirs(carpeta, exist_ok=True)


def ruta(carpeta, archivo):
    return os.path.join(carpeta, archivo)