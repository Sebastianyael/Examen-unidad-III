from src import config


def verificar(datos):
    print('\n' + '=' * 65)
    print('VERIFICACION GENERAL')
    print('=' * 65)

    print('Total de registros:', len(datos))
    print('Columnas:', list(datos.columns))
    print('Valores nulos:', datos.isnull().sum().sum())
    print('Cantidad de clusters:', datos['cluster'].nunique())

    assert len(datos) == config.TOTAL_ENVIOS
    assert datos.isnull().sum().sum() == 0
    assert datos['cluster'].nunique() == 3
    assert datos['retraso'].isin([0, 1]).all()

    print('\nTODAS LAS VALIDACIONES FUERON CORRECTAS.')
    print('\nPROYECTO FINALIZADO.')