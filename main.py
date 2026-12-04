import argparse
import matplotlib

matplotlib.use('Agg')  # debe ir antes de importar pyplot en los módulos

from src import config
from src.generacion_datos import generar_datos
from src.random_forest import entrenar_random_forest
from src.kmeans import segmentar_clusters
from src.verificacion import verificar


def main():
    parser = argparse.ArgumentParser(description='Sistema inteligente de logistica')
    parser.add_argument('--sin-cnn', action='store_true', help='omite la actividad 4 (CNN)')
    args = parser.parse_args()

    config.configurar()
    datos = generar_datos()
    entrenar_random_forest(datos)
    datos, _, _ = segmentar_clusters(datos)

    if config.EJECUTAR_CNN and not args.sin_cnn:
        from src.cnn import entrenar_cnn
        entrenar_cnn()

    verificar(datos)


if __name__ == '__main__':
    main()