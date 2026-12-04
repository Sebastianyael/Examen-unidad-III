import joblib
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from src import config


def segmentar_clusters(datos, n_clusters=3):
    print('\n' + '=' * 65)
    print('ACTIVIDAD 3: K-MEANS')
    print('=' * 65)

    escalador = StandardScaler()
    X_escalado = escalador.fit_transform(datos[config.VARIABLES])

    modelo = KMeans(n_clusters=n_clusters, random_state=config.SEMILLA, n_init=10)
    datos['cluster'] = modelo.fit_predict(X_escalado)

    print('\nCANTIDAD POR CLUSTER:')
    print(datos['cluster'].value_counts().sort_index())

    perfil = datos.groupby('cluster')[config.VARIABLES + ['retraso']].mean()
    perfil['porcentaje_retrasos'] = datos.groupby('cluster')['retraso'].mean() * 100
    print('\nPERFILES DE CLUSTERS:')
    print(perfil)
    perfil.to_csv(config.ruta(config.DIR_RESULTADOS, 'perfil_clusters.csv'))

    muestra = datos.sample(15000, random_state=config.SEMILLA)
    plt.figure(figsize=(9, 6))
    plt.scatter(muestra['distancia_km'], muestra['peso_kg'], c=muestra['cluster'], alpha=0.5)
    plt.xlabel('Distancia km')
    plt.ylabel('Peso kg')
    plt.title('Segmentacion de envios')
    plt.savefig(config.ruta(config.DIR_RESULTADOS, 'segmentacion_kmeans.png'))
    plt.close()

    joblib.dump(modelo, config.ruta(config.DIR_MODELOS, 'kmeans.joblib'))
    joblib.dump(escalador, config.ruta(config.DIR_MODELOS, 'escalador.joblib'))
    datos.to_csv(config.ruta(config.DIR_RESULTADOS, 'envios_segmentados.csv'), index=False)
    return datos, modelo, escalador