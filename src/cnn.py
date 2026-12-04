import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from src import config


class RedCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, 3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.pool = nn.MaxPool2d(2)
        self.relu = nn.ReLU()
        self.fc1 = nn.Linear(64 * 7 * 7, 128)
        self.fc2 = nn.Linear(128, 10)

    def forward(self, x):
        x = self.pool(self.relu(self.conv1(x)))
        x = self.pool(self.relu(self.conv2(x)))
        x = x.view(x.size(0), -1)
        x = self.relu(self.fc1(x))
        return self.fc2(x)


def _cargar_mnist():
    transformacion = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,)),
    ])
    ruta = config.ruta(config.DIR_DATOS, 'MNIST')
    entrenamiento = datasets.MNIST(ruta, train=True, download=True, transform=transformacion)
    prueba = datasets.MNIST(ruta, train=False, download=True, transform=transformacion)
    return (DataLoader(entrenamiento, batch_size=128, shuffle=True),
            DataLoader(prueba, batch_size=256, shuffle=False),
            prueba)


def _entrenar(modelo, cargador, dispositivo, epocas):
    perdida = nn.CrossEntropyLoss()
    optimizador = optim.Adam(modelo.parameters(), lr=0.001)
    for epoca in range(epocas):
        modelo.train()
        total = 0
        for imagenes, etiquetas in cargador:
            imagenes, etiquetas = imagenes.to(dispositivo), etiquetas.to(dispositivo)
            optimizador.zero_grad()
            error = perdida(modelo(imagenes), etiquetas)
            error.backward()
            optimizador.step()
            total += error.item()
        print(f'Epoca {epoca + 1}: Perdida {total / len(cargador):.4f}')


def _evaluar(modelo, cargador, dispositivo):
    modelo.eval()
    correctos = 0
    total = 0
    with torch.no_grad():
        for imagenes, etiquetas in cargador:
            imagenes, etiquetas = imagenes.to(dispositivo), etiquetas.to(dispositivo)
            predicho = modelo(imagenes).argmax(dim=1)
            correctos += (predicho == etiquetas).sum().item()
            total += etiquetas.size(0)
    return correctos / total


def _prediccion_individual(modelo, prueba, dispositivo):
    imagen, real = prueba[0]
    with torch.no_grad():
        salida = modelo(imagen.unsqueeze(0).to(dispositivo))
        predicho = salida.argmax(dim=1).item()
    print('Numero real:', real)
    print('Numero reconocido:', predicho)
    plt.figure(figsize=(5, 5))
    plt.imshow(imagen.squeeze().numpy() * 0.3081 + 0.1307, cmap='gray')
    plt.title(f'Real: {real} | Predicho: {predicho}')
    plt.axis('off')
    plt.savefig(config.ruta(config.DIR_RESULTADOS, 'prediccion_cnn.png'))
    plt.close()


def entrenar_cnn(epocas=5):
    print('\n' + '=' * 65)
    print('ACTIVIDAD 4: CNN')
    print('=' * 65)

    dispositivo = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print('Dispositivo:', dispositivo)

    cargador_entrenamiento, cargador_prueba, prueba = _cargar_mnist()
    modelo = RedCNN().to(dispositivo)

    _entrenar(modelo, cargador_entrenamiento, dispositivo, epocas)
    accuracy = _evaluar(modelo, cargador_prueba, dispositivo)
    print('\nACCURACY CNN:', round(accuracy * 100, 2), '%')

    _prediccion_individual(modelo, prueba, dispositivo)
    torch.save(modelo.state_dict(), config.ruta(config.DIR_MODELOS, 'cnn_logistica.pth'))
    return modelo, accuracy