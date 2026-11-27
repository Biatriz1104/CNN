'''Experimento 1: ResNet-18, VGG-16 (BN) e InceptionV3 com pesos aleatórios, treinadas do zero.'''
from ..config import EXPERIMENTOS
from ..treino import treinar_modelo

NOME = 'exp1'
DESCRICAO = 'Arquiteturas consagradas treinadas do zero'


# ------------------------------------------------------------------
# 7.1 Treino do Experimento 1
# ------------------------------------------------------------------
def rodar():
    for rede, sementes in EXPERIMENTOS[NOME].items():
        for semente in sementes:
            treinar_modelo(rede, NOME, semente)
