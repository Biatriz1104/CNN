'''Experimento 2: ResNet-18, VGG-16 (BN) e InceptionV3 com pesos da ImageNet-1k e ajuste fino.

Comparação controlada com o Exp. 1: mesma partição, resolução, aumento de dados, normalização,
lote, otimizador, orçamento de épocas e parada antecipada. A única diferença no treino é a
taxa de aprendizado, escolhida em uma busca própria. A rede INTEIRA é treinada.'''
from ..config import EXPERIMENTOS
from ..treino import treinar_modelo

NOME = 'exp2'
DESCRICAO = 'Arquiteturas consagradas com transferência da ImageNet-1k'


def rodar():
    for rede, sementes in EXPERIMENTOS[NOME].items():
        for semente in sementes:
            treinar_modelo(rede, NOME, semente, pretreinado=True)