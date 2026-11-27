'''Experimento 3: topologia própria (FolhaNet) com pesos aleatórios, treinada do zero.'''
from ..config import EXPERIMENTOS
from ..treino import treinar_modelo

NOME = 'exp3'
DESCRICAO = 'Topologia própria treinada do zero'


# ------------------------------------------------------------------
# 8.1 Treino do Experimento 3
# ------------------------------------------------------------------
def rodar():
    for rede, sementes in EXPERIMENTOS[NOME].items():
        for semente in sementes:
            treinar_modelo(rede, NOME, semente)
