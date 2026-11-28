'''Experimento 4: topologia própria (FolhaNet) com pré-treino da equipe no Tiny ImageNet.

1) Pré-treino UMA vez (semente principal) no Tiny ImageNet, 200 classes, 64×64 nativo.
   A base é baixada automaticamente na primeira execução (ver pretreino.baixar_tiny).
2) Ajuste fino no PlantVillage com o MESMO protocolo do Exp. 2: 224×224, mesmo aumento de dados,
   normalização, lote, otimizador, escalonamento e parada antecipada; a rede inteira é treinada,
   só a camada densa final é trocada (200 -> 38 saídas). A LR é a do ajuste fino (busca da Seção 6).

Limitação a declarar: o pré-treino é em 64×64 e o ajuste fino em 224×224 (escala ~3,5× diferente),
e a base de pré-treino é ~13× menor que a ImageNet-1k do Exp. 2.'''
from ..config import EXPERIMENTOS
from ..pretreino import pretreinar_folhanet
from ..treino import treinar_modelo

NOME = 'exp4'
DESCRICAO = 'Topologia própria com pré-treino da equipe (Tiny ImageNet)'


def rodar():
    pesos = pretreinar_folhanet()
    for rede, sementes in EXPERIMENTOS[NOME].items():
        for semente in sementes:
            treinar_modelo(rede, NOME, semente, pesos=pesos, nome_pesos='Tiny ImageNet (equipe)')
