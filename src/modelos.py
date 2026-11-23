"""Cria cada uma das redes com saída de 38 classes.

    criar_modelo("resnet18", pretreinado=False)   # Exp. 1
    criar_modelo("resnet18", pretreinado=True)    # Exp. 2 (pesos oficiais ImageNet-1k)
    criar_modelo("folhanet")                      # Exp. 3 e 4 (topologia própria)
"""
import torch.nn as nn
from torchvision import models

from . import config as C
from .topologia_propria import criar_folhanet

RESOLUCAO = C.RESOLUCAO


def criar_modelo(nome, pretreinado=False, variante=None, n_classes=C.NUM_CLASSES):
    """`variante` e `n_classes` só valem para a FolhaNet (busca de variantes e pré-treino
    com 200 classes). Sem `variante`, usa a versão final de config.VARIANTE_FOLHANET."""
    if nome == "resnet18":
        pesos = models.ResNet18_Weights.IMAGENET1K_V1 if pretreinado else None
        rede = models.resnet18(weights=pesos)
        # a última camada (fc) tinha 1000 saídas (ImageNet) -> 38
        rede.fc = nn.Linear(rede.fc.in_features, C.NUM_CLASSES)

    elif nome == "vgg16_bn":
        pesos = models.VGG16_BN_Weights.IMAGENET1K_V1 if pretreinado else None
        rede = models.vgg16_bn(weights=pesos)
        # na VGG a saída é a última camada do bloco "classifier" (índice 6)
        rede.classifier[6] = nn.Linear(rede.classifier[6].in_features, C.NUM_CLASSES)

    elif nome == "inception_v3":
        pesos = models.Inception_V3_Weights.IMAGENET1K_V1 if pretreinado else None
        # aux_logits=True: mantém o classificador auxiliar
        # transform_input=True nos DOIS experimentos, para a arquitetura ser idêntica
        rede = models.inception_v3(weights=pesos, aux_logits=True,
                                  transform_input=True, init_weights=not pretreinado)
        rede.fc = nn.Linear(rede.fc.in_features, C.NUM_CLASSES)
        # a saída do classificador auxiliar também vira 38
        rede.AuxLogits.fc = nn.Linear(rede.AuxLogits.fc.in_features, C.NUM_CLASSES)

    elif nome == "folhanet":
        # pesos aleatórios (Exp. 3); no Exp. 4 o pré-treino é carregado em execucao.py
        rede = criar_folhanet(n_classes, variante or C.VARIANTE_FOLHANET)

    else:
        raise ValueError(f"modelo desconhecido: {nome}")

    return rede
