'''Fábrica de modelos (as 3 consagradas + a topologia própria) e documentação da FolhaNet.'''
import pandas as pd
import torch
from torchinfo import summary
from torchvision import models

from .config import *
from . import dados as bd
from .topologia import FolhaNet, campo_receptivo
from .utils import display


# ------------------------------------------------------------------
# 4.1 Fábrica de modelos
# ------------------------------------------------------------------
def criar_modelo(nome, n_classes=None):
    '''Cria o modelo `nome` com pesos ALEATÓRIOS e `n_classes` saídas (padrão: K).'''
    if n_classes is None:
        n_classes = bd.K
    if nome == 'resnet18':
        return models.resnet18(weights=None, num_classes=n_classes)
    if nome == 'vgg16_bn':
        return models.vgg16_bn(weights=None, num_classes=n_classes)
    if nome == 'inception_v3':
        # aux_logits=True: mantém o classificador auxiliar (também com 38 saídas).
        # transform_input=False: a normalização já foi feita pelas nossas transformações.
        return models.inception_v3(weights=None, num_classes=n_classes, aux_logits=True,
                                   transform_input=False, init_weights=True)
    if nome == 'folhanet':
        return FolhaNet(n_classes)
    raise ValueError(f'Modelo desconhecido: {nome}')

def contar_parametros(modelo):
    '''Número de parâmetros treináveis.'''
    return sum(p.numel() for p in modelo.parameters() if p.requires_grad)


# ------------------------------------------------------------------
# 4.3 Documentação da FolhaNet: tabela camada a camada, parâmetros e campo receptivo
# ------------------------------------------------------------------
def documentar_folhanet():
    folhanet = FolhaNet(bd.K).to(DEVICE)
    n_par_folhanet = contar_parametros(folhanet)
    assert n_par_folhanet <= 5_000_000, 'A topologia própria excede 5 M parâmetros!'

    # Resumo detalhado (formato de saída e nº de parâmetros por camada) via torchinfo
    print(summary(folhanet, input_size=(1, 3, 224, 224), col_names=('output_size', 'num_params'),
                  depth=3, verbose=0))

    # Tabela compacta (bloco a bloco) para o relatório, com ganchos (hooks) de forward
    linhas, ganchos = [], []
    def registrar(nome):
        def gancho(modulo, entrada, saida):
            linhas.append({'camada': nome, 'saída (C×H×W)': '×'.join(map(str, saida.shape[1:])),
                           'parâmetros': contar_parametros(modulo)})
        return gancho
    for i, m in enumerate(folhanet.tronco):
        ganchos.append(m.register_forward_hook(registrar(f'tronco.{i} (conv 3×3)')))
    for e, estagio in enumerate(folhanet.estagios):
        for b, bloco in enumerate(estagio):
            k = FolhaNet.ESTAGIOS[e][2]
            ganchos.append(bloco.register_forward_hook(registrar(f'estágio {e+1}, bloco {b+1} (sep. {k}×{k})')))
    ganchos.append(folhanet.pool.register_forward_hook(registrar('pooling global (média)')))
    ganchos.append(folhanet.classificador.register_forward_hook(registrar('densa + softmax')))
    folhanet.eval()
    with torch.no_grad():
        folhanet(torch.zeros(1, 3, 224, 224).to(DEVICE))
    for g in ganchos:
        g.remove()
    tabela_folhanet = pd.DataFrame(linhas)
    tabela_folhanet.to_csv(DIR_TAB / 'folhanet_camada_a_camada.csv', index=False)
    display(tabela_folhanet)

    rf, salto = campo_receptivo(folhanet)
    print(f'FolhaNet: {n_par_folhanet:,} parâmetros ({n_par_folhanet / contar_parametros(criar_modelo("resnet18")):.0%} da ResNet-18)')
    print(f'Campo receptivo teórico final: {rf}×{rf} pixels (salto acumulado = {salto}); '
          f'cobre toda a imagem de 224×224.')
    print('Resoluções diferentes também funcionam:',
          [tuple(folhanet(torch.zeros(1, 3, s, s).to(DEVICE)).shape) for s in (64, 224, 299)])
    del folhanet


# ------------------------------------------------------------------
# 4.4 Comparação de tamanho entre as quatro redes
# ------------------------------------------------------------------
def tabela_parametros():
    tab_param = pd.DataFrame([{'rede': NOMES_EXIBICAO[n], 'entrada': f'{TAMANHO_ENTRADA[n]}×{TAMANHO_ENTRADA[n]}',
                               'parâmetros (M)': contar_parametros(criar_modelo(n)) / 1e6}
                              for n in ['resnet18', 'vgg16_bn', 'inception_v3', 'folhanet']])
    display(tab_param.style.format({'parâmetros (M)': '{:.2f}'}))
