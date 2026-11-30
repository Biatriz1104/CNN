'''Fábrica de modelos (as 3 consagradas + a topologia própria) e documentação da FolhaNet.'''
import json

import pandas as pd
import torch
import torch.nn as nn
from torchinfo import summary
from torchvision import models

from .config import *
from . import dados as bd
from .topologia import FolhaNet, campo_receptivo
from .utils import display


# ------------------------------------------------------------------
# Versão da FolhaNet em uso (escolhida pela busca de topologia, item 4.1.4)
# ------------------------------------------------------------------
_CONFIG_FOLHANET = None

def definir_config_folhanet(config):
    '''Fixa a versão da FolhaNet usada por criar_modelo (chamada por treino.buscar_topologia).'''
    global _CONFIG_FOLHANET
    _CONFIG_FOLHANET = config

def config_folhanet():
    '''Versão da FolhaNet em uso: a definida nesta execução; senão a salva em
    topologia_escolhida.json (ex.: na análise); senão a versão padrão do config.'''
    global _CONFIG_FOLHANET
    if _CONFIG_FOLHANET is None:
        arq = DIR_SAIDA / 'topologia_escolhida.json'
        if not arq.exists():
            return VARIACOES_FOLHANET.get(TOPOLOGIA_PADRAO, {})   # sem cache: a busca ainda pode rodar
        _CONFIG_FOLHANET = json.loads(arq.read_text(encoding='utf-8'))['config']
    return _CONFIG_FOLHANET


# ------------------------------------------------------------------
# 4.1 Fábrica de modelos
# ------------------------------------------------------------------
def criar_modelo(nome, n_classes=None, pretreinado=False, config=None):
    '''Cria o modelo `nome` com `n_classes` saídas (padrão: K).
    pretreinado=False: pesos ALEATÓRIOS (Exp. 1 e 3; também usado para carregar checkpoints).
    pretreinado=True : pesos oficiais da ImageNet-1k, com a saída trocada (Exp. 2).
    config: só para a FolhaNet; None = versão em uso (config_folhanet()).'''
    if n_classes is None:
        n_classes = bd.K
    if pretreinado:
        return _criar_pretreinado_imagenet(nome, n_classes)
    if nome == 'resnet18':
        return models.resnet18(weights=None, num_classes=n_classes)
    if nome == 'vgg16_bn':
        return models.vgg16_bn(weights=None, num_classes=n_classes)
    if nome == 'inception_v3':
        # aux_logits=True: mantém o classificador auxiliar (também com 38 saídas).
        # transform_input=True: MESMA arquitetura do Exp. 2 (ver _criar_pretreinado_imagenet).
        # É só uma conta fixa dentro da rede, sem pesos; numa rede aleatória não muda nada de
        # relevante, mas garante que o Exp. 1 e o Exp. 2 usem exatamente o mesmo modelo e que
        # os checkpoints do Exp. 2 sejam recarregados corretamente na análise.
        return models.inception_v3(weights=None, num_classes=n_classes, aux_logits=True,
                                   transform_input=True, init_weights=True)
    if nome == 'folhanet':
        return FolhaNet(n_classes, **(config if config is not None else config_folhanet()))
    raise ValueError(f'Modelo desconhecido: {nome}')

def _criar_pretreinado_imagenet(nome, n_classes):
    '''Carrega a rede com 1.000 classes e pesos IMAGENET1K_V1 e só então troca a(s) saída(s).
    Nenhuma camada é congelada: a rede inteira é ajustada.'''
    if nome == 'resnet18':
        modelo = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
        modelo.fc = nn.Linear(modelo.fc.in_features, n_classes)
    elif nome == 'vgg16_bn':
        modelo = models.vgg16_bn(weights=models.VGG16_BN_Weights.IMAGENET1K_V1)
        modelo.classifier[6] = nn.Linear(modelo.classifier[6].in_features, n_classes)
    elif nome == 'inception_v3':
        # Os pesos oficiais da InceptionV3 foram treinados (no TensorFlow) com pixels em [-1, 1],
        # e não com a normalização da ImageNet. transform_input=True converte, dentro da rede,
        # a nossa entrada normalizada pela ImageNet para essa escala. Com False, a rede
        # pré-treinada receberia entradas numa escala diferente da do seu treino original.
        # O pré-processamento do lado de fora continua IDÊNTICO em todos os experimentos.
        modelo = models.inception_v3(weights=models.Inception_V3_Weights.IMAGENET1K_V1,
                                     transform_input=True)
        modelo.fc = nn.Linear(modelo.fc.in_features, n_classes)
        modelo.AuxLogits.fc = nn.Linear(modelo.AuxLogits.fc.in_features, n_classes)
    else:
        raise ValueError(f'Não há pesos da ImageNet admitidos para: {nome}')
    return modelo

def carregar_pretreino(modelo, caminho):
    '''Copia para `modelo` os pesos de um pré-treino próprio (Exp. 4), exceto a camada densa
    final, que tem outro nº de classes (200 no Tiny ImageNet) e fica com a inicialização aleatória.'''
    estado = torch.load(caminho, map_location='cpu', weights_only=True)
    estado = {k: v for k, v in estado.items() if not k.startswith('classificador.')}
    faltando, inesperadas = modelo.load_state_dict(estado, strict=False)
    assert not inesperadas and all(k.startswith('classificador.') for k in faltando),         f'Pesos incompatíveis: faltando={faltando}, inesperadas={inesperadas}'
    return modelo

def contar_parametros(modelo):
    '''Número de parâmetros treináveis.'''
    return sum(p.numel() for p in modelo.parameters() if p.requires_grad)


# ------------------------------------------------------------------
# 4.3 Documentação da FolhaNet: tabela camada a camada, parâmetros e campo receptivo
# ------------------------------------------------------------------
def documentar_folhanet():
    folhanet = criar_modelo('folhanet').to(DEVICE)       # versão em uso (após a busca de topologia)
    n_par_folhanet = contar_parametros(folhanet)
    assert n_par_folhanet <= 5_000_000, 'A topologia própria excede 5 M parâmetros!'

    # Resumo detalhado (formato de saída e nº de parâmetros por camada) via torchinfo
    estat = summary(folhanet, input_size=(1, 3, 224, 224), col_names=('output_size', 'num_params'),
                    depth=3, verbose=0)
    print(estat)

    # Tabela compacta (bloco a bloco) para o relatório, com ganchos (hooks) de forward
    linhas, ganchos = [], []
    def registrar(nome):
        def gancho(modulo, entrada, saida):
            linhas.append({'camada': nome, 'saída (C×H×W)': '×'.join(map(str, saida.shape[1:])),
                           'parâmetros': contar_parametros(modulo)})
        return gancho
    rotulos_tronco = ['conv 3×3, passo 2', 'depthwise 3×3', 'pointwise 1×1']
    for i, (m, rotulo) in enumerate(zip(folhanet.tronco, rotulos_tronco)):
        ganchos.append(m.register_forward_hook(registrar(f'tronco.{i} ({rotulo})')))
    for e, estagio in enumerate(folhanet.estagios):
        for b, bloco in enumerate(estagio):
            k = folhanet.config_estagios[e][2]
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
    n_par_resnet = contar_parametros(criar_modelo('resnet18'))
    # Resumo da versão em uso, em arquivo (o relatório exige o campo receptivo final)
    arq_topo = DIR_SAIDA / 'topologia_escolhida.json'
    versao = json.loads(arq_topo.read_text(encoding='utf-8'))['nome'] if arq_topo.exists() else TOPOLOGIA_PADRAO
    pd.DataFrame([{'versão': versao, 'parâmetros': n_par_folhanet,
                   '% da ResNet-18': n_par_folhanet / n_par_resnet,
                   'MACs (224×224, G)': estat.total_mult_adds / 1e9,
                   'campo receptivo (px)': rf, 'salto acumulado (px)': salto,
                   'cobre 224×224': rf >= 224}]).to_csv(DIR_TAB / 'folhanet_resumo.csv', index=False)
    print(f'FolhaNet: {n_par_folhanet:,} parâmetros ({n_par_folhanet / n_par_resnet:.0%} da ResNet-18)')
    print(f'Campo receptivo teórico final: {rf}×{rf} pixels (salto acumulado = {salto}); '
          + ('cobre toda a imagem de 224×224.' if rf >= 224 else f'NÃO cobre a imagem inteira (224×224).'))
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
