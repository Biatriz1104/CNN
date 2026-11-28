'''Configuração geral: todos os "botões" do experimento e as pastas de saída.'''
import os
from pathlib import Path

import torch

# =====================================================================
# 0.3 CONFIGURAÇÃO GERAL: todos os "botões" do experimento ficam aqui
# =====================================================================

# --- Modo de execução -------------------------------------------------
# True roda o pipeline inteiro com ~10% dos dados e 2 épocas, só para conferir
# que nada quebra. Para os resultados oficiais, use False.
MODO_RAPIDO = os.environ.get('PP02_RAPIDO') == '1'

# Pelo protocolo (Seção 5), o TESTE é usado UMA única vez, com os modelos já
# congelados, e nenhuma decisão pode ser revista depois de olhar para ele.
#   False -> todas as análises usam a VALIDAÇÃO (use enquanto ajusta a topologia/LR);
#   True  -> as análises finais usam o TESTE (o modelo final continua sendo escolhido
#            pela validação). No projeto completo, o ideal é liberar o teste só
#            quando os 8 modelos (Exp. 1 a 4) estiverem prontos.
LIBERAR_TESTE = False

# --- Protocolo experimental (IDÊNTICO para todas as redes) -------------
SEMENTE_PARTICAO   = 42    # semente fixa da partição 70/15/15
FRACAO_TREINO      = 1.0   # subamostra estratificada fixa do treino (mínimo 0.5 pelo enunciado)
TAM_LOTE           = 64    # mesmo tamanho de lote para todas as redes
MAX_EPOCAS         = 30    # orçamento máximo de épocas
PACIENCIA          = 6     # parada antecipada: nº de épocas sem melhora da F1 macro de validação
EPOCAS_AQUECIMENTO = 2     # aquecimento linear da taxa de aprendizado (estabiliza o treino do zero)

# Otimizador: SGD com momento de Nesterov, o mesmo para todas as redes.
LR               = 0.01    # taxa de aprendizado inicial (pode ser recalibrada na Seção 6)
MOMENTO          = 0.9
DECAIMENTO_PESOS = 5e-4    # regularização L2 (weight decay)
CLIP_GRAD        = 5.0     # limita a norma do gradiente (evita explosões no início do treino do zero)
PESO_AUX_INCEPTION = 0.4   # peso da perda do classificador auxiliar da InceptionV3 (valor do artigo original)

# --- Busca de hiperparâmetros (orçamento DECLARADO) --------------------
BUSCAR_LR   =  True                 # True: calibra a LR na ResNet-18 e a transfere para as demais redes
GRADE_LR    = [0.003, 0.01, 0.03]    # 3 configurações...
EPOCAS_BUSCA = 5                     # ...de 5 épocas cada, na ResNet-18, semente 42 (≈ 15 épocas de GPU)

# Ajuste fino (pesos pré-treinados): usa o mesmo escalonamento (aquecimento + cosseno);
# muda só a LR, em geral menor para não destruir as características já aprendidas.
LR_AJUSTE       = 0.001                    # usada se BUSCAR_LR = False
GRADE_LR_AJUSTE = [0.0003, 0.001, 0.003]   # 3 configurações, ResNet-18, semente 42

# --- Busca da topologia própria (item 4.1.4): variações da FolhaNet ---------
# Cada variação muda UMA decisão da versão base (ver topologia.py):
#   D5 profundidade (rasa), D3 larguras (larga), D4 kernel depthwise (kernel5).
# Formato de 'estagios': (canais de saída, nº de blocos, kernel depthwise) por estágio.
# Orçamento DECLARADO: 4 variações × 5 épocas, semente 42, LR do treino do zero.
# Escolha pela F1 macro de validação (protocolo do Exp. 3); empate -> menos parâmetros.
# A vencedora é usada SEM alteração nos Exp. 3 e 4 (só a camada de saída muda no Exp. 4).
BUSCAR_TOPOLOGIA = True
EPOCAS_VARIACAO  = 5
VARIACOES_FOLHANET = {
    'base':    {'estagios': [(64, 2, 3), (128, 2, 3), (256, 2, 3), (512, 2, 3)]},
    'rasa':    {'estagios': [(64, 1, 3), (128, 1, 3), (256, 1, 3), (512, 1, 3)]},   # D5: 1 bloco/estágio
    'larga':   {'estagios': [(96, 2, 3), (192, 2, 3), (384, 2, 3), (768, 2, 3)]},   # D3: 1,5× os canais
    'kernel5': {'estagios': [(64, 2, 5), (128, 2, 5), (256, 2, 5), (512, 2, 5)]},   # D4: depthwise 5×5
}
TOPOLOGIA_PADRAO = 'base'   # usada se BUSCAR_TOPOLOGIA = False

# --- Experimentos: rede -> lista de sementes ----------------------------
# ResNet-18 e topologia própria: 3 sementes; VGG-16 e InceptionV3: 1 semente (protocolo, item 8).
# A ordem importa: as redes baratas vêm primeiro, e a VGG-16, de longe a mais cara, fica por último.
EXPERIMENTOS = {
    'exp1': {'resnet18': [42, 43, 44], 'inception_v3': [42], 'vgg16_bn': [42]},
    'exp2': {'resnet18': [42, 43, 44], 'inception_v3': [42], 'vgg16_bn': [42]},
    'exp3': {'folhanet': [42, 43, 44]},
    'exp4': {'folhanet': [42, 43, 44]},   # ajuste fino a partir do pré-treino no Tiny ImageNet
}

# --- Pré-treino da equipe (Exp. 4): FolhaNet no Tiny ImageNet --------------
# 100 mil imagens 64×64 em 200 classes (subconjunto da ImageNet). Pré-treinamos UMA vez
# (semente principal) em 64×64 nativo; o ajuste fino no PlantVillage é feito em 224×224.
# LIMITAÇÃO a declarar: a escala dos objetos no pré-treino é ~3,5× menor que no ajuste fino.
TAM_PRETREINO         = 64     # resolução nativa do Tiny ImageNet (sem ampliar)
TAM_LOTE_PRETREINO    = 128
EPOCAS_PRETREINO      = 20     # orçamento fixo (sem parada antecipada)
AQUECIMENTO_PRETREINO = 2
LR_PRETREINO          = 0.05   # SGD Nesterov, mesmo momento e weight decay do protocolo

SEMENTE_PRINCIPAL = 42

# Resolução de entrada de cada rede. A InceptionV3 foi projetada para 299×299;
# as demais usam 224×224. ATENÇÃO: isso é um FATOR DE CONFUSÃO na comparação.
TAMANHO_ENTRADA = {'resnet18': 224, 'vgg16_bn': 224, 'inception_v3': 299, 'folhanet': 224}

# Nomes "bonitos" para tabelas e gráficos
NOMES_EXIBICAO = {'resnet18': 'ResNet-18', 'vgg16_bn': 'VGG-16 (BN)',
                  'inception_v3': 'InceptionV3', 'folhanet': 'FolhaNet (própria)'}
CORES_REDE = {'resnet18': '#1f77b4', 'vgg16_bn': '#d62728',
              'inception_v3': '#2ca02c', 'folhanet': '#ff7f0e'}

# Normalização com as estatísticas da ImageNet em TODOS os experimentos (exigência do protocolo)
MEDIA_IMAGENET  = [0.485, 0.456, 0.406]
DESVIO_IMAGENET = [0.229, 0.224, 0.225]

# --- Avaliação ------------------------------------------------------------
N_BOOTSTRAP      = 1000   # reamostragens do IC 95% da F1 macro
N_IMGS_TEMPO_GPU = 1000   # imagens usadas para medir o tempo de predição em GPU
MEDIR_CPU        = True   # mede também em CPU (cenário mais próximo de um celular)
N_IMGS_TEMPO_CPU = 50     # em CPU medimos 50 imagens (lote 1) e extrapolamos para 1.000

# --- Ajustes automáticos do modo rápido ----------------------------------
if MODO_RAPIDO:
    FRACAO_RAPIDO = 0.10
    MAX_EPOCAS, PACIENCIA, EPOCAS_AQUECIMENTO = 2, 2, 1
    EXPERIMENTOS = {e: {r: [SEMENTE_PRINCIPAL] for r in redes} for e, redes in EXPERIMENTOS.items()}
    N_BOOTSTRAP, GRADE_LR, EPOCAS_BUSCA = 100, [0.01], 1
    GRADE_LR_AJUSTE = [0.001]
    EPOCAS_PRETREINO, AQUECIMENTO_PRETREINO = 1, 1
    EPOCAS_VARIACAO = 1
    VARIACOES_FOLHANET = {k: VARIACOES_FOLHANET[k] for k in ('base', 'rasa')}



assert MODO_RAPIDO or FRACAO_TREINO >= 0.5, 'O enunciado só permite subamostrar até 50% do treino.'

# --- Dispositivo e desempenho ---------------------------------------------
DEVICE    = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
USAR_AMP  = DEVICE.type == 'cuda'          # precisão mista (torch.autocast) só faz sentido em GPU
N_WORKERS = min(8, os.cpu_count() or 2)    # processos que leem e transformam as imagens em paralelo
torch.backends.cudnn.benchmark = True      # escolhe o algoritmo de convolução mais rápido
                                           # (custo: pequena não determinância, a declarar no relatório)

# ------------------------------------------------------------------
# 1.1 Onde fica a base (antes: /content/PlantVillage-Dataset, no Colab)
# ------------------------------------------------------------------
RAIZ = Path(__file__).resolve().parent.parent          # pasta do projeto
# Para guardar a base em outro lugar: variável de ambiente PP02_DADOS
DIR_REPO  = Path(os.environ.get('PP02_DADOS', RAIZ / 'dados')) / 'PlantVillage-Dataset'
DIR_DADOS = DIR_REPO / 'raw' / 'color'
# Tiny ImageNet (Exp. 4): baixado automaticamente na primeira execução
URL_TINY = 'https://cs231n.stanford.edu/tiny-imagenet-200.zip'
DIR_TINY = Path(os.environ.get('PP02_DADOS', RAIZ / 'dados')) / 'tiny-imagenet-200'

# ------------------------------------------------------------------
# 0.4 Pastas de saída (no Google Drive, para sobreviver a quedas da sessão)
# ------------------------------------------------------------------
USAR_DRIVE = True
DIR_SAIDA = RAIZ / 'resultados'                   # alternativa local (antes: /content/PP02)
if USAR_DRIVE:
    try:
        from google.colab import drive            # só existe no Colab
        drive.mount('/content/drive')
        DIR_SAIDA = Path('/content/drive/MyDrive/PP02')
    except Exception:
        pass                                      # fora do Colab: salva localmente

# O modo rápido grava em outra pasta, para não misturar com os resultados oficiais
if MODO_RAPIDO:
    DIR_SAIDA = DIR_SAIDA.parent / (DIR_SAIDA.name + '_modo_rapido')

DIR_CKPT = DIR_SAIDA / 'checkpoints'   # pesos (melhor época e última época) de cada execução
DIR_HIST = DIR_SAIDA / 'historicos'    # histórico de treino por época (.csv)
DIR_FIG  = DIR_SAIDA / 'figuras'       # todas as figuras (.png)
DIR_TAB  = DIR_SAIDA / 'tabelas'       # todas as tabelas (.csv)
DIR_PRED = DIR_SAIDA / 'predicoes'     # probabilidades softmax de validação e teste (.npz)
for d in (DIR_CKPT, DIR_HIST, DIR_FIG, DIR_TAB, DIR_PRED):
    d.mkdir(parents=True, exist_ok=True)
