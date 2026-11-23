
from pathlib import Path
import os


RAIZ = Path(__file__).resolve().parent.parent
DIR_DADOS = Path(os.environ.get("PP02_DADOS", RAIZ / "dados"))
DIR_BASE = DIR_DADOS / "PlantVillage-Dataset" / "raw" / "color"
URL_REPO = "https://github.com/spMohanty/PlantVillage-Dataset.git"
ARQ_PARTICAO = RAIZ / "particao.csv"

# resultados/ -> o que vai para o relatório (pequeno, legível, versionado)
DIR_RESULTADOS = RAIZ / "resultados"
DIR_FIGURAS = DIR_RESULTADOS / "figuras"
DIR_TABELAS = DIR_RESULTADOS / "tabelas"
DIR_TREINOS = DIR_RESULTADOS / "treinos"        # historico.csv + resumo.json de cada execução
DIR_BUSCA = DIR_RESULTADOS / "busca"            # treinos curtos da busca (LR e variantes da FolhaNet)
DIR_PRETREINO = DIR_RESULTADOS / "pretreino"    # histórico e resumo do pré-treino (Exp. 4)
# checkpoints/ -> pesos .pt e predições .npz (grandes, fora do git)
# no Colab, aponte PP02_CHECKPOINTS para o Drive para sobreviver a quedas da sessão
DIR_CHECKPOINTS = Path(os.environ.get("PP02_CHECKPOINTS", RAIZ / "checkpoints"))

# ---------------------------------------------------------------------------
# Base e partição
# ---------------------------------------------------------------------------
SEMENTE_PARTICAO = 42
FRACAO_SUBAMOSTRA = 0.50        # subamostra fixa do treino (opção --sub50), mínimo do enunciado
NUM_CLASSES = 38
EXTENSOES = {".jpg", ".jpeg", ".png"}
MEDIA_IMAGENET = (0.485, 0.456, 0.406)          # mesma normalização em TODOS os experimentos
DESVIO_IMAGENET = (0.229, 0.224, 0.225)

# ---------------------------------------------------------------------------
# Protocolo de treino (IDÊNTICO para todas as redes)
# ---------------------------------------------------------------------------
TAM_LOTE = 64
MAX_EPOCAS = 30                 # orçamento máximo de épocas
PACIENCIA = 6                   # parada antecipada: épocas sem melhora da F1 macro de validação
EPOCAS_AQUECIMENTO = 2          # aquecimento linear da LR, depois decaimento cosseno
LR = 0.01                       # Exp. 1 e 3 (do zero)
LR_AJUSTE_FINO = 0.001          # Exp. 2 e 4: única diferença admitida (declarar e justificar)
MOMENTO = 0.9                   # SGD com momento de Nesterov
DECAIMENTO_PESOS = 5e-4         # regularização L2
CLIP_GRAD = 5.0                 # limita a norma do gradiente (estabiliza o treino do zero)
PESO_AUX_INCEPTION = 0.4        # peso da perda do classificador auxiliar (artigo original)

# Resolução de entrada. A InceptionV3 usa 299×299: FATOR DE CONFUSÃO na comparação.
RESOLUCAO = {"resnet18": 224, "vgg16_bn": 224, "inception_v3": 299, "folhanet": 224}

# ---------------------------------------------------------------------------
# Plano de experimentos: rede -> sementes
# ResNet-18 e topologia própria: 3 sementes; VGG-16 e InceptionV3: 1 (protocolo, item 8).
# Ordem: redes baratas primeiro, VGG-16 (a mais cara) por último.
# ---------------------------------------------------------------------------
SEMENTES_TREINO = [42, 43, 44]
SEMENTE_PRINCIPAL = 42
EXPERIMENTOS = {
    "exp1": {"resnet18": SEMENTES_TREINO, "inception_v3": [42], "vgg16_bn": [42]},
    "exp2": {"resnet18": SEMENTES_TREINO, "inception_v3": [42], "vgg16_bn": [42]},
    "exp3": {"folhanet": SEMENTES_TREINO},
    "exp4": {"folhanet": SEMENTES_TREINO},
}
PESOS_INICIAIS = {"exp1": "aleatorios", "exp2": "imagenet",
                  "exp3": "aleatorios", "exp4": "pretreino_equipe"}

# ---------------------------------------------------------------------------
# Topologia própria: variante final (escolhida pela busca, `python -m src.busca --variantes`)
# Opções em topologia_propria.VARIANTES. Depois de escolher, NÃO mude mais (Exp. 3 = Exp. 4).
# ---------------------------------------------------------------------------
VARIANTE_FOLHANET = "base"

# ---------------------------------------------------------------------------
# Busca de hiperparâmetros: ORÇAMENTO DECLARADO (protocolo, item 7)
# LR calibrada na ResNet-18 e transferida para as demais redes (permitido, declarar).
# Cada configuração: 1 semente, subamostra de 50% do treino, poucas épocas. Validação completa.
# ---------------------------------------------------------------------------
BUSCA_LRS_DO_ZERO = [0.003, 0.01, 0.03]         # Exp. 1 (ResNet-18) -> define LR
BUSCA_LRS_AJUSTE_FINO = [0.0003, 0.001, 0.003]  # Exp. 2 (ResNet-18) -> define LR_AJUSTE_FINO
BUSCA_EPOCAS = 8
BUSCA_PACIENCIA = 8                             # = épocas: sem parada antecipada na busca
BUSCA_SEMENTE = 42
BUSCA_SUB50 = True
# total: 3 + 3 configurações de LR na ResNet-18 + len(VARIANTES) = 4 variantes da FolhaNet

# ---------------------------------------------------------------------------
# Pré-treino da FolhaNet na base de origem (Exp. 4): Tiny ImageNet
# 200 classes de objetos gerais, 100.000 imagens de treino e 10.000 de validação, 64×64.
# Os hiperparâmetros do pré-treino NÃO fazem parte da comparação controlada (só o ajuste fino).
# ---------------------------------------------------------------------------
URL_TINY_IMAGENET = "http://cs231n.stanford.edu/tiny-imagenet-200.zip"
DIR_TINY = DIR_DADOS / "tiny-imagenet-200"
PRETREINO = {
    "resolucao": 64,        # nativa da Tiny ImageNet (barato). 128 = mais caro, escala mais próxima da PlantVillage
    "max_epocas": 30,
    "paciencia": 5,
    "lote": 128,
    "lr": 0.02,             # regra linear: lote 2× maior que o da PlantVillage (64) -> LR 2× maior que 0,01
}
ARQ_PRETREINO = DIR_CHECKPOINTS / "pretreino_folhanet" / "melhor.pt"

# ---------------------------------------------------------------------------
# Avaliação
# ---------------------------------------------------------------------------
N_BOOTSTRAP = 1000              # reamostragens do IC 95% da F1 macro
N_IMGS_TEMPO_GPU = 1000         # tempo de predição em GPU (lote 100)
N_IMGS_TEMPO_CPU = 50           # em CPU: 50 imagens (lote 1), extrapolado para 1.000

# Nomes e cores para tabelas e gráficos
NOMES_EXIBICAO = {"resnet18": "ResNet-18", "vgg16_bn": "VGG-16 (BN)",
                  "inception_v3": "InceptionV3", "folhanet": "FolhaNet (própria)"}
CORES_REDE = {"resnet18": "#1f77b4", "vgg16_bn": "#d62728",
              "inception_v3": "#2ca02c", "folhanet": "#ff7f0e"}
