from pathlib import Path
import os

RAIZ = Path(__file__).resolve().parent.parent
DIR_DADOS = Path(os.environ.get("PP02_DADOS", RAIZ / "dados"))
DIR_BASE = DIR_DADOS / "PlantVillage-Dataset" / "raw" / "color"
DIR_RESULTADOS = RAIZ / "resultados"
DIR_FIGURAS = DIR_RESULTADOS / "figuras"
ARQ_PARTICAO = RAIZ / "particao.csv"
URL_REPO = "https://github.com/spMohanty/PlantVillage-Dataset.git"

# semente fixa e e 3 sementes no treino da ResNet-18 e da topologia própria
SEMENTE_PARTICAO = 42
SEMENTES_TREINO = [42, 43, 44]

FRACOES = {"treino": 0.70, "validacao": 0.15, "teste": 0.15}
FRACAO_SUBAMOSTRA = 0.50 # para gpu
NUM_CLASSES = 38
MEDIA_IMAGENET = (0.485, 0.456, 0.406)
DESVIO_IMAGENET = (0.229, 0.224, 0.225)
EXTENSOES = {".jpg", ".jpeg", ".png"}