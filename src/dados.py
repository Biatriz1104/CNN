# lê imagens e faz aumento de dados online, cria DataLoaders para treino/validação/teste
import random

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T

from . import config as C

# ---------------------------------------------------------------------------
# Nomes das classes ("Tomato___Late_blight" = cultura + condição)
# ---------------------------------------------------------------------------
CULTURA_PT = {"Apple": "Maçã", "Blueberry": "Mirtilo", "Cherry_(including_sour)": "Cereja",
              "Corn_(maize)": "Milho", "Grape": "Uva", "Orange": "Laranja", "Peach": "Pêssego",
              "Pepper,_bell": "Pimentão", "Potato": "Batata", "Raspberry": "Framboesa",
              "Soybean": "Soja", "Squash": "Abóbora", "Strawberry": "Morango", "Tomato": "Tomate"}


def separar_classe(nome):
    """"Tomato___Late_blight" -> ("Tomato", "Late_blight")."""
    cultura, condicao = nome.split("___")
    return cultura, condicao


def eh_sadia(nome):
    return "healthy" in separar_classe(nome)[1].lower()


def nome_curto(nome, n=26):
    """Rótulo curto para gráficos: "Tomate: Late blight"."""
    cultura, condicao = separar_classe(nome)
    condicao = "sadia" if eh_sadia(nome) else condicao.replace("_", " ")
    return f"{CULTURA_PT.get(cultura, cultura)}: {condicao[:n]}"


# ---------------------------------------------------------------------------
# Partição
# ---------------------------------------------------------------------------
def carregar_particao(usar_sub50=False):
    """Devolve (df_treino, df_val, df_teste) na ordem do particao.csv.
    A subamostra de 50% é estratificada e FIXA (mesma semente em todos os experimentos)."""
    part = pd.read_csv(C.ARQ_PARTICAO)
    treino = part[part.conjunto == "treino"].reset_index(drop=True)
    val = part[part.conjunto == "val"].reset_index(drop=True)
    teste = part[part.conjunto == "teste"].reset_index(drop=True)
    if usar_sub50:
        treino = (treino.groupby("classe", group_keys=False)
                  .sample(frac=C.FRACAO_SUBAMOSTRA, random_state=C.SEMENTE_PARTICAO)
                  .reset_index(drop=True))
    return treino, val, teste


def lista_classes():
    """As 38 classes em ordem alfabética: o índice na lista é o rótulo (0..37)."""
    return sorted(pd.read_csv(C.ARQ_PARTICAO, usecols=["classe"]).classe.unique())


# ---------------------------------------------------------------------------
# Transformações
# ---------------------------------------------------------------------------
def criar_transformacoes(tam):
    """(treino, avaliação) para a resolução `tam`. Aumento de dados SÓ no treino:
    - espelhamentos e rotações retas: folha vista de cima não tem orientação
      preferida, e rotações de 90° não criam cantos pretos (artefato inexistente);
    - recorte leve (75-100% da área): variação de enquadramento e distância;
    - brilho/contraste ±15%: iluminação. SEM matiz/saturação, porque clorose
      e necrose SÃO mudanças de cor."""
    normalizar = T.Normalize(C.MEDIA_IMAGENET, C.DESVIO_IMAGENET)
    treino = T.Compose([
        T.RandomResizedCrop(tam, scale=(0.75, 1.0), ratio=(0.9, 1.1), antialias=True),
        T.RandomHorizontalFlip(),
        T.RandomVerticalFlip(),
        T.RandomChoice([T.RandomRotation((a, a)) for a in (0, 90, 180, 270)]),
        T.ColorJitter(brightness=0.15, contrast=0.15),
        T.ToTensor(),                           # [0,255] -> [0,1], formato C×H×W
        normalizar,
    ])
    avaliacao = T.Compose([
        T.Resize((tam, tam), antialias=True),   # 256 -> 224 (ou 299 na InceptionV3)
        T.ToTensor(),
        normalizar,
    ])
    return treino, avaliacao


# ---------------------------------------------------------------------------
# Dataset e DataLoaders
# ---------------------------------------------------------------------------
class PlantVillage(Dataset):
    """Lê as imagens de um DataFrame (arquivo, classe) sob demanda."""
    def __init__(self, dados, transformacao, classes=None):
        classes = classes or lista_classes()
        mapa = {c: i for i, c in enumerate(classes)}
        self.caminhos = [str(C.DIR_BASE / a) for a in dados.arquivo]
        self.rotulos = dados.classe.map(mapa).to_numpy()
        self.transformacao = transformacao

    def __len__(self):
        return len(self.caminhos)

    def __getitem__(self, i):
        imagem = Image.open(self.caminhos[i]).convert("RGB")   # garante 3 canais (há 1 RGBA)
        return self.transformacao(imagem), int(self.rotulos[i])


def semear_worker(worker_id):
    """Cada processo do DataLoader recebe uma semente derivada da do PyTorch,
    para o aumento de dados ser reprodutível."""
    s = torch.initial_seed() % 2**32
    np.random.seed(s)
    random.seed(s)


def criar_loader_treino(dados, tam, semente, tam_lote=C.TAM_LOTE, num_workers=2):
    """Loader de treino embaralhado. Devolve também o gerador, re-semeado a cada
    época pelo laço de treino (ordem dos lotes reprodutível mesmo após retomar)."""
    tf_treino, _ = criar_transformacoes(tam)
    gerador = torch.Generator()
    gerador.manual_seed(semente)
    loader = DataLoader(PlantVillage(dados, tf_treino), batch_size=tam_lote, shuffle=True,
                        num_workers=num_workers, pin_memory=torch.cuda.is_available(),
                        drop_last=True,                 # lotes cheios para a BatchNorm
                        worker_init_fn=semear_worker, generator=gerador)
    return loader, gerador


def criar_loader_avaliacao(dados, tam, tam_lote=C.TAM_LOTE * 2, num_workers=2):
    """Loader de validação/teste: sem aumento e SEM embaralhar (ordem = ordem do DataFrame)."""
    _, tf_aval = criar_transformacoes(tam)
    return DataLoader(PlantVillage(dados, tf_aval), batch_size=tam_lote, shuffle=False,
                      num_workers=num_workers, pin_memory=torch.cuda.is_available())


# ---------------------------------------------------------------------------
# Figura do aumento de dados (para o relatório)
# ---------------------------------------------------------------------------
def desnormalizar(t):
    m = torch.tensor(C.MEDIA_IMAGENET).view(3, 1, 1)
    s = torch.tensor(C.DESVIO_IMAGENET).view(3, 1, 1)
    return (t * s + m).clamp(0, 1).permute(1, 2, 0).numpy()


def figura_aumento(df_treino, arquivo):
    """1 imagem original + 7 versões aumentadas."""
    torch.manual_seed(C.SEMENTE_PARTICAO)
    tf_treino, _ = criar_transformacoes(224)
    arq = df_treino[df_treino.classe.str.contains("Late_blight")].arquivo.iloc[0]
    img = Image.open(C.DIR_BASE / arq).convert("RGB")
    fig, axes = plt.subplots(1, 8, figsize=(20, 3))
    axes[0].imshow(img)
    axes[0].set_title("original")
    for ax in axes[1:]:
        ax.imshow(desnormalizar(tf_treino(img)))
        ax.set_title("aumentada")
    for ax in axes:
        ax.axis("off")
    fig.suptitle(f"Aumento de dados online: {nome_curto(arq.split('/')[0])}")
    fig.savefig(arquivo, dpi=120, bbox_inches="tight", pil_kwargs={"quality": 90})
    plt.close(fig)


if __name__ == "__main__":
    df_treino, df_val, df_teste = carregar_particao()
    print(f"Imagens  treino: {len(df_treino)} | validação: {len(df_val)} | teste: {len(df_teste)}")
    print(f"Subamostra de 50% do treino: {len(carregar_particao(usar_sub50=True)[0])} imagens")
    loader, _ = criar_loader_treino(df_treino, 224, semente=42, num_workers=0)
    x, y = next(iter(loader))
    print(f"Formato de um lote: {tuple(x.shape)} | rótulos: {tuple(y.shape)}")
    C.DIR_FIGURAS.mkdir(parents=True, exist_ok=True)
    figura_aumento(df_treino, C.DIR_FIGURAS / "03_aumento_de_dados.jpg")
    print("Figura salva em", C.DIR_FIGURAS / "03_aumento_de_dados.jpg")
