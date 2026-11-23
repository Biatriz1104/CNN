"""Pré-treino da FolhaNet na base de origem (Experimento 4): Tiny ImageNet.

    python -m src.pretreino                  # baixa a base (~240 MB) e pré-treina (retomável)
    python -m src.pretreino --teste-rapido   # poucas imagens, 2 épocas, não salva nada

Por que Tiny ImageNet: recomendada pelo enunciado; 200 classes de OBJETOS GERAIS (sem
plantas doentes, como exige a regra), 100.000 imagens de treino e 10.000 de validação, 64×64.

A rede é a FolhaNet na variante final (config.VARIANTE_FOLHANET), com saída de 200 classes.
Depois, no Exp. 4 (src/experimentos/4.py), execucao.py troca SÓ a camada de saída (200 -> 38) e ajusta a rede inteira.

Saídas:
    resultados/pretreino/historico.csv, resumo.json    -> relatório (base, resolução, épocas,
                                                          tempo de GPU, acurácia na validação da origem)
    resultados/figuras/curvas/curvas_pretreino_folhanet.png
    checkpoints/pretreino_folhanet/melhor.pt            -> lido pelo Exp. 4
"""
import argparse
import json
import tempfile
import urllib.request
import zipfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T

from . import config as C
from .dados import semear_worker
from .execucao import criar_escalonador
from .modelos import criar_modelo
from .treino import fixar_semente, treinar

SEMENTE = C.SEMENTE_PRINCIPAL


# ---------------------------------------------------------------------------
# Base de origem
# ---------------------------------------------------------------------------
def baixar_tiny_imagenet():
    """Baixa e extrai a Tiny ImageNet em dados/tiny-imagenet-200 (só na 1ª vez)."""
    if (C.DIR_TINY / "wnids.txt").exists():
        return
    C.DIR_DADOS.mkdir(parents=True, exist_ok=True)
    arq_zip = C.DIR_DADOS / "tiny-imagenet-200.zip"
    if not arq_zip.exists():
        print(f"Baixando {C.URL_TINY_IMAGENET} (~240 MB)...")

        def progresso(blocos, tam_bloco, total):
            feito = blocos * tam_bloco / total if total > 0 else 0
            print(f"\r  {min(feito, 1):.0%}", end="", flush=True)

        urllib.request.urlretrieve(C.URL_TINY_IMAGENET, str(arq_zip) + ".tmp", progresso)
        Path(str(arq_zip) + ".tmp").replace(arq_zip)
        print()
    print("Extraindo...")
    with zipfile.ZipFile(arq_zip) as z:
        z.extractall(C.DIR_DADOS)
    arq_zip.unlink()            # o zip não é mais necessário


def listar_tiny_imagenet():
    """(df_treino, df_val, classes) com colunas caminho e rotulo.
    treino: train/<wnid>/images/*.JPEG (500 por classe)
    val:    val/images/*.JPEG, com a classe em val/val_annotations.txt (50 por classe)"""
    classes = sorted((C.DIR_TINY / "wnids.txt").read_text().split())
    mapa = {c: i for i, c in enumerate(classes)}
    treino = [(str(p), mapa[c]) for c in classes
              for p in sorted((C.DIR_TINY / "train" / c / "images").glob("*.JPEG"))]
    anot = pd.read_csv(C.DIR_TINY / "val" / "val_annotations.txt", sep="\t", header=None,
                       usecols=[0, 1], names=["arquivo", "wnid"])
    val = [(str(C.DIR_TINY / "val" / "images" / a), mapa[w]) for a, w in zip(anot.arquivo, anot.wnid)]
    colunas = ["caminho", "rotulo"]
    return pd.DataFrame(treino, columns=colunas), pd.DataFrame(val, columns=colunas), classes


class ListaImagens(Dataset):
    def __init__(self, df, transformacao):
        self.caminhos = df.caminho.tolist()
        self.rotulos = df.rotulo.tolist()
        self.transformacao = transformacao

    def __len__(self):
        return len(self.caminhos)

    def __getitem__(self, i):
        imagem = Image.open(self.caminhos[i]).convert("RGB")   # há imagens em tons de cinza
        return self.transformacao(imagem), self.rotulos[i]


def criar_transformacoes(tam):
    """Objetos gerais: aumento mais forte que na PlantVillage, mas SEM matiz (a cor
    importa no destino). Normalização ImageNet = a mesma do ajuste fino no Exp. 4."""
    normalizar = T.Normalize(C.MEDIA_IMAGENET, C.DESVIO_IMAGENET)
    treino = T.Compose([
        T.RandomResizedCrop(tam, scale=(0.35, 1.0), antialias=True),
        T.RandomHorizontalFlip(),
        T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        T.ToTensor(), normalizar])
    avaliacao = T.Compose([T.Resize((tam, tam), antialias=True), T.ToTensor(), normalizar])
    return treino, avaliacao


def criar_loaders(df_treino, df_val, tam, lote, workers):
    tf_treino, tf_aval = criar_transformacoes(tam)
    gerador = torch.Generator()
    gerador.manual_seed(SEMENTE)
    pin = torch.cuda.is_available()
    loader_treino = DataLoader(ListaImagens(df_treino, tf_treino), batch_size=lote, shuffle=True,
                               num_workers=workers, pin_memory=pin, drop_last=True,
                               worker_init_fn=semear_worker, generator=gerador)
    loader_val = DataLoader(ListaImagens(df_val, tf_aval), batch_size=lote * 2, shuffle=False,
                            num_workers=workers, pin_memory=pin)
    return loader_treino, loader_val, gerador


# ---------------------------------------------------------------------------
# Figura das curvas (o mesmo estilo da avaliação)
# ---------------------------------------------------------------------------
def figura_curvas(hist, resumo):
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
    ax[0].plot(hist.epoca, hist.perda_treino, "o-", label="treino")
    ax[0].plot(hist.epoca, hist.perda_val, "s-", label="validação")
    ax[0].set_title("Perda (entropia cruzada)")
    ax[1].plot(hist.epoca, hist.acc_treino, "o-", label="treino")
    ax[1].plot(hist.epoca, hist.acc_val, "s-", label="validação")
    ax[1].set_title("Acurácia")
    for a in ax:
        a.axvline(resumo["melhor_epoca"], color="green", ls="--",
                  label=f"melhor época ({resumo['melhor_epoca']})")
        a.set_xlabel("época")
        a.legend(fontsize=8)
    fig.suptitle(f"Pré-treino da FolhaNet ({resumo['variante']}) na Tiny ImageNet, "
                 f"{resumo['resolucao']}×{resumo['resolucao']}: acurácia de validação = "
                 f"{resumo['acc_val_origem']:.1%}")
    fig.tight_layout()
    destino = C.DIR_FIGURAS / "curvas" / "curvas_pretreino_folhanet.png"
    destino.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(destino, dpi=150, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Pré-treino
# ---------------------------------------------------------------------------
def pretreinar(workers=2, teste_rapido=False):
    P = dict(C.PRETREINO)
    fixar_semente(SEMENTE)
    baixar_tiny_imagenet()
    df_treino, df_val, classes = listar_tiny_imagenet()
    if teste_rapido:
        df_treino, df_val = df_treino.iloc[::200], df_val.iloc[::50]
        P.update(max_epocas=2, lote=16)
    print(f"Tiny ImageNet: {len(classes)} classes | treino {len(df_treino)} | validação {len(df_val)}")

    loader_treino, loader_val, gerador = criar_loaders(df_treino, df_val, P["resolucao"],
                                                       P["lote"], workers)
    modelo = criar_modelo("folhanet", n_classes=len(classes))     # variante final, saída 200
    otimizador = torch.optim.SGD(modelo.parameters(), lr=P["lr"], momentum=C.MOMENTO,
                                 nesterov=True, weight_decay=C.DECAIMENTO_PESOS)
    escalonador = criar_escalonador(otimizador, len(loader_treino), P["max_epocas"])
    info = {"run_id": "pretreino_folhanet", "base_origem": "Tiny ImageNet (200 classes)",
            "variante": C.VARIANTE_FOLHANET, "resolucao": P["resolucao"], "lote": P["lote"],
            "lr": P["lr"], "otimizador": f"SGD Nesterov momento {C.MOMENTO}, wd {C.DECAIMENTO_PESOS}",
            "escalonamento": f"aquecimento {C.EPOCAS_AQUECIMENTO} épocas + cosseno",
            "n_treino": len(df_treino), "n_val": len(df_val)}
    kw = dict(escalonador=escalonador, max_epocas=P["max_epocas"], paciencia=P["paciencia"],
              semente=SEMENTE, gerador=gerador, info=info)

    if teste_rapido:
        with tempfile.TemporaryDirectory() as tmp:
            treinar(modelo, loader_treino, loader_val, otimizador,
                    Path(tmp) / "res", Path(tmp) / "ck", **kw)
        return

    resumo = treinar(modelo, loader_treino, loader_val, otimizador,
                     C.DIR_PRETREINO, C.ARQ_PRETREINO.parent, **kw)

    # o que o enunciado pede no relatório: acurácia na validação da origem e tempo de GPU
    hist = pd.read_csv(C.DIR_PRETREINO / "historico.csv")
    resumo["acc_val_origem"] = round(float(
        hist.loc[hist.epoca == resumo["melhor_epoca"], "acc_val"].iloc[0]), 6)
    resumo["tempo_gpu_h"] = round(resumo["tempo_total_min"] / 60, 3)
    (C.DIR_PRETREINO / "resumo.json").write_text(
        json.dumps(resumo, indent=2, ensure_ascii=False), encoding="utf-8")
    figura_curvas(hist, resumo)
    print(f"\nPré-treino: acurácia de validação na Tiny ImageNet = {resumo['acc_val_origem']:.1%} "
          f"(época {resumo['melhor_epoca']} de {resumo['epocas_treinadas']}), "
          f"{resumo['tempo_gpu_h']:.2f} h de GPU.")
    print(f"Pesos para o Exp. 4: {C.ARQ_PRETREINO}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--teste-rapido", action="store_true",
                    help="poucas imagens e 2 épocas, sem salvar nada")
    args = ap.parse_args()
    torch.backends.cudnn.benchmark = True
    pretreinar(args.workers, args.teste_rapido)


if __name__ == "__main__":          # obrigatório no Windows quando num_workers > 0
    main()
