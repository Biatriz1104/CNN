import argparse, subprocess, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import train_test_split
from . import config as C

def baixar_base():
    if C.DIR_BASE.exists() and any(C.DIR_BASE.iterdir()):
        print(f"[ok] Base já existe em {C.DIR_BASE}")
        return
    C.DIR_DADOS.mkdir(parents=True, exist_ok=True)
    destino = C.DIR_DADOS / "PlantVillage-Dataset"
    subprocess.run(["git", "clone", "--depth", "1", "--filter=blob:none",
                    "--sparse", C.URL_REPO, str(destino)], check=True)
    subprocess.run(["git", "-C", str(destino), "sparse-checkout", "set",
                    "raw/color"], check=True)

def listar_imagens():
    linhas = []
    for pasta in sorted(p for p in C.DIR_BASE.iterdir() if p.is_dir()):
        for arq in sorted(pasta.iterdir()):
            if arq.suffix.lower() in C.EXTENSOES:
                linhas.append({
                    "arquivo": arq.relative_to(C.DIR_BASE).as_posix(),
                    "classe": pasta.name,
                })
    df = pd.DataFrame(linhas)
    df["cultura"] = df["classe"].str.split("___").str[0]
    df["condicao"] = df["classe"].str.split("___").str[1]
    return df

def verificar_imagens(df):
    problemas = []
    for i, arq in enumerate(df["arquivo"]):
        try:
            with Image.open(C.DIR_BASE / arq) as im:
                if im.mode != "RGB" or im.size != (256, 256):
                    problemas.append({"arquivo": arq, "modo": im.mode,
                                      "tamanho": f"{im.size[0]}x{im.size[1]}"})
        except Exception as e:
            problemas.append({"arquivo": arq, "modo": "ERRO", "tamanho": str(e)})
    return pd.DataFrame(problemas, columns=["arquivo", "modo", "tamanho"])

def gerar_particao(df):
    s = C.SEMENTE_PARTICAO
    treino, resto = train_test_split(df, train_size=0.70, stratify=df["classe"], random_state=s)
    val, teste = train_test_split(resto, test_size=0.5,stratify=resto["classe"], random_state=s)
    part = pd.concat([treino.assign(conjunto="treino"),
                      val.assign(conjunto="validacao"),
                      teste.assign(conjunto="teste")])
    sub, _ = train_test_split(treino, train_size=C.FRACAO_SUBAMOSTRA,
                              stratify=treino["classe"], random_state=s)
    part["sub50"] = part["arquivo"].isin(set(sub["arquivo"]))
    part.loc[part["conjunto"] != "treino", "sub50"] = False

    part = part.sort_values(["classe", "arquivo"]).reset_index(drop=True)
    return part[["arquivo", "classe", "conjunto", "sub50"]]

def checar_particao(part):
    assert part["arquivo"].is_unique, "arquivo repetido na partição!"
    tab = pd.crosstab(part["classe"], part["conjunto"])
    assert (tab > 0).all().all(), "alguma classe ficou sem exemplos em um conjunto"

def grafico_contagem(part):
    cont = part["classe"].value_counts().sort_values()
    fig, ax = plt.subplots(figsize=(9, 11))
    cores = ["#c0504d" if "healthy" not in c else "#4f81bd" for c in cont.index]
    ax.barh(cont.index, cont.values, color=cores)
    ax.set_xlabel("Número de imagens")
    ax.set_title(f"{len(part)} imagens, {cont.size} classes "
                f"(maior/menor ≈ {cont.max() / cont.min():.0f}×)")
    ax.tick_params(axis="y", labelsize=7)
    fig.tight_layout()
    fig.savefig(C.DIR_FIGURAS / "contagem_classes.png", dpi=150)
    plt.close(fig)


def mosaico(part):
    ex = part.groupby("classe").sample(1, random_state=C.SEMENTE_PARTICAO)
    fig, axes = plt.subplots(6, 7, figsize=(15, 14))
    for ax in axes.flat:
        ax.axis("off")
    for ax, (_, r) in zip(axes.flat, ex.iterrows()):
        ax.imshow(Image.open(C.DIR_BASE / r["arquivo"]).convert("RGB"))
        ax.set_title(r["classe"].replace("___", "\n"), fontsize=6)
    fig.tight_layout()
    fig.savefig(C.DIR_FIGURAS / "mosaico_classes.png", dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--forcar", action="store_true")
    ap.add_argument("--sem-verificacao", action="store_true")
    args = ap.parse_args()

    C.DIR_FIGURAS.mkdir(parents=True, exist_ok=True)
    baixar_base()

    df = listar_imagens()
    print(f"{len(df)} imagens, {df['classe'].nunique()} classes")
    if df["classe"].nunique() != C.NUM_CLASSES:
        sys.exit("Esperava 38 classes — confira a base.")

    if not args.sem_verificacao:
        prob = verificar_imagens(df)
        prob.to_csv(C.DIR_RESULTADOS / "verificacao_imagens.csv", index=False)
        print(f"{len(prob)} imagens fora do padrão RGB 256x256")

    # partição: gera uma vez, depois só lê
    if C.ARQ_PARTICAO.exists() and not args.forcar:
        part = pd.read_csv(C.ARQ_PARTICAO)
        if set(df["arquivo"]) != set(part["arquivo"]):
            sys.exit("particao.csv não bate com a base baixada")
    else:
        part = gerar_particao(df)
        part.to_csv(C.ARQ_PARTICAO, index=False)
    checar_particao(part)

    cont = pd.crosstab(part["classe"], part["conjunto"])[["treino", "validacao", "teste"]]
    cont["total"] = cont.sum(axis=1)
    cont.sort_values("total", ascending=False).to_csv(C.DIR_RESULTADOS / "contagem_classes.csv")
    print(cont.sum())

    grafico_contagem(part)
    mosaico(part)


if __name__ == "__main__":
    main()