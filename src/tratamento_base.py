"""Download, limpeza, partição 70/15/15 e análise exploratória da PlantVillage.

    python -m src.tratamento_base            # gera tudo (partição só se não existir)
    python -m src.tratamento_base --forcar   # gera a partição de novo

Saídas:
    particao.csv                                   (arquivo, classe, conjunto)
    resultados/tabelas/contagem_classes.csv        imagens por classe e conjunto
    resultados/tabelas/limpeza_base.csv            duplicatas removidas e imagens fora do padrão
    resultados/figuras/01_contagem_por_classe.png
    resultados/figuras/02_mosaico_classes.jpg
"""
import argparse
import hashlib
import subprocess
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from PIL import Image
from sklearn.model_selection import train_test_split

from . import config as C
from .dados import CULTURA_PT, nome_curto, separar_classe


def baixar_base():
    if C.DIR_BASE.exists() and any(C.DIR_BASE.iterdir()):
        print(f"[ok] Base já existe em {C.DIR_BASE}")
        return
    C.DIR_DADOS.mkdir(parents=True, exist_ok=True)
    destino = C.DIR_DADOS / "PlantVillage-Dataset"
    # --sparse + sparse-checkout: baixa só raw/color (sem as versões cinza e segmentada)
    subprocess.run(["git", "clone", "--depth", "1", "--filter=blob:none",
                    "--sparse", C.URL_REPO, str(destino)], check=True)
    subprocess.run(["git", "-C", str(destino), "sparse-checkout", "set",
                    "raw/color"], check=True)


def listar_imagens():
    """Inventário arquivo -> classe (nome da pasta). Ordenação pelo NOME (sensível a
    maiúsculas), igual em Windows e Linux, para a partição ser a mesma em qualquer máquina."""
    linhas = []
    for pasta in sorted((p for p in C.DIR_BASE.iterdir() if p.is_dir()), key=lambda p: p.name):
        for arq in sorted(pasta.iterdir(), key=lambda p: p.name):
            if arq.suffix.lower() in C.EXTENSOES:
                linhas.append({"arquivo": f"{pasta.name}/{arq.name}", "classe": pasta.name})
    return pd.DataFrame(linhas)


def remover_duplicatas(df):
    """Remove duplicatas EXATAS (mesmo MD5): a mesma imagem no treino e no teste é vazamento.
    Duplicatas com rótulos diferentes são ambíguas: todas as cópias saem.
    Obs.: NÃO resolve 'a mesma folha fotografada em orientações diferentes' (limitação)."""
    def md5(arq):
        with open(C.DIR_BASE / arq, "rb") as f:
            return hashlib.md5(f.read()).hexdigest()

    print("Calculando MD5 das imagens...")
    df = df.assign(md5=[md5(a) for a in df.arquivo])
    classes_por_hash = df.groupby("md5").classe.nunique()
    ambiguos = set(classes_por_hash[classes_por_hash > 1].index)
    limpo = df[~df.md5.isin(ambiguos)].drop_duplicates("md5", keep="first").reset_index(drop=True)

    removidos = df[~df.arquivo.isin(limpo.arquivo)]
    primeira = limpo.set_index("md5").arquivo
    problemas = pd.DataFrame({
        "arquivo": removidos.arquivo,
        "problema": ["duplicata com rótulo conflitante" if h in ambiguos
                     else f"duplicata exata de {primeira[h]}" for h in removidos.md5],
        "acao": "removida"})
    print(f"Duplicatas exatas removidas: {len(removidos)} "
          f"({removidos.md5.isin(ambiguos).sum()} com rótulos conflitantes)")
    return limpo, problemas


def verificar_imagens(df):
    """Imagens que não são RGB 256×256 (são mantidas; o Dataset converte para RGB)."""
    problemas = []
    for arq in df.arquivo:
        try:
            with Image.open(C.DIR_BASE / arq) as im:
                if im.mode != "RGB" or im.size != (256, 256):
                    problemas.append({"arquivo": arq, "acao": "mantida (convertida para RGB)",
                                      "problema": f"modo {im.mode}, {im.size[0]}x{im.size[1]}"})
        except Exception as e:
            problemas.append({"arquivo": arq, "problema": f"erro ao abrir: {e}", "acao": "verificar"})
    return pd.DataFrame(problemas, columns=["arquivo", "problema", "acao"])


def gerar_particao(df):
    """70/15/15 estratificada por classe, semente fixa. Mesma lógica do notebook do Colab."""
    s = C.SEMENTE_PARTICAO
    treino, resto = train_test_split(df, test_size=0.30, stratify=df.classe, random_state=s)
    val, teste = train_test_split(resto, test_size=0.50, stratify=resto.classe, random_state=s)
    part = pd.concat([treino.assign(conjunto="treino"), val.assign(conjunto="val"),
                      teste.assign(conjunto="teste")])[["arquivo", "classe", "conjunto"]]
    return part.sort_values(["conjunto", "classe", "arquivo"]).reset_index(drop=True)


def checar_particao(part, df):
    assert part.arquivo.is_unique, "arquivo repetido entre conjuntos!"
    md5 = dict(zip(df.arquivo, df.md5))
    assert part.arquivo.map(md5).is_unique, "imagem idêntica em mais de um conjunto!"
    assert (pd.crosstab(part.classe, part.conjunto) > 0).all().all(), \
        "alguma classe ficou sem exemplos em um conjunto"


def grafico_contagem(part):
    cont = part.classe.value_counts().rename_axis("classe").reset_index(name="n_imagens")
    cont["cultura"] = cont.classe.map(lambda c: CULTURA_PT[separar_classe(c)[0]])
    cont["rotulo"] = cont.classe.map(nome_curto)
    fig, ax = plt.subplots(figsize=(10, 11))
    sns.barplot(data=cont, y="rotulo", x="n_imagens", hue="cultura", dodge=False,
                ax=ax, palette="tab20")
    ax.set_xlabel("Número de imagens")
    ax.set_ylabel("")
    razao = cont.n_imagens.max() / cont.n_imagens.min()
    ax.set_title(f"PlantVillage (color): {len(part):,} imagens, 38 classes "
                 f"(maior/menor ≈ {razao:.0f}×)".replace(",", "."))
    ax.legend(title="Cultura", bbox_to_anchor=(1.01, 1), loc="upper left")
    fig.savefig(C.DIR_FIGURAS / "01_contagem_por_classe.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def mosaico(part):
    classes = sorted(part.classe.unique())
    fig, axes = plt.subplots(5, 8, figsize=(18, 12.5))
    for ax in axes.flat:
        ax.axis("off")
    for ax, classe in zip(axes.flat, classes):
        ex = part[part.classe == classe].sample(1, random_state=C.SEMENTE_PARTICAO).arquivo.iloc[0]
        ax.imshow(Image.open(C.DIR_BASE / ex).convert("RGB"))
        ax.set_title(nome_curto(classe, 20), fontsize=8)
    fig.suptitle("Um exemplo de cada uma das 38 classes (repare no fundo uniforme do laboratório)",
                 fontsize=13)
    fig.tight_layout()
    # fotos ficam muito maiores em PNG; JPG basta para o relatório
    fig.savefig(C.DIR_FIGURAS / "02_mosaico_classes.jpg", dpi=110, pil_kwargs={"quality": 90})
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--forcar", action="store_true", help="gera a partição de novo")
    args = ap.parse_args()

    C.DIR_FIGURAS.mkdir(parents=True, exist_ok=True)
    C.DIR_TABELAS.mkdir(parents=True, exist_ok=True)
    baixar_base()

    df = listar_imagens()
    print(f"{len(df)} imagens, {df.classe.nunique()} classes")
    if df.classe.nunique() != C.NUM_CLASSES:
        sys.exit("Esperava 38 classes — confira a base.")

    df, duplicatas = remover_duplicatas(df)
    fora_padrao = verificar_imagens(df)
    print(f"{len(fora_padrao)} imagens fora do padrão RGB 256x256 (mantidas)")
    pd.concat([duplicatas, fora_padrao]).to_csv(C.DIR_TABELAS / "limpeza_base.csv", index=False)

    # partição: gera uma vez, depois só lê
    if C.ARQ_PARTICAO.exists() and not args.forcar:
        part = pd.read_csv(C.ARQ_PARTICAO)
        if set(df.arquivo) != set(part.arquivo):
            sys.exit("particao.csv não bate com a base limpa (use --forcar para gerar de novo)")
        print("Partição existente carregada.")
    else:
        part = gerar_particao(df)
        part.to_csv(C.ARQ_PARTICAO, index=False)
        print("Nova partição salva em", C.ARQ_PARTICAO)
    checar_particao(part, df)

    cont = pd.crosstab(part.classe, part.conjunto)[["treino", "val", "teste"]]
    cont["total"] = cont.sum(axis=1)
    cont.sort_values("total", ascending=False).to_csv(C.DIR_TABELAS / "contagem_classes.csv")
    print(cont.sum().to_string())

    grafico_contagem(part)
    mosaico(part)
    print("Tabelas em", C.DIR_TABELAS, "| figuras em", C.DIR_FIGURAS)


if __name__ == "__main__":
    main()
