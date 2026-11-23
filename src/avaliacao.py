"""Avaliação e análise dos resultados (itens A1 a A6 do enunciado).

Lê as execuções concluídas em resultados/treinos/ e os pesos em checkpoints/.

    python -m src.avaliacao            # análises na VALIDAÇÃO (use enquanto ainda ajusta algo)
    python -m src.avaliacao --teste    # análises finais no TESTE: só com os 8 modelos congelados!

O modelo final é SEMPRE escolhido pela F1 macro de validação; o teste só reporta.
As probabilidades são calculadas uma vez e guardadas em checkpoints/<run_id>/pred_<conj>.npz.

Saídas:
    resultados/tabelas/   A1..A6, custo, McNemar, resumo do treino, resumo do modelo final
    resultados/figuras/   04..13 + curvas/ (uma por execução) + exemplos/ (VP, FP, FN, VN)
"""
import argparse
import json
import math
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
import torch.nn as nn
from matplotlib.colors import LogNorm
from PIL import Image
from scipy.stats import binomtest, chi2
from sklearn.metrics import (accuracy_score, auc, confusion_matrix, f1_score,
                             multilabel_confusion_matrix, precision_recall_fscore_support,
                             precision_score, recall_score, roc_curve)
from sklearn.preprocessing import label_binarize

from . import config as C
from .dados import (CULTURA_PT, carregar_particao, criar_loader_avaliacao, eh_sadia,
                    lista_classes, nome_curto, separar_classe)
from .modelos import criar_modelo
from .treino import avaliar

CLASSES = lista_classes()
K = len(CLASSES)
NOMES_CURTOS = [nome_curto(c) for c in CLASSES]
CULTURA = np.array([separar_classe(c)[0] for c in CLASSES])          # cultura de cada classe
CULTURAS_UNICAS = sorted(c for c in set(CULTURA) if (CULTURA == c).sum() == 1)
METRICAS = ["acuracia", "precisao_macro", "sensibilidade_macro", "f1_macro", "auc_macro"]
ROTULOS_MET = {"acuracia": "Acurácia", "precisao_macro": "Precisão",
               "sensibilidade_macro": "Sensibilidade", "f1_macro": "F1 macro",
               "auc_macro": "AUC macro"}


def salvar_figura(fig, nome, foto=False):
    """PNG para gráficos; JPG para figuras com fotos (muito menores)."""
    caminho = C.DIR_FIGURAS / f"{nome}.{'jpg' if foto else 'png'}"
    caminho.parent.mkdir(parents=True, exist_ok=True)
    if foto:
        fig.savefig(caminho, dpi=100, bbox_inches="tight", pil_kwargs={"quality": 88})
    else:
        fig.savefig(caminho, dpi=150, bbox_inches="tight")
    plt.close(fig)


def titulo(texto):
    print(f"\n{'═' * 90}\n{texto}\n{'═' * 90}")


# ---------------------------------------------------------------------------
# Execuções concluídas
# ---------------------------------------------------------------------------
def listar_execucoes():
    """Resumos (resumo.json) de todas as execuções concluídas, na ordem do plano."""
    ordem_rede = {r: i for i, r in enumerate(["resnet18", "inception_v3", "vgg16_bn", "folhanet"])}
    execs = []
    for arq in C.DIR_TREINOS.glob("*/resumo.json"):
        ex = json.loads(arq.read_text(encoding="utf-8"))
        if (C.DIR_CHECKPOINTS / ex["run_id"] / "melhor.pt").exists() or \
                (C.DIR_CHECKPOINTS / ex["run_id"] / "pred_val.npz").exists():
            execs.append(ex)
        else:
            print(f"⚠ {ex['run_id']}: resumo sem pesos em {C.DIR_CHECKPOINTS} (ignorada)")
    for exp, redes in C.EXPERIMENTOS.items():
        for rede, sementes in redes.items():
            for s in sementes:
                if not any(e["run_id"] == f"{exp}_{rede}_s{s}" for e in execs):
                    print(f"⚠ ainda não treinada: {exp}_{rede}_s{s}")
    return sorted(execs, key=lambda e: (e["experimento"], ordem_rede.get(e["rede"], 9), e["semente"]))


# ---------------------------------------------------------------------------
# Curvas de aprendizado
# ---------------------------------------------------------------------------
def historico(ex):
    return pd.read_csv(C.DIR_TREINOS / ex["run_id"] / "historico.csv")


def plotar_curvas(ex):
    """Perda e acurácia (treino e val) e F1 de validação por época.
    Verde = melhor época (F1 val). Vermelho = início do sobreajuste (mínimo da perda de val)."""
    h = historico(ex)
    melhor = ex["melhor_epoca"]
    ep_sobre = int(h.loc[h.perda_val.idxmin(), "epoca"])
    houve = ep_sobre < h.epoca.max()

    fig, ax = plt.subplots(1, 3, figsize=(18, 4.3))
    ax[0].plot(h.epoca, h.perda_treino, "o-", label="treino")
    ax[0].plot(h.epoca, h.perda_val, "s-", label="validação")
    ax[0].set_title("Perda (entropia cruzada)")
    ax[0].set_yscale("log")
    ax[1].plot(h.epoca, h.acc_treino, "o-", label="treino")
    ax[1].plot(h.epoca, h.acc_val, "s-", label="validação")
    ax[1].set_title("Acurácia")
    ax[2].plot(h.epoca, h.f1_val, "D-", color="purple", label="F1 macro (validação)")
    ax[2].set_title("F1 macro de validação (critério de decisão)")
    for a in ax:
        a.axvline(melhor, color="green", ls="--", lw=1.5, label=f"melhor época ({melhor})")
        if houve:
            a.axvline(ep_sobre, color="red", ls=":", lw=1.5, label=f"início do sobreajuste ({ep_sobre})")
        a.set_xlabel("época")
        a.legend(fontsize=8)
    fig.suptitle(f"{C.NOMES_EXIBICAO[ex['rede']]}, {ex['experimento'].upper()}, semente {ex['semente']}: "
                 f"melhor F1 val = {ex['melhor_f1_val']:.4f}", fontsize=12)
    fig.tight_layout()
    salvar_figura(fig, f"curvas/curvas_{ex['run_id']}")

    ultima = h.iloc[-1]
    if houve:
        perda_tr_ref = h.loc[h.epoca == ep_sobre, "perda_treino"].iloc[0]
        diag = (f"perda de val mínima na época {ep_sobre}; depois subiu "
                f"{ultima.perda_val / h.perda_val.min() - 1:+.0%} enquanto a de treino variou "
                f"{ultima.perda_treino / perda_tr_ref - 1:+.0%}")
    else:
        diag = "perda de val ainda caía na última época: sem sinal claro de sobreajuste"
    return ep_sobre if houve else None, diag


def secao_curvas(execs):
    titulo("Curvas de aprendizado")
    linhas = []
    for ex in execs:
        ep_sobre, diag = plotar_curvas(ex)
        print(f"  {ex['run_id']:<28} {diag}")
        linhas.append({**{k: ex.get(k) for k in [
            "experimento", "rede", "semente", "lr", "epocas_treinadas", "melhor_epoca", "parada",
            "melhor_f1_val", "tempo_medio_epoca_s", "tempo_total_min", "mem_gpu_max_mb", "gpu"]},
            "inicio_sobreajuste": ep_sobre})
    tab = pd.DataFrame(linhas)
    tab.to_csv(C.DIR_TABELAS / "resumo_treinamento.csv", index=False)
    print(f"  Tempo total de GPU: {tab.tempo_total_min.sum() / 60:.1f} h")

    # todas as redes juntas
    fig, ax = plt.subplots(1, 2, figsize=(16, 5))
    estilos = {42: "-", 43: "--", 44: ":"}
    for ex in execs:
        h = historico(ex)
        kw = dict(color=C.CORES_REDE[ex["rede"]], ls=estilos.get(ex["semente"], "-"),
                  label=f"{ex['experimento']} {C.NOMES_EXIBICAO[ex['rede']]} s{ex['semente']}")
        ax[0].plot(h.epoca, h.f1_val, **kw)
        ax[1].plot(h.epoca, h.perda_val, **kw)
    ax[0].set_title("F1 macro de validação")
    ax[1].set_title("Perda de validação")
    ax[1].set_yscale("log")
    for a in ax:
        a.set_xlabel("época")
        a.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    salvar_figura(fig, "04_comparacao_curvas")


# ---------------------------------------------------------------------------
# Predições (calculadas uma vez e guardadas)
# ---------------------------------------------------------------------------
def obter_predicoes(ex, conjunto, dados, dispositivo, workers):
    arq = C.DIR_CHECKPOINTS / ex["run_id"] / f"pred_{conjunto}.npz"
    if arq.exists():
        d = np.load(arq)
        return {"y": d["y"], "probs": d["probs"]}
    print(f"  calculando predições: {ex['run_id']} ({conjunto})")
    modelo = criar_modelo(ex["rede"]).to(dispositivo, memory_format=torch.channels_last)
    modelo.load_state_dict(torch.load(C.DIR_CHECKPOINTS / ex["run_id"] / "melhor.pt",
                                      map_location=dispositivo))
    loader = criar_loader_avaliacao(dados, C.RESOLUCAO[ex["rede"]], num_workers=workers)
    r = avaliar(modelo, loader, nn.CrossEntropyLoss(), dispositivo)
    np.savez_compressed(arq, y=r["rotulos"], probs=r["probs"].astype(np.float32))
    del modelo
    if dispositivo.type == "cuda":
        torch.cuda.empty_cache()
    return {"y": r["rotulos"], "probs": r["probs"]}


# ---------------------------------------------------------------------------
# Métricas
# ---------------------------------------------------------------------------
def auc_por_classe(y, probs):
    """AUC um-contra-todos de cada classe (NaN se a classe não tem positivos ou negativos)."""
    Y = label_binarize(y, classes=np.arange(K))
    aucs = np.full(K, np.nan)
    for c in range(K):
        if 0 < Y[:, c].sum() < len(y):
            fpr, tpr, _ = roc_curve(Y[:, c], probs[:, c])
            aucs[c] = auc(fpr, tpr)
    return aucs


def calcular_metricas(y, probs):
    """Métricas globais em média macro (as 38 classes com o mesmo peso)."""
    pred = probs.argmax(1)
    rot = np.arange(K)
    return {"acuracia": accuracy_score(y, pred),
            "precisao_macro": precision_score(y, pred, average="macro", labels=rot, zero_division=0),
            "sensibilidade_macro": recall_score(y, pred, average="macro", labels=rot, zero_division=0),
            "f1_macro": f1_score(y, pred, average="macro", labels=rot, zero_division=0),
            "auc_macro": float(np.nanmean(auc_por_classe(y, probs)))}


def f1_macro_rapido(y, pred):
    """F1 macro vetorizada pela matriz de confusão (igual ao sklearn, bem mais rápida)."""
    cm = np.bincount(y * K + pred, minlength=K * K).reshape(K, K)
    vp = np.diag(cm)
    denom = 2 * vp + (cm.sum(0) - vp) + (cm.sum(1) - vp)
    return np.mean(np.where(denom > 0, 2 * vp / np.maximum(denom, 1), 0.0))


def ic_bootstrap_f1(y, probs, n=C.N_BOOTSTRAP, semente=C.SEMENTE_PRINCIPAL):
    """IC 95% (percentis 2,5 e 97,5) da F1 macro, reamostrando as imagens com reposição."""
    rng = np.random.default_rng(semente)
    pred = probs.argmax(1)
    N = len(y)
    valores = [f1_macro_rapido(y[idx], pred[idx]) for idx in (rng.integers(0, N, N) for _ in range(n))]
    return np.percentile(valores, [2.5, 97.5])


def media_dp(serie):
    """"0.9876 ± 0.0012" com 2+ sementes; só a média com 1 semente."""
    return f"{serie.mean():.4f} ± {serie.std(ddof=1):.4f}" if len(serie) > 1 else f"{serie.mean():.4f}"


def mcnemar(ok_a, ok_b):
    """McNemar sobre as discordâncias: b = A certo e B errado; c = A errado e B certo.
    Exato (binomial) se b + c < 25; senão qui-quadrado com correção de continuidade."""
    b, c = int(np.sum(ok_a & ~ok_b)), int(np.sum(~ok_a & ok_b))
    n = b + c
    if n == 0:
        return b, c, 0.0, 1.0
    if n < 25:
        return b, c, float(min(b, c)), float(binomtest(min(b, c), n, 0.5).pvalue)
    estat = (abs(b - c) - 1) ** 2 / n
    return b, c, float(estat), float(chi2.sf(estat, 1))


# ---------------------------------------------------------------------------
# A1: tabela geral
# ---------------------------------------------------------------------------
def secao_a1(execs, pred, conjuntos, conj):
    titulo("A1: tabela geral")
    linhas = []
    for ex in execs:
        for cj in conjuntos:
            d = pred[(ex["run_id"], cj)]
            linha = {"run_id": ex["run_id"], "experimento": ex["experimento"], "rede": ex["rede"],
                     "semente": ex["semente"], "conjunto": cj, **calcular_metricas(d["y"], d["probs"])}
            if cj == "teste":
                linha["f1_ic95_inf"], linha["f1_ic95_sup"] = ic_bootstrap_f1(d["y"], d["probs"])
            linhas.append(linha)
    tab_exec = pd.DataFrame(linhas)
    tab_exec.round(6).to_csv(C.DIR_TABELAS / "A1_metricas_por_execucao.csv", index=False)

    # modelo final e melhor de cada experimento: SEMPRE pela F1 macro de validação
    val = tab_exec[tab_exec.conjunto == "val"].set_index("run_id")
    melhor_run = val.f1_macro.idxmax()
    melhor_por_exp = {exp: g.f1_macro.idxmax() for exp, g in val.groupby("experimento")}

    linhas_rede = []
    for (exp, rede), g in tab_exec.groupby(["experimento", "rede"], sort=False):
        linha = {"Exp.": exp.replace("exp", ""), "Rede": C.NOMES_EXIBICAO[rede],
                 "sementes": g.semente.nunique()}
        for cj in conjuntos:
            gc = g[g.conjunto == cj]
            for m in METRICAS:
                linha[f"{ROTULOS_MET[m]} ({cj})"] = media_dp(gc[m])
        gp = g[(g.conjunto == "teste") & (g.semente == C.SEMENTE_PRINCIPAL)]
        if len(gp):
            linha[f"IC 95% F1 (teste, s{C.SEMENTE_PRINCIPAL})"] = \
                f"[{gp.f1_ic95_inf.iloc[0]:.4f}; {gp.f1_ic95_sup.iloc[0]:.4f}]"
        linha["_f1_val"] = g[g.conjunto == "val"].f1_macro.mean()
        linhas_rede.append(linha)
    tab_rede = pd.DataFrame(linhas_rede)
    melhor_rede = tab_rede.loc[tab_rede._f1_val.idxmax(), ["Exp.", "Rede"]].tolist()
    tab_rede = tab_rede.drop(columns="_f1_val")
    tab_rede.to_csv(C.DIR_TABELAS / "A1_tabela_geral_por_rede.csv", index=False)
    print(tab_rede.to_string(index=False))
    print(f"\n  ★ Modelo final (maior F1 macro de validação): {melhor_run}")
    print(f"  🏆 Melhor rede (média das sementes, validação): Exp. {melhor_rede[0]}, {melhor_rede[1]}")

    # barras por rede
    dados = tab_exec[tab_exec.conjunto == conj].assign(
        grupo=lambda d: d.experimento + " " + d.rede.map(C.NOMES_EXIBICAO))
    grupos = list(dict.fromkeys(dados.grupo))
    cores = [C.CORES_REDE[r] for r in dados.drop_duplicates("grupo").rede]
    fig, axes = plt.subplots(1, len(METRICAS), figsize=(4.4 * len(METRICAS), 4.8))
    for ax, m in zip(axes, METRICAS):
        est = dados.groupby("grupo")[m].agg(["mean", "std"]).reindex(grupos).fillna(0)
        barras = ax.bar(grupos, est["mean"], yerr=est["std"], color=cores, capsize=4)
        for b, v in zip(barras, est["mean"]):
            ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.3f}", ha="center", va="bottom", fontsize=7)
        lo = max(0, est["mean"].min() - 3 * max(est["std"].max(), 0.005))
        ax.set_ylim(lo, 1.0)
        ax.set_title(ROTULOS_MET[m])
        ax.tick_params(axis="x", rotation=60, labelsize=8)
    fig.suptitle(f"Métricas por rede ({conj}; média ± dp entre sementes)")
    fig.tight_layout()
    salvar_figura(fig, "05_metricas_por_rede")
    return tab_exec, melhor_run, melhor_por_exp


# ---------------------------------------------------------------------------
# A2: valor da transferência (Exp. 1 -> 2 e Exp. 3 -> 4)
# ---------------------------------------------------------------------------
def secao_a2(execs, tab_exec, pred, conj):
    titulo("A2: valor da transferência de aprendizado")
    pares = [("exp1", "exp2", r) for r in ("resnet18", "inception_v3", "vgg16_bn")] + \
            [("exp3", "exp4", "folhanet")]
    linhas = []
    for exp_a, exp_b, rede in pares:
        ga = tab_exec[(tab_exec.experimento == exp_a) & (tab_exec.rede == rede)]
        gb = tab_exec[(tab_exec.experimento == exp_b) & (tab_exec.rede == rede)]
        if ga.empty or gb.empty:
            continue
        ea = [e for e in execs if e["experimento"] == exp_a and e["rede"] == rede]
        eb = [e for e in execs if e["experimento"] == exp_b and e["rede"] == rede]
        fa, fb = ga[ga.conjunto == conj].f1_macro, gb[gb.conjunto == conj].f1_macro
        linha = {"rede": C.NOMES_EXIBICAO[rede], "comparação": f"{exp_a} → {exp_b}",
                 f"F1 sem pré-treino ({conj})": media_dp(fa),
                 f"F1 com pré-treino ({conj})": media_dp(fb),
                 "ganho F1": round(fb.mean() - fa.mean(), 6),
                 "épocas até a melhor val (sem)": np.mean([e["melhor_epoca"] for e in ea]),
                 "épocas até a melhor val (com)": np.mean([e["melhor_epoca"] for e in eb])}
        ra, rb = (f"{x}_{rede}_s{C.SEMENTE_PRINCIPAL}" for x in (exp_a, exp_b))
        if (ra, conj) in pred and (rb, conj) in pred:
            da, db = pred[(ra, conj)], pred[(rb, conj)]
            b, c, est, p = mcnemar(da["probs"].argmax(1) == da["y"], db["probs"].argmax(1) == db["y"])
            linha.update({"McNemar b (A certo, B errado)": b, "McNemar c (A errado, B certo)": c,
                          "McNemar p-valor": p,
                          "conclusão (α = 5%)": "diferença significativa" if p < 0.05
                          else "sem evidência de diferença"})
        linhas.append(linha)
    if not linhas:
        print("  Treine pares de experimentos (1 e 2, ou 3 e 4) para medir a transferência.")
        return
    tab = pd.DataFrame(linhas)
    tab.to_csv(C.DIR_TABELAS / "A2_valor_transferencia.csv", index=False)
    print(tab.to_string(index=False))


# ---------------------------------------------------------------------------
# A3: desempenho × custo
# ---------------------------------------------------------------------------
@torch.inference_mode()
def medir_tempo_predicao(rede, dispositivo, n_imgs, lote):
    """Segundos para predizer 1.000 imagens. Os pesos não afetam o tempo: usamos o
    modelo recém-criado e entradas aleatórias na resolução da rede."""
    tam = C.RESOLUCAO[rede]
    modelo = criar_modelo(rede).eval().to(dispositivo)
    x = torch.randn(lote, 3, tam, tam, device=dispositivo)
    if dispositivo.type == "cuda":
        modelo = modelo.to(memory_format=torch.channels_last)
        x = x.contiguous(memory_format=torch.channels_last)
    sincronizar = torch.cuda.synchronize if dispositivo.type == "cuda" else (lambda: None)
    n_lotes = math.ceil(n_imgs / lote)
    with torch.autocast(device_type=dispositivo.type, dtype=torch.float16,
                        enabled=dispositivo.type == "cuda"):
        for _ in range(3):                  # aquecimento
            modelo(x)
        sincronizar()
        t0 = time.perf_counter()
        for _ in range(n_lotes):
            modelo(x)
        sincronizar()
    dt = time.perf_counter() - t0
    del modelo
    return dt * 1000 / (n_lotes * lote)


def secao_a3(execs, tab_exec, conj, medir_cpu):
    titulo("A3: desempenho × custo")
    gpu = torch.cuda.is_available()
    linhas = []
    for rede in dict.fromkeys(e["rede"] for e in execs):
        er = [e for e in execs if e["rede"] == rede]
        f1s = tab_exec[(tab_exec.rede == rede) & (tab_exec.conjunto == conj)].f1_macro
        linha = {"rede": rede, "Rede": C.NOMES_EXIBICAO[rede],
                 "parâmetros (M)": er[0]["n_parametros"] / 1e6,
                 "entrada": C.RESOLUCAO[rede],
                 "tempo/época treino (s)": np.mean([e["tempo_medio_epoca_s"] for e in er]),
                 "memória GPU treino (GB)": max(e["mem_gpu_max_mb"] for e in er) / 1024,
                 f"F1 macro ({conj}, todas as execuções)": f1s.mean()}
        if gpu:
            linha["predição 1000 imgs GPU (s)"] = medir_tempo_predicao(
                rede, torch.device("cuda"), C.N_IMGS_TEMPO_GPU, 100)
        if medir_cpu:
            linha["predição 1000 imgs CPU (s, extrap.)"] = medir_tempo_predicao(
                rede, torch.device("cpu"), C.N_IMGS_TEMPO_CPU, 1)
        linhas.append(linha)
    tab = pd.DataFrame(linhas)
    tab.drop(columns="rede").round(4).to_csv(C.DIR_TABELAS / "A3_desempenho_custo.csv", index=False)
    print(tab.drop(columns="rede").round(3).to_string(index=False))

    cols = [c for c in tab.columns if c.startswith("predição")]
    col_f1 = f"F1 macro ({conj}, todas as execuções)"
    if cols:
        fig, axes = plt.subplots(1, len(cols), figsize=(8 * len(cols), 5.5), squeeze=False)
        for ax, col in zip(axes[0], cols):
            for _, r in tab.iterrows():
                ax.scatter(r[col], r[col_f1], s=60 + 8 * r["parâmetros (M)"],
                           color=C.CORES_REDE[r.rede], alpha=0.75, edgecolor="black")
                ax.annotate(f"{r.Rede}\n{r['parâmetros (M)']:.1f} M par.", (r[col], r[col_f1]),
                            textcoords="offset points", xytext=(10, -5), fontsize=9)
            ax.set_xscale("log")
            ax.set_xlabel(f"{col} (escala log)")
            ax.set_ylabel(col_f1)
            ax.set_title("Desempenho × custo de predição: o canto superior esquerdo é o ideal")
        fig.tight_layout()
        salvar_figura(fig, "06_f1_vs_tempo_predicao")
    return tab


# ---------------------------------------------------------------------------
# A4: métricas por classe e ROC
# ---------------------------------------------------------------------------
def tabela_por_classe(y, probs):
    pred = probs.argmax(1)
    p, r, f, s = precision_recall_fscore_support(y, pred, labels=np.arange(K), zero_division=0)
    mcm = multilabel_confusion_matrix(y, pred, labels=np.arange(K))   # [[VN, FP], [FN, VP]]
    return pd.DataFrame({"classe": NOMES_CURTOS,
                         "cultura": [CULTURA_PT[c] for c in CULTURA],
                         "suporte": s, "VP": mcm[:, 1, 1], "FP": mcm[:, 0, 1], "FN": mcm[:, 1, 0],
                         "VN": mcm[:, 0, 0], "precisão": p, "sensibilidade": r, "F1": f,
                         "AUC": auc_por_classe(y, probs)})


def curvas_roc(y, probs):
    """ROC por classe, micro (todas as decisões binárias juntas) e macro (média das curvas)."""
    Y = label_binarize(y, classes=np.arange(K))
    fpr, tpr, aucs = {}, {}, np.full(K, np.nan)
    validas = [c for c in range(K) if 0 < Y[:, c].sum() < len(y)]
    for c in validas:
        fpr[c], tpr[c], _ = roc_curve(Y[:, c], probs[:, c])
        aucs[c] = auc(fpr[c], tpr[c])
    fpr["micro"], tpr["micro"], _ = roc_curve(Y.ravel(), probs.ravel())
    grade = np.unique(np.concatenate([fpr[c] for c in validas]))
    tpr["macro"] = np.mean([np.interp(grade, fpr[c], tpr[c]) for c in validas], axis=0)
    fpr["macro"] = grade
    return fpr, tpr, aucs, auc(fpr["micro"], tpr["micro"]), auc(fpr["macro"], tpr["macro"])


def plotar_roc(ex, d, conj):
    fpr, tpr, aucs, auc_micro, auc_macro = curvas_roc(d["y"], d["probs"])
    piores = list(np.argsort(np.nan_to_num(aucs, nan=2.0))[:5])
    clip = lambda v: np.clip(v, 1e-5, 1)        # o eixo log não aceita TFP = 0
    fig, ax = plt.subplots(1, 3, figsize=(19, 5.5))
    ax[0].plot(fpr["micro"], tpr["micro"], lw=2, label=f"micro (AUC = {auc_micro:.5f})")
    ax[0].plot(fpr["macro"], tpr["macro"], lw=2, ls="--", label=f"macro (AUC = {auc_macro:.5f})")
    ax[0].set_title("ROC micro e macro (escala linear)")
    ax[1].plot(clip(fpr["micro"]), tpr["micro"], lw=2, label="micro")
    ax[1].plot(clip(fpr["macro"]), tpr["macro"], lw=2, ls="--", label="macro")
    ax[1].set_xscale("log")
    ax[1].set_title("ROC micro e macro (TFP em escala log)")
    for c in piores:
        ax[2].plot(clip(fpr[c]), tpr[c], lw=1.8, label=f"{NOMES_CURTOS[c]} (AUC = {aucs[c]:.4f})")
    ax[2].set_xscale("log")
    ax[2].set_title("5 classes de menor AUC (TFP em escala log)")
    for a in ax:
        a.plot([1e-5, 1], [1e-5, 1], "k:", lw=0.8)
        a.set_xlabel("Taxa de falsos positivos (TFP)")
        a.set_ylabel("Taxa de verdadeiros positivos (sensibilidade)")
        a.legend(fontsize=8, loc="lower right")
    fig.suptitle(f"ROC: {C.NOMES_EXIBICAO[ex['rede']]} ({ex['experimento']}, s{ex['semente']}), {conj}")
    fig.tight_layout()
    salvar_figura(fig, f"07_roc_{ex['run_id']}_{conj}")


def secao_a4(execs, pred, melhor_por_exp, conj):
    titulo("A4: métricas por classe e ROC (melhor execução de cada experimento)")
    tab_classe = {}
    for exp, run in melhor_por_exp.items():
        ex = next(e for e in execs if e["run_id"] == run)
        d = pred[(run, conj)]
        tab_classe[exp] = tabela_por_classe(d["y"], d["probs"])
        tab_classe[exp].round(6).to_csv(C.DIR_TABELAS / f"A4_por_classe_{run}_{conj}.csv", index=False)
        plotar_roc(ex, d, conj)
        pior = tab_classe[exp].loc[tab_classe[exp].F1.idxmin()]
        print(f"  {exp}: {run} | pior classe: {pior.classe} (F1 = {pior.F1:.4f})")
    return tab_classe


# ---------------------------------------------------------------------------
# A5: matriz de confusão e pares mais confundidos
# ---------------------------------------------------------------------------
def tipo_confusao(real, predita):
    if separar_classe(real)[0] != separar_classe(predita)[0]:
        return "entre culturas"
    if eh_sadia(real) or eh_sadia(predita):
        return "mesma cultura: doença × sadia"
    return "mesma cultura: doença × doença"


def secao_a5(execs, tab_exec, pred, melhor_run, conj):
    titulo("A5: matriz de confusão e pares mais confundidos")
    # visão geral: uma matriz por execução da semente principal
    principais = [e for e in execs if e["semente"] == C.SEMENTE_PRINCIPAL]
    n = len(principais)
    ncol = min(n, 4)
    nlin = math.ceil(n / ncol)
    fig, axes = plt.subplots(nlin, ncol, figsize=(6.2 * ncol, 6 * nlin), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for ax, ex in zip(axes.flat, principais):
        d = pred[(ex["run_id"], conj)]
        cm = confusion_matrix(d["y"], d["probs"].argmax(1), labels=np.arange(K), normalize="true")
        sns.heatmap(np.clip(cm, 1e-3, 1), ax=ax, cmap="magma_r", cbar=False, square=True,
                    norm=LogNorm(1e-3, 1), xticklabels=False, yticklabels=False)
        f1 = tab_exec[(tab_exec.run_id == ex["run_id"]) & (tab_exec.conjunto == conj)].f1_macro.iloc[0]
        ax.set_title(f"{ex['experimento']} {C.NOMES_EXIBICAO[ex['rede']]}\nF1 macro = {f1:.4f}"
                     + ("  ★" if ex["run_id"] == melhor_run else ""))
        ax.set_xlabel("predita")
        ax.set_ylabel("real")
    fig.suptitle(f"Matrizes de confusão normalizadas por linha ({conj}; cor em escala log)")
    fig.tight_layout()
    salvar_figura(fig, "08_matrizes_confusao_por_rede")

    # modelo final em detalhe
    d = pred[(melhor_run, conj)]
    y, p = d["y"], d["probs"].argmax(1)
    cm_norm = confusion_matrix(y, p, labels=np.arange(K), normalize="true")
    cm_cont = confusion_matrix(y, p, labels=np.arange(K))
    fig, ax = plt.subplots(figsize=(20, 17))
    anot = np.where(cm_norm >= 0.005,
                    np.vectorize(lambda v: f"{v:.2f}".lstrip("0") if v < 1 else "1")(cm_norm), "")
    sns.heatmap(cm_norm, annot=anot, fmt="", annot_kws={"fontsize": 6.5}, cmap="Blues", vmin=0, vmax=1,
                xticklabels=NOMES_CURTOS, yticklabels=NOMES_CURTOS, linewidths=0.3, linecolor="#eee",
                cbar_kws={"label": "fração da classe real", "shrink": 0.6}, ax=ax)
    for i in range(1, K):                       # blocos = culturas
        if CULTURA[i] != CULTURA[i - 1]:
            ax.axhline(i, color="red", lw=0.8)
            ax.axvline(i, color="red", lw=0.8)
    ax.set_xlabel("Classe predita")
    ax.set_ylabel("Classe real")
    ax.set_title(f"Matriz de confusão normalizada por linha: modelo final {melhor_run} ({conj}); "
                 f"blocos vermelhos = culturas")
    plt.setp(ax.get_xticklabels(), rotation=90, fontsize=8)
    plt.setp(ax.get_yticklabels(), fontsize=8)
    fig.tight_layout()
    salvar_figura(fig, "09_matriz_confusao_modelo_final")

    pares = [{"real": NOMES_CURTOS[i], "predita": NOMES_CURTOS[j], "n_erros": int(cm_cont[i, j]),
              "% da classe real": round(cm_norm[i, j] * 100, 3),
              "tipo": tipo_confusao(CLASSES[i], CLASSES[j])}
             for i in range(K) for j in range(K) if i != j and cm_cont[i, j] > 0]
    tab_pares = pd.DataFrame(pares, columns=["real", "predita", "n_erros", "% da classe real", "tipo"])
    tab_pares = tab_pares.sort_values("n_erros", ascending=False)
    tab_pares.head(10).to_csv(C.DIR_TABELAS / "A5_top10_pares_confundidos.csv", index=False)
    print(tab_pares.head(10).to_string(index=False))

    ordem_tipos = ["mesma cultura: doença × doença", "mesma cultura: doença × sadia", "entre culturas"]
    tipos = tab_pares.groupby("tipo").n_erros.sum().reindex(ordem_tipos).fillna(0).astype(int)
    print(f"\n  Total de erros: {int(tipos.sum())} em {len(y)} imagens")
    fig, ax = plt.subplots(figsize=(8, 3))
    tipos.plot.barh(ax=ax, color=["#4c72b0", "#dd8452", "#c44e52"])
    for i, v in enumerate(tipos):
        ax.text(v, i, f" {v} ({v / max(1, tipos.sum()):.0%})", va="center")
    ax.set_xlabel("nº de erros")
    ax.set_title("Tipos de erro do modelo final")
    fig.tight_layout()
    salvar_figura(fig, "10_tipos_de_erro")
    return tipos


# ---------------------------------------------------------------------------
# Exemplos de VP, FP, FN e VN (classes de pior F1 do modelo final)
# ---------------------------------------------------------------------------
def figura_vp_fp_fn_vn(c, y, probs, arquivos, titulo_fig, n=5):
    """VP aleatórios; FP mais confiantes; FN menos confiantes; VN = negativos difíceis."""
    pred = probs.argmax(1)
    pc = probs[:, c]
    rng = np.random.default_rng(C.SEMENTE_PRINCIPAL)
    vp = np.where((y == c) & (pred == c))[0]
    fp = np.where((y != c) & (pred == c))[0]
    fn = np.where((y == c) & (pred != c))[0]
    vn = np.where((y != c) & (pred != c))[0]
    grupos = [("VP", len(vp), rng.permutation(vp)[:n], "#2ca02c"),
              ("FP", len(fp), fp[np.argsort(-pc[fp])][:n], "#ff7f0e"),
              ("FN", len(fn), fn[np.argsort(pc[fn])][:n], "#d62728"),
              ("VN", len(vn), vn[np.argsort(-pc[vn])][:n], "#1f77b4")]
    fig, axes = plt.subplots(4, n, figsize=(3.1 * n, 14))
    for linha, (sigla, total, idxs, cor) in enumerate(grupos):
        for col in range(n):
            ax = axes[linha, col]
            ax.set_xticks([])
            ax.set_yticks([])
            if col < len(idxs):
                i = idxs[col]
                ax.imshow(Image.open(C.DIR_BASE / arquivos[i]).convert("RGB"))
                ax.set_title(f"real: {NOMES_CURTOS[y[i]]}\npred: {NOMES_CURTOS[pred[i]]}\n"
                             f"p(c) = {pc[i]:.3f}", fontsize=7.5)
                for s in ax.spines.values():
                    s.set_edgecolor(cor)
                    s.set_linewidth(4)
            else:
                ax.text(0.5, 0.5, "sem exemplos", ha="center", va="center", color="gray")
                for s in ax.spines.values():
                    s.set_visible(False)
            if col == 0:
                ax.set_ylabel(f"{sigla}\n(total = {total})", fontsize=13, color=cor, fontweight="bold")
    fig.suptitle(f"Classe positiva c = {NOMES_CURTOS[c]}\n{titulo_fig}", fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.955])
    return fig


def secao_exemplos(pred, melhor_run, tab_final, arquivos, conj, n_classes=5):
    titulo(f"Exemplos de VP, FP, FN e VN: {n_classes} classes de pior F1 do modelo final")
    d = pred[(melhor_run, conj)]
    for c in tab_final.F1.sort_values().index[:n_classes]:
        fig = figura_vp_fp_fn_vn(c, d["y"], d["probs"], arquivos,
                                 f"Modelo final {melhor_run}, {conj}. F1_c = {tab_final.F1[c]:.4f}")
        salvar_figura(fig, f"exemplos/{CLASSES[c]}", foto=True)
        print(f"  {NOMES_CURTOS[c]} (F1 = {tab_final.F1[c]:.4f})")


# ---------------------------------------------------------------------------
# A6: espécie ou sintoma?
# ---------------------------------------------------------------------------
def secao_a6(execs, pred, melhor_por_exp, tab_classe, conj):
    titulo("A6: espécie ou sintoma?")
    grupo = np.where(np.isin(CULTURA, CULTURAS_UNICAS), "classe única (espécie basta)",
                     "várias condições (sintoma)")
    linhas, linhas_erros, plot = [], [], []
    for exp, run in melhor_por_exp.items():
        ex = next(e for e in execs if e["run_id"] == run)
        nome = f"{exp.upper()}: {C.NOMES_EXIBICAO[ex['rede']]}"
        d = pred[(run, conj)]
        y, p = d["y"], d["probs"].argmax(1)
        tc = tab_classe[exp].assign(grupo=grupo)
        for g, gg in tc.groupby("grupo"):
            linhas.append({"experimento": exp, "rede": C.NOMES_EXIBICAO[ex["rede"]], "grupo": g,
                           "nº classes": len(gg), "F1 média": gg.F1.mean(), "F1 mínima": gg.F1.min(),
                           "sensibilidade média": gg.sensibilidade.mean()})
        # nas culturas com várias condições: o erro foi de CULTURA ou de SINTOMA?
        multi = ~np.isin(CULTURA[y], CULTURAS_UNICAS)
        erro = p != y
        erro_cult = erro & (CULTURA[p] != CULTURA[y])
        linhas_erros.append({"experimento": exp, "rede": C.NOMES_EXIBICAO[ex["rede"]],
                             "imagens (várias condições)": int(multi.sum()),
                             "erros": int(erro[multi].sum()),
                             "erros de CULTURA": int(erro_cult[multi].sum()),
                             "erros de SINTOMA (cultura certa)": int((erro & ~erro_cult)[multi].sum()),
                             "acurácia da cultura": float(np.mean(~erro_cult[multi])),
                             "acurácia da condição": float(np.mean(~erro[multi]))})
        plot.append(tc.assign(rede=nome))
    tab = pd.DataFrame(linhas).round(6)
    tab.to_csv(C.DIR_TABELAS / "A6_especie_vs_sintoma.csv", index=False)
    tab_err = pd.DataFrame(linhas_erros).round(6)
    tab_err.to_csv(C.DIR_TABELAS / "A6_erros_cultura_vs_sintoma.csv", index=False)
    print(tab.to_string(index=False))
    print()
    print(tab_err.to_string(index=False))

    fig, ax = plt.subplots(figsize=(11, 4.5))
    sns.stripplot(data=pd.concat(plot), x="F1", y="rede", hue="grupo", dodge=True, size=7,
                  alpha=0.8, ax=ax)
    ax.set_title("F1 por classe: culturas de classe única × culturas com várias condições")
    ax.legend(loc="lower left", fontsize=9)
    fig.tight_layout()
    salvar_figura(fig, "13_especie_vs_sintoma")


# ---------------------------------------------------------------------------
# McNemar: Exp. 1 × Exp. 3 (arquiteturas sem pré-treino)
# ---------------------------------------------------------------------------
def secao_mcnemar(execs, pred, melhor_por_exp, conj):
    titulo("McNemar: Exp. 1 × Exp. 3 (arquiteturas sem pré-treino)")
    ids = {e["run_id"] for e in execs}
    folha = f"exp3_folhanet_s{C.SEMENTE_PRINCIPAL}"
    comparacoes = [(e["run_id"], folha) for e in execs
                   if e["experimento"] == "exp1" and e["semente"] == C.SEMENTE_PRINCIPAL and folha in ids]
    if {"exp1", "exp3"} <= set(melhor_por_exp):
        par = (melhor_por_exp["exp1"], melhor_por_exp["exp3"])
        if par not in comparacoes:
            comparacoes.append(par)
    if not comparacoes:
        print("  Treine as redes dos Exp. 1 e 3 para rodar o McNemar.")
        return
    linhas = []
    for a, b_ in comparacoes:
        da, db = pred[(a, conj)], pred[(b_, conj)]
        assert np.array_equal(da["y"], db["y"]), "As predições precisam ser das mesmas imagens!"
        b, c, est, p = mcnemar(da["probs"].argmax(1) == da["y"], db["probs"].argmax(1) == db["y"])
        linhas.append({"A": a, "B": b_, "A certo, B errado (b)": b, "A errado, B certo (c)": c,
                       "estatística": round(est, 4), "p-valor": p,
                       "conclusão (α = 5%)": "diferença significativa" if p < 0.05
                       else "sem evidência de diferença"})
    tab = pd.DataFrame(linhas)
    tab.to_csv(C.DIR_TABELAS / "mcnemar_exp1_vs_exp3.csv", index=False)
    print(tab.to_string(index=False))


# ---------------------------------------------------------------------------
# Resumo final
# ---------------------------------------------------------------------------
def secao_resumo(execs, tab_exec, tab_custo, melhor_run, tab_final, tipos, conj):
    ex = next(e for e in execs if e["run_id"] == melhor_run)
    fv = tab_exec[(tab_exec.run_id == melhor_run) & (tab_exec.conjunto == "val")].iloc[0]
    fc = tab_exec[(tab_exec.run_id == melhor_run) & (tab_exec.conjunto == conj)].iloc[0]
    custo = tab_custo[tab_custo.rede == ex["rede"]].iloc[0]
    pior = tab_final.loc[tab_final.F1.idxmin()]
    texto = f"""# Modelo final: {C.NOMES_EXIBICAO[ex['rede']]} ({ex['experimento'].upper()}, semente {ex['semente']})

| | Validação | {conj.capitalize()} |
|---|---|---|
| Acurácia | {fv.acuracia:.4f} | {fc.acuracia:.4f} |
| Precisão macro | {fv.precisao_macro:.4f} | {fc.precisao_macro:.4f} |
| Sensibilidade macro | {fv.sensibilidade_macro:.4f} | {fc.sensibilidade_macro:.4f} |
| **F1 macro** | **{fv.f1_macro:.4f}** | **{fc.f1_macro:.4f}** |
| AUC macro | {fv.auc_macro:.5f} | {fc.auc_macro:.5f} |

* Escolhido pela **F1 macro de validação** entre {len(execs)} execuções; melhor época = {ex['melhor_epoca']} de {ex['epocas_treinadas']} treinadas.
* Tamanho: {custo['parâmetros (M)']:.2f} M parâmetros; entrada {C.RESOLUCAO[ex['rede']]}×{C.RESOLUCAO[ex['rede']]}.
* Classe mais difícil: **{pior.classe}** (F1 = {pior.F1:.4f}).
* Erros: {int(tipos.sum())} no total, sendo {int(tipos.get('entre culturas', 0))} entre culturas.
"""
    (C.DIR_TABELAS / "resumo_modelo_final.md").write_text(texto, encoding="utf-8")
    titulo("Resumo final")
    print(texto)


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teste", action="store_true",
                    help="libera o TESTE (só depois de congelar os 8 modelos!)")
    ap.add_argument("--sem-cpu", action="store_true", help="não mede o tempo de predição em CPU")
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()

    sns.set_theme(style="whitegrid", context="notebook")
    for d in (C.DIR_FIGURAS, C.DIR_FIGURAS / "curvas", C.DIR_FIGURAS / "exemplos", C.DIR_TABELAS):
        d.mkdir(parents=True, exist_ok=True)
    dispositivo = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    conj = "teste" if args.teste else "val"
    conjuntos = ["val"] + (["teste"] if args.teste else [])
    print(f"Análises finais sobre: {conj.upper()}" + ("" if args.teste else "  (teste bloqueado)"))

    execs = listar_execucoes()
    if not execs:
        raise SystemExit("Nenhuma execução concluída em " + str(C.DIR_TREINOS))
    _, df_val, df_teste = carregar_particao()
    dados_conj = {"val": df_val, "teste": df_teste}

    secao_curvas(execs)
    titulo("Predições")
    pred = {(e["run_id"], cj): obter_predicoes(e, cj, dados_conj[cj], dispositivo, args.workers)
            for e in execs for cj in conjuntos}

    tab_exec, melhor_run, melhor_por_exp = secao_a1(execs, pred, conjuntos, conj)
    secao_a2(execs, tab_exec, pred, conj)
    tab_custo = secao_a3(execs, tab_exec, conj, medir_cpu=not args.sem_cpu)
    tab_classe = secao_a4(execs, pred, melhor_por_exp, conj)
    tipos = secao_a5(execs, tab_exec, pred, melhor_run, conj)
    exp_final = next(e for e in execs if e["run_id"] == melhor_run)["experimento"]
    tab_final = tab_classe[exp_final]          # o modelo final é o melhor do seu experimento
    secao_exemplos(pred, melhor_run, tab_final, dados_conj[conj].arquivo.to_numpy(), conj)
    secao_a6(execs, pred, melhor_por_exp, tab_classe, conj)
    secao_mcnemar(execs, pred, melhor_por_exp, conj)
    secao_resumo(execs, tab_exec, tab_custo, melhor_run, tab_final, tipos, conj)
    print(f"Tabelas em {C.DIR_TABELAS} | figuras em {C.DIR_FIGURAS}")


if __name__ == "__main__":
    main()
