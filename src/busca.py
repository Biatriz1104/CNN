"""Busca de hiperparâmetros com ORÇAMENTO DECLARADO (protocolo, item 7, e enunciado 4.1, item 4).

    python -m src.busca --lr          # LR: 3 do zero (Exp. 1) + 3 de ajuste fino (Exp. 2), na ResNet-18
    python -m src.busca --variantes   # variantes da FolhaNet no cenário do Exp. 3
    python -m src.busca --tabelas     # só refaz tabelas e figura com o que já rodou

O orçamento fica em config.py (BUSCA_*): 1 semente, subamostra de 50% do treino,
BUSCA_EPOCAS épocas, validação completa. A decisão é SEMPRE pela F1 macro de validação.
O teste não é tocado.

Cada configuração usa exatamente o mesmo código dos experimentos (execucao.executar),
só muda a pasta de saída, que fica separada dos 16 treinos oficiais:
    resultados/busca/<id>/historico.csv, resumo.json
    checkpoints/busca/<id>/melhor.pt

O script SUGERE os valores, mas não altera o config.py: a equipe edita LR, LR_AJUSTE_FINO
e VARIANTE_FOLHANET à mão, de forma explícita e registrada no git.
"""
import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from . import config as C
from .topologia_propria import VARIANTES, contar_parametros, criar_folhanet

DIR_CK_BUSCA = C.DIR_CHECKPOINTS / "busca"
EMPATE_F1 = 0.002       # diferença menor que isso = empate (ruído de 1 semente); desempata pelo menor


def configuracoes_lr():
    """(id, experimento, rede, lr, variante) de cada configuração da busca de LR."""
    cfgs = [(f"lr_exp1_resnet18_{lr:g}", "exp1", "resnet18", lr, None) for lr in C.BUSCA_LRS_DO_ZERO]
    cfgs += [(f"lr_exp2_resnet18_{lr:g}", "exp2", "resnet18", lr, None) for lr in C.BUSCA_LRS_AJUSTE_FINO]
    return cfgs


def configuracoes_variantes():
    """Variantes no cenário do Exp. 3 (do zero), com a LR do zero do config."""
    return [(f"var_exp3_folhanet_{v}", "exp3", "folhanet", C.LR, v) for v in VARIANTES]


def rodar(cfgs, workers):
    from .execucao import executar     # importa torch só quando vai treinar
    print(f"Orçamento: {len(cfgs)} configurações × até {C.BUSCA_EPOCAS} épocas, semente "
          f"{C.BUSCA_SEMENTE}, {'subamostra de 50%' if C.BUSCA_SUB50 else 'treino completo'}.")
    for id_, exp, rede, lr, variante in cfgs:
        executar(exp, rede, C.BUSCA_SEMENTE, lr=lr, max_epocas=C.BUSCA_EPOCAS,
                 paciencia=C.BUSCA_PACIENCIA, workers=workers, sub50=C.BUSCA_SUB50,
                 variante=variante, run_id=id_, dir_res=C.DIR_BUSCA, dir_ck=DIR_CK_BUSCA)


def ler_resultados(cfgs):
    """Uma linha por configuração concluída (resumo.json existe)."""
    linhas = []
    for id_, exp, rede, lr, variante in cfgs:
        arq = C.DIR_BUSCA / id_ / "resumo.json"
        if not arq.exists():
            print(f"  ⚠ ainda não rodou: {id_}")
            continue
        r = json.loads(arq.read_text(encoding="utf-8"))
        linhas.append({"id": id_, "experimento": exp, "rede": rede, "variante": variante, "lr": lr,
                       "melhor_f1_val": r["melhor_f1_val"], "melhor_epoca": r["melhor_epoca"],
                       "epocas_treinadas": r["epocas_treinadas"],
                       "tempo_medio_epoca_s": r["tempo_medio_epoca_s"],
                       "tempo_total_min": r["tempo_total_min"], "n_parametros": r["n_parametros"]})
    return pd.DataFrame(linhas)


def tabela_lr():
    tab = ler_resultados(configuracoes_lr())
    if tab.empty:
        return tab
    tab = tab.drop(columns="variante")
    tab["escolhida"] = False
    print("\nBusca de LR (ResNet-18):")
    for exp, nome_cfg in (("exp1", "LR"), ("exp2", "LR_AJUSTE_FINO")):
        g = tab[tab.experimento == exp]
        if g.empty:
            continue
        i = g.melhor_f1_val.idxmax()
        tab.loc[i, "escolhida"] = True
        print(g.drop(columns=["escolhida"]).to_string(index=False))
        lr = tab.loc[i, "lr"]
        borda = lr in (g.lr.min(), g.lr.max())
        print(f"  → sugestão: {nome_cfg} = {lr:g} (F1 val = {tab.loc[i, 'melhor_f1_val']:.4f})"
              + ("  ⚠ ficou na BORDA da grade: considere testar um valor além dela" if borda else ""))
    tab.to_csv(C.DIR_TABELAS / "busca_lr.csv", index=False)
    return tab


def tabela_variantes():
    tab = ler_resultados(configuracoes_variantes())
    if tab.empty:
        return tab
    tab = tab.drop(columns=["rede", "lr"])
    tab["estagios"] = tab.variante.map(lambda v: " | ".join(map(str, VARIANTES[v]["estagios"])))
    # regra: maior F1 val; empate técnico (< EMPATE_F1) -> menos parâmetros (rede para celular)
    melhor_f1 = tab.melhor_f1_val.max()
    empatadas = tab[tab.melhor_f1_val >= melhor_f1 - EMPATE_F1]
    escolhida = empatadas.sort_values("n_parametros").variante.iloc[0]
    tab["escolhida"] = tab.variante == escolhida
    print("\nVariantes da FolhaNet (Exp. 3, do zero):")
    print(tab.to_string(index=False))
    print(f"  → sugestão: VARIANTE_FOLHANET = \"{escolhida}\" "
          f"(maior F1 val; empates < {EMPATE_F1} resolvidos pelo menor nº de parâmetros)")
    if escolhida != C.VARIANTE_FOLHANET:
        print(f"  ⚠ config.VARIANTE_FOLHANET está como \"{C.VARIANTE_FOLHANET}\". Edite antes do "
              f"pré-treino e dos Exp. 3/4.")
    tab.to_csv(C.DIR_TABELAS / "busca_variantes.csv", index=False)
    return tab


def figura(tab_lr, tab_var):
    """F1 macro de validação por época de cada configuração (um painel por busca)."""
    paineis = [(t, titulo) for t, titulo in (
        (tab_lr[tab_lr.experimento == "exp1"] if not tab_lr.empty else tab_lr, "LR do zero (ResNet-18, Exp. 1)"),
        (tab_lr[tab_lr.experimento == "exp2"] if not tab_lr.empty else tab_lr, "LR de ajuste fino (ResNet-18, Exp. 2)"),
        (tab_var, "Variantes da FolhaNet (Exp. 3)")) if not t.empty]
    if not paineis:
        return
    fig, axes = plt.subplots(1, len(paineis), figsize=(6 * len(paineis), 4.2), squeeze=False)
    for ax, (t, titulo) in zip(axes[0], paineis):
        for _, linha in t.iterrows():
            h = pd.read_csv(C.DIR_BUSCA / linha["id"] / "historico.csv")
            rotulo = (linha["variante"] if "variante" in t and isinstance(linha.get("variante"), str)
                      else f"lr = {linha['lr']:g}")
            if "n_parametros" in t and isinstance(linha.get("variante"), str):
                rotulo += f" ({linha['n_parametros'] / 1e6:.2f} M)"
            ax.plot(h.epoca, h.f1_val, "o-", lw=2.5 if linha["escolhida"] else 1.2,
                    label=rotulo + (" ★" if linha["escolhida"] else ""))
        ax.set_title(titulo)
        ax.set_xlabel("época")
        ax.set_ylabel("F1 macro (validação)")
        ax.legend(fontsize=8)
    fig.suptitle(f"Busca de hiperparâmetros: {C.BUSCA_EPOCAS} épocas, semente {C.BUSCA_SEMENTE}, "
                 f"{'subamostra de 50%' if C.BUSCA_SUB50 else 'treino completo'} (★ = escolhida)")
    fig.tight_layout()
    C.DIR_FIGURAS.mkdir(parents=True, exist_ok=True)
    fig.savefig(C.DIR_FIGURAS / "00_busca.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def tabelas():
    C.DIR_TABELAS.mkdir(parents=True, exist_ok=True)
    tab_lr, tab_var = tabela_lr(), tabela_variantes()
    figura(tab_lr, tab_var)
    total = pd.concat([tab_lr, tab_var]) if not (tab_lr.empty and tab_var.empty) else pd.DataFrame()
    if not total.empty:
        print(f"\nOrçamento gasto na busca: {len(total)} configurações, "
              f"{total.tempo_total_min.sum() / 60:.2f} h de GPU (declarar no relatório).")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lr", action="store_true", help="busca de LR na ResNet-18")
    ap.add_argument("--variantes", action="store_true", help="variantes da FolhaNet")
    ap.add_argument("--tabelas", action="store_true", help="só refaz tabelas/figura")
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()
    if not (args.lr or args.variantes or args.tabelas):
        ap.error("use --lr, --variantes ou --tabelas")

    if args.lr or args.variantes:
        import torch
        torch.backends.cudnn.benchmark = True
        print("Tamanho das variantes (antes de treinar):")
        for v in VARIANTES:
            print(f"  {v:<9} {contar_parametros(criar_folhanet(C.NUM_CLASSES, v)):>10,} parâmetros"
                  .replace(",", "."))
    if args.lr:
        rodar(configuracoes_lr(), args.workers)
    if args.variantes:
        rodar(configuracoes_variantes(), args.workers)
    tabelas()


if __name__ == "__main__":
    main()
