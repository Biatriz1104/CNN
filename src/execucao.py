"""Como UMA execução roda (experimento × rede × semente): dados, modelo, otimizador e treino.

Não é chamado direto: os scripts da pasta src/experimentos/ (1.py, 2.py, 3.py, 4.py, todos.py)
usam `rodar_experimento`, e a busca (src/busca.py) usa `executar`.

Saídas de cada execução (run_id = exp{N}_{rede}_s{semente}):
    resultados/treinos/<run_id>/historico.csv, resumo.json   -> relatório
    checkpoints/<run_id>/melhor.pt                           -> pesos (fora do git)
Execuções já concluídas são puladas; a interrompida continua da última época.
"""
import argparse
import math
import tempfile
from pathlib import Path

import torch

from . import config as C
from .dados import carregar_particao, criar_loader_avaliacao, criar_loader_treino
from .modelos import criar_modelo
from .treino import fixar_semente, treinar


# -------------------------------------------------------------------------
def carregar_pretreino(rede, arquivo):
    """Exp. 4: copia os pesos do pré-treino na base de origem, exceto a camada de
    saída (200 classes da Tiny ImageNet -> 38). Qualquer OUTRA camada que não encaixe
    é erro: significa que o pré-treino foi feito com outra variante da FolhaNet."""
    origem = torch.load(arquivo, map_location="cpu")
    alvo = rede.state_dict()
    compativeis = {k: v for k, v in origem.items() if k in alvo and v.shape == alvo[k].shape}
    novas = sorted(set(alvo) - set(compativeis))
    fora_da_saida = [k for k in novas if not k.startswith("classificador.")]
    if fora_da_saida:
        raise RuntimeError(
            f"O pré-treino não corresponde à FolhaNet '{C.VARIANTE_FOLHANET}': "
            f"{len(fora_da_saida)} camadas não encaixam (ex.: {fora_da_saida[:3]}). "
            f"Refaça o pré-treino com a variante final (python -m src.pretreino).")
    rede.load_state_dict(compativeis, strict=False)
    print(f"Pré-treino carregado: {len(compativeis)} tensores copiados; "
          f"iniciadas do zero (só a saída): {novas}")


def criar_escalonador(otimizador, passos_por_epoca, max_epocas):
    """Aquecimento linear nas primeiras épocas, depois decaimento cosseno (atualizado por lote)."""
    passos_totais = max_epocas * passos_por_epoca
    passos_aquec = max(1, min(C.EPOCAS_AQUECIMENTO * passos_por_epoca, passos_totais - 1))

    def fator_lr(passo):
        if passo < passos_aquec:
            return (passo + 1) / passos_aquec
        progresso = (passo - passos_aquec) / max(1, passos_totais - passos_aquec)
        return 0.5 * (1 + math.cos(math.pi * min(1.0, progresso)))

    return torch.optim.lr_scheduler.LambdaLR(otimizador, fator_lr)


# ---------------------------------------------------------------------------
# Uma execução
# ---------------------------------------------------------------------------
def executar(exp, rede, semente, lr=None, max_epocas=C.MAX_EPOCAS, paciencia=C.PACIENCIA,
             lote=C.TAM_LOTE, workers=2, sub50=False, teste_rapido=False,
             variante=None, run_id=None, dir_res=None, dir_ck=None):
    """Uma execução (experimento × rede × semente). Devolve o resumo.
    `variante`, `run_id`, `dir_res` e `dir_ck` são usados pela busca (src/busca.py),
    que grava em resultados/busca/ para não se misturar com os 16 treinos oficiais."""
    if lr is None:
        lr = C.LR_AJUSTE_FINO if exp in ("exp2", "exp4") else C.LR
    if rede == "folhanet":
        variante = variante or C.VARIANTE_FOLHANET
    run_id = run_id or f"{exp}_{rede}_s{semente}"
    dir_res = dir_res or C.DIR_TREINOS
    dir_ck = dir_ck or C.DIR_CHECKPOINTS
    print(f"\n▶ {run_id} | {C.NOMES_EXIBICAO[rede]}"
          f"{f' ({variante})' if variante else ''} | pesos: {C.PESOS_INICIAIS[exp]} | "
          f"entrada {C.RESOLUCAO[rede]} | lr {lr}")
    fixar_semente(semente)

    # --- dados ---
    tam = C.RESOLUCAO[rede]
    df_treino, df_val, _ = carregar_particao(usar_sub50=sub50)
    if teste_rapido:                            # ~1 imagem a cada 300
        df_treino, df_val = df_treino.iloc[::300], df_val.iloc[::300]
        max_epocas, lote = 2, 8
    loader_treino, gerador = criar_loader_treino(df_treino, tam, semente, lote, workers)
    loader_val = criar_loader_avaliacao(df_val, tam, lote * 2, workers)

    # --- modelo ---
    modelo = criar_modelo(rede, pretreinado=(exp == "exp2"), variante=variante)
    if exp == "exp4":
        if C.ARQ_PRETREINO.exists():
            carregar_pretreino(modelo, C.ARQ_PRETREINO)
        elif teste_rapido:
            print("⚠ teste rápido sem pré-treino: pesos aleatórios (só para ver se o código roda)")
        else:
            raise FileNotFoundError(f"Pré-treino não encontrado em {C.ARQ_PRETREINO}")

    # --- otimizador IGUAL em todos os experimentos (só a lr muda) ---
    otimizador = torch.optim.SGD(modelo.parameters(), lr=lr, momentum=C.MOMENTO,
                                 nesterov=True, weight_decay=C.DECAIMENTO_PESOS)
    escalonador = criar_escalonador(otimizador, len(loader_treino), max_epocas)

    info = {"run_id": run_id, "experimento": exp, "rede": rede, "variante": variante,
            "semente": semente,
            "pesos_iniciais": C.PESOS_INICIAIS[exp], "resolucao": tam, "lote": lote,
            "otimizador": f"SGD Nesterov momento {C.MOMENTO}, wd {C.DECAIMENTO_PESOS}, "
                          f"clip {C.CLIP_GRAD}",
            "lr": lr, "escalonamento": f"aquecimento {C.EPOCAS_AQUECIMENTO} épocas + cosseno",
            "sub50": sub50, "n_treino": len(df_treino), "n_val": len(df_val)}
    kw = dict(escalonador=escalonador, max_epocas=max_epocas, paciencia=paciencia,
              semente=semente, gerador=gerador, info=info)

    if teste_rapido:                            # pasta temporária: não suja resultados/
        with tempfile.TemporaryDirectory() as tmp:
            return treinar(modelo, loader_treino, loader_val, otimizador,
                           Path(tmp) / "res", Path(tmp) / "ck", **kw)
    resumo = treinar(modelo, loader_treino, loader_val, otimizador,
                     dir_res / run_id, dir_ck / run_id, **kw)
    del modelo, otimizador
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return resumo


# ---------------------------------------------------------------------------
# Um experimento inteiro (usado por src/experimentos/1.py ... 4.py e todos.py)
# ---------------------------------------------------------------------------
def criar_parser(descricao, com_filtros=True):
    """Opções comuns aos scripts de src/experimentos/."""
    ap = argparse.ArgumentParser(description=descricao)
    if com_filtros:
        ap.add_argument("--modelo", choices=list(C.RESOLUCAO), help="roda só esta rede")
        ap.add_argument("--semente", type=int, help="roda só esta semente")
        ap.add_argument("--lr", type=float, default=None,
                        help=f"padrão: {C.LR} (Exp. 1/3) ou {C.LR_AJUSTE_FINO} (Exp. 2/4)")
    ap.add_argument("--epocas", type=int, default=C.MAX_EPOCAS)
    ap.add_argument("--paciencia", type=int, default=C.PACIENCIA)
    ap.add_argument("--lote", type=int, default=C.TAM_LOTE)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--sub50", action="store_true", help="treino com a subamostra fixa de 50%%")
    ap.add_argument("--teste-rapido", action="store_true",
                    help="poucas imagens e 2 épocas, sem salvar nada (só para ver se roda)")
    return ap


def rodar_experimento(exp, args):
    """Roda todas as (rede, semente) do experimento, conforme config.EXPERIMENTOS.
    `--modelo` e `--semente` restringem a uma parte do plano."""
    torch.backends.cudnn.benchmark = True       # conv mais rápida (pequena não determinância: declarar)
    plano = C.EXPERIMENTOS[exp]
    modelo = getattr(args, "modelo", None)
    semente = getattr(args, "semente", None)
    if modelo and modelo not in plano:
        raise SystemExit(f"{exp} usa apenas: {', '.join(plano)}")

    print(f"\n{'═' * 90}\n{exp.upper()}: pesos iniciais = {C.PESOS_INICIAIS[exp]}\n{'═' * 90}")
    for rede, sementes in plano.items():
        if modelo and rede != modelo:
            continue
        for s in ([semente] if semente is not None else sementes):
            executar(exp, rede, s, lr=getattr(args, "lr", None), max_epocas=args.epocas,
                     paciencia=args.paciencia, lote=args.lote, workers=args.workers,
                     sub50=args.sub50, teste_rapido=args.teste_rapido)
