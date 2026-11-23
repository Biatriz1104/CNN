"""Laço de treinamento explícito: forward -> entropia cruzada -> retropropagação -> atualização.

Funciona com QUALQUER rede (ResNet-18, VGG-16, InceptionV3 ou FolhaNet): recebe o
modelo, os DataLoaders, o otimizador e o escalonador de LR prontos.

Saídas de `treinar` (separadas por público):

    pasta_res/  -> RELATÓRIO (legível, pequeno, versionado)
        historico.csv  uma linha por época: lr, perdas, acurácias, F1 val, tempos, memória
        resumo.json    configuração + melhor época + custo (parâmetros, tempo, memória)

    pasta_ck/   -> pesos binários (.pt), NÃO versionados, só o PyTorch lê
        melhor.pt      pesos da melhor época (o modelo final daquela execução)
        retomar.pt     estado completo para continuar se a sessão cair;
                       APAGADO quando o treino termina

Teste rápido (CPU, dados falsos, não deixa arquivos):
    python -m src.treino
"""
import json
import os
import random
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import f1_score

from . import config as C


def fixar_semente(semente):
    """Fixa todas as fontes de aleatoriedade (pesos iniciais, embaralhamento...)."""
    random.seed(semente)
    np.random.seed(semente)
    torch.manual_seed(semente)
    torch.cuda.manual_seed_all(semente)


def contar_parametros(modelo):
    return sum(p.numel() for p in modelo.parameters() if p.requires_grad)


def salvar_atomico(objeto, caminho):
    """Salva num temporário e renomeia: se a sessão cair no meio do salvamento,
    o arquivo anterior continua íntegro."""
    tmp = str(caminho) + ".tmp"
    torch.save(objeto, tmp)
    os.replace(tmp, caminho)


def _amp(dispositivo):
    """Precisão mista (float16) só em GPU."""
    return torch.autocast(device_type=dispositivo.type, dtype=torch.float16,
                          enabled=dispositivo.type == "cuda")


def calcular_perda(saida, rotulos, criterio):
    """InceptionV3 em modo treino devolve (logits, aux_logits):
    perda = principal + 0,4 · auxiliar. Na avaliação só a saída principal é usada."""
    if hasattr(saida, "aux_logits") and saida.aux_logits is not None:
        perda = criterio(saida.logits, rotulos) + C.PESO_AUX_INCEPTION * criterio(saida.aux_logits, rotulos)
        return perda, saida.logits
    return criterio(saida, rotulos), saida


# ---------------------------------------------------------------------------
# Uma época de treino
# ---------------------------------------------------------------------------
def treinar_uma_epoca(modelo, loader, criterio, otimizador, escalonador, scaler, dispositivo):
    """Devolve (perda média, acurácia). A acurácia de treino é medida COM aumento
    de dados e dropout ligados (por isso pode ficar abaixo da de validação no início)."""
    modelo.train()                          # liga dropout e BatchNorm em modo treino
    soma_perda, acertos, total = 0.0, 0, 0

    for x, y in loader:
        x = x.to(dispositivo, non_blocking=True, memory_format=torch.channels_last)
        y = y.to(dispositivo, non_blocking=True)
        otimizador.zero_grad(set_to_none=True)              # zera os gradientes do lote anterior
        with _amp(dispositivo):
            saida = modelo(x)                               # (1) forward
            perda, logits = calcular_perda(saida, y, criterio)   # (2) entropia cruzada
        scaler.scale(perda).backward()                      # (3) retropropagação
        scaler.unscale_(otimizador)                         # desfaz a escala antes de recortar
        nn.utils.clip_grad_norm_(modelo.parameters(), C.CLIP_GRAD)
        scaler.step(otimizador)                             # (4) atualização dos pesos
        scaler.update()
        if escalonador is not None:
            escalonador.step()                              # (5) LR do próximo LOTE

        soma_perda += perda.item() * y.size(0)
        acertos += (logits.argmax(1) == y).sum().item()
        total += y.size(0)

    return soma_perda / total, acertos / total


# ---------------------------------------------------------------------------
# Avaliação (validação a cada época; teste só no final, com tudo congelado)
# ---------------------------------------------------------------------------
@torch.no_grad()
def avaliar(modelo, loader, criterio, dispositivo):
    """Devolve perda, acurácia, F1 macro e, para ROC/matriz de confusão,
    os rótulos reais (`rotulos`) e as probabilidades softmax (`probs`)."""
    modelo.eval()                           # desliga dropout; BN usa as médias acumuladas
    soma_perda, todas_probs, todos_rotulos = 0.0, [], []
    for x, y in loader:
        x = x.to(dispositivo, non_blocking=True, memory_format=torch.channels_last)
        y = y.to(dispositivo, non_blocking=True)
        with _amp(dispositivo):
            logits = modelo(x)
        logits = logits.float()
        soma_perda += criterio(logits, y).item() * y.size(0)
        todas_probs.append(torch.softmax(logits, dim=1).cpu())     # p(c|x)
        todos_rotulos.append(y.cpu())
    probs = torch.cat(todas_probs).numpy()
    rotulos = torch.cat(todos_rotulos).numpy()
    preds = probs.argmax(1)
    return {"perda": soma_perda / len(rotulos),
            "acuracia": float((preds == rotulos).mean()),
            "f1_macro": float(f1_score(rotulos, preds, average="macro",
                                       labels=np.arange(probs.shape[1]), zero_division=0)),
            "probs": probs, "rotulos": rotulos}


# ---------------------------------------------------------------------------
# Saída no terminal (só impressão)
# ---------------------------------------------------------------------------
LARGURA = 104
COLUNAS = (f"{'Época':>9} │ {'Perda treino':>12} {'Perda val':>10} │ "
           f"{'Acc treino':>10} {'Acc val':>8} │ {'F1 val':>7} │ {'Tempo':>9} │ {'GPU':>6} │ Status")


def _imprimir_cabecalho(modelo, dispositivo, otimizador, max_epocas, paciencia, n_treino, n_val):
    placa = (f" ({torch.cuda.get_device_name(0)}, precisão mista ligada)"
             if dispositivo.type == "cuda" else " (sem GPU: vai ser lento)")
    n_params = f"{contar_parametros(modelo):,}".replace(",", ".")
    print("═" * LARGURA)
    print(f"  Dispositivo : {dispositivo}{placa}")
    print(f"  Modelo      : {type(modelo).__name__}, {n_params} parâmetros")
    print(f"  Otimizador  : {type(otimizador).__name__}, lr base = "
          f"{otimizador.param_groups[0].get('initial_lr', otimizador.param_groups[0]['lr'])}")
    print(f"  Dados       : {n_treino} imagens de treino, {n_val} de validação")
    print(f"  Limites     : até {max_epocas} épocas; para após {paciencia} épocas "
          f"seguidas sem melhorar o F1 de validação")
    print()
    print("  Perda = entropia cruzada (menor é melhor) · Acc = acurácia · "
          "F1 val = F1 macro na validação (critério da melhor época)")
    print("  Perda de treino caindo e de val subindo = sobreajuste. Tempo = treino + validação.")
    print("─" * LARGURA)
    print(COLUNAS)
    print("─" * LARGURA)


def _imprimir_resumo(resumo, pasta_res, pasta_ck):
    print("═" * LARGURA)
    print(f"  Melhor época        : {resumo['melhor_epoca']} "
          f"(F1 macro de validação = {resumo['melhor_f1_val']:.4f})")
    print(f"  Épocas treinadas    : {resumo['epocas_treinadas']} (parada: {resumo['parada']})")
    print(f"  Tempo médio / época : {resumo['tempo_medio_epoca_s']:.1f}s "
          f"(total {resumo['tempo_total_min']:.1f} min)")
    if resumo["mem_gpu_max_mb"]:
        print(f"  Memória GPU (pico)  : {resumo['mem_gpu_max_mb']:.0f} MB")
    print(f"  Resultados          : {pasta_res}  (historico.csv, resumo.json)")
    print(f"  Pesos               : {os.path.join(pasta_ck, 'melhor.pt')}")
    print("═" * LARGURA)


# ---------------------------------------------------------------------------
# Treino completo: épocas + parada antecipada + checkpoints + retomada
# ---------------------------------------------------------------------------
def treinar(modelo, loader_treino, loader_val, otimizador, pasta_res, pasta_ck,
            escalonador=None, max_epocas=C.MAX_EPOCAS, paciencia=C.PACIENCIA,
            dispositivo=None, semente=None, gerador=None, info=None):
    """Treina até `max_epocas` ou até a F1 macro de validação parar de melhorar por
    `paciencia` épocas. No fim, o modelo volta com os pesos da melhor época.
    - Se já existe resumo.json + melhor.pt: só carrega (execução concluída).
    - Se existe retomar.pt: continua da última época salva.
    `semente`/`gerador`: re-semeia cada época (ordem dos lotes e aumento reprodutíveis).
    `info` (dict) é gravado no resumo.json. Devolve o resumo (dict)."""
    if dispositivo is None:
        dispositivo = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(pasta_res, exist_ok=True)
    os.makedirs(pasta_ck, exist_ok=True)
    arq_retomar = os.path.join(pasta_ck, "retomar.pt")
    arq_melhor = os.path.join(pasta_ck, "melhor.pt")
    arq_historico = os.path.join(pasta_res, "historico.csv")
    arq_resumo = os.path.join(pasta_res, "resumo.json")

    modelo.to(dispositivo, memory_format=torch.channels_last)

    # --- execução já concluída: só carrega a melhor época ---
    if os.path.exists(arq_resumo) and os.path.exists(arq_melhor):
        print(f"✔ {os.path.basename(str(pasta_res))} já concluído. Carregando a melhor época.")
        modelo.load_state_dict(torch.load(arq_melhor, map_location=dispositivo))
        with open(arq_resumo, encoding="utf-8") as f:
            return json.load(f)

    criterio = nn.CrossEntropyLoss()
    scaler = torch.amp.GradScaler(dispositivo.type, enabled=dispositivo.type == "cuda")
    estado = {"epoca": 0, "historico": [], "melhor_f1": -1.0, "melhor_epoca": 0, "sem_melhora": 0}

    # --- retomar de onde parou (se a sessão do Colab/Kaggle caiu) ---
    if os.path.exists(arq_retomar):
        ck = torch.load(arq_retomar, map_location=dispositivo, weights_only=False)
        modelo.load_state_dict(ck["modelo"])
        otimizador.load_state_dict(ck["otimizador"])
        scaler.load_state_dict(ck["scaler"])
        if escalonador is not None and ck["escalonador"] is not None:
            escalonador.load_state_dict(ck["escalonador"])
        estado = ck["estado"]
        print(f"↻ Retomando da época {estado['epoca'] + 1} "
              f"(melhor F1 val até aqui: {estado['melhor_f1']:.4f})")

    _imprimir_cabecalho(modelo, dispositivo, otimizador, max_epocas, paciencia,
                        len(loader_treino.dataset), len(loader_val.dataset))

    for epoca in range(estado["epoca"] + 1, max_epocas + 1):
        if estado["sem_melhora"] >= paciencia:          # já tinha parado antes da queda
            break
        if semente is not None:                         # ordem dos lotes, aumento e dropout reprodutíveis
            torch.manual_seed(semente * 1000 + epoca)
            if gerador is not None:
                gerador.manual_seed(semente * 1000 + epoca)
        if dispositivo.type == "cuda":
            torch.cuda.reset_peak_memory_stats()

        t0 = time.time()
        perda_tr, acc_tr = treinar_uma_epoca(modelo, loader_treino, criterio, otimizador,
                                             escalonador, scaler, dispositivo)
        t_treino = time.time() - t0
        t0 = time.time()
        val = avaliar(modelo, loader_val, criterio, dispositivo)
        t_val = time.time() - t0
        mem = torch.cuda.max_memory_allocated() / 2**20 if dispositivo.type == "cuda" else 0.0

        estado["historico"].append({
            "epoca": epoca, "lr": otimizador.param_groups[0]["lr"],
            "perda_treino": perda_tr, "acc_treino": acc_tr,
            "perda_val": val["perda"], "acc_val": val["acuracia"], "f1_val": val["f1_macro"],
            "tempo_treino_s": t_treino, "tempo_val_s": t_val, "mem_gpu_mb": mem})

        # --- melhor época até agora? (critério: F1 macro de VALIDAÇÃO) ---
        if val["f1_macro"] > estado["melhor_f1"]:
            estado.update(melhor_f1=val["f1_macro"], melhor_epoca=epoca, sem_melhora=0)
            salvar_atomico(modelo.state_dict(), arq_melhor)
            status = "★ melhor até agora (salva)"
        else:
            estado["sem_melhora"] += 1
            status = f"sem melhora ({estado['sem_melhora']}/{paciencia})"
        estado["epoca"] = epoca

        print(f"{epoca:>4}/{max_epocas:<4} │ {perda_tr:>12.4f} {val['perda']:>10.4f} │ "
              f"{acc_tr:>10.1%} {val['acuracia']:>8.1%} │ {val['f1_macro']:>7.4f} │ "
              f"{t_treino:>4.0f}+{t_val:<3.0f}s │ {mem / 1024:>4.1f}GB │ {status}")

        # --- histórico legível + estado para retomar, a cada época ---
        pd.DataFrame(estado["historico"]).round(6).to_csv(arq_historico, index=False)
        salvar_atomico({"modelo": modelo.state_dict(), "otimizador": otimizador.state_dict(),
                        "escalonador": escalonador.state_dict() if escalonador else None,
                        "scaler": scaler.state_dict(), "estado": estado}, arq_retomar)

        if estado["sem_melhora"] >= paciencia:
            break

    parada = "antecipada" if estado["sem_melhora"] >= paciencia else "orçamento"
    print("─" * LARGURA)
    print(f"⏹ Fim do treino (parada {parada}).")

    hist = pd.DataFrame(estado["historico"])
    resumo = {
        **(info or {}),
        "melhor_epoca": estado["melhor_epoca"],
        "melhor_f1_val": round(estado["melhor_f1"], 6),
        "epocas_treinadas": int(estado["epoca"]),
        "parada": parada,
        "max_epocas": max_epocas,
        "paciencia": paciencia,
        "tempo_medio_epoca_s": round(float(hist.tempo_treino_s.mean()), 2),
        "tempo_total_min": round(float((hist.tempo_treino_s + hist.tempo_val_s).sum() / 60), 2),
        "mem_gpu_max_mb": round(float(hist.mem_gpu_mb.max()), 1),
        "n_parametros": contar_parametros(modelo),
        "gpu": torch.cuda.get_device_name(0) if dispositivo.type == "cuda" else "cpu",
    }
    with open(arq_resumo, "w", encoding="utf-8") as f:
        json.dump(resumo, f, indent=2, ensure_ascii=False)

    os.remove(arq_retomar)          # concluído: o estado de retomada não serve mais
    _imprimir_resumo(resumo, pasta_res, pasta_ck)
    modelo.load_state_dict(torch.load(arq_melhor, map_location=dispositivo))
    return resumo


# ---------------------------------------------------------------------------
# Teste rápido com dados falsos (só para ver se tudo roda, na CPU)
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import tempfile
    from torch.utils.data import DataLoader, TensorDataset

    print("TESTE RÁPIDO com dados aleatórios: serve só para ver se o código roda.")
    print("Acurácia esperada ~1/38 ≈ 2,6% (chute); as métricas não significam nada.\n")
    fixar_semente(42)
    X, y = torch.randn(200, 3, 64, 64), torch.randint(0, 38, (200,))
    loader_tr = DataLoader(TensorDataset(X[:160], y[:160]), batch_size=32, shuffle=True)
    loader_va = DataLoader(TensorDataset(X[160:], y[160:]), batch_size=32)
    rede = nn.Sequential(nn.Conv2d(3, 8, 3, padding=1), nn.ReLU(),
                        nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(8, 38))
    otim = torch.optim.SGD(rede.parameters(), lr=0.01, momentum=0.9, nesterov=True)
    with tempfile.TemporaryDirectory() as tmp:      # nada fica salvo no projeto
        treinar(rede, loader_tr, loader_va, otim,
                pasta_res=os.path.join(tmp, "res"), pasta_ck=os.path.join(tmp, "ck"),
                max_epocas=4, paciencia=2, semente=42, info={"teste": "dados falsos"})
