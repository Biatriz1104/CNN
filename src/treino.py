'''Laço de treinamento explícito, avaliação, checkpoints/retomada e busca da LR.'''
import json
import math
import os
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score
from tqdm.auto import tqdm

from .config import *
from . import dados as bd
from .modelos import carregar_pretreino, criar_modelo, contar_parametros, definir_config_folhanet
from .utils import definir_sementes, display


# ------------------------------------------------------------------
# 5.1 Funções de uma época de treino e de avaliação
# ------------------------------------------------------------------
def calcular_perda(saida, y, criterio):
    '''Trata a saída dupla da InceptionV3 em modo treino: (logits, aux_logits).'''
    if hasattr(saida, 'aux_logits') and saida.aux_logits is not None:
        perda = criterio(saida.logits, y) + PESO_AUX_INCEPTION * criterio(saida.aux_logits, y)
        return perda, saida.logits
    return criterio(saida, y), saida

def treinar_uma_epoca(modelo, loader, otimizador, escalonador, scaler, criterio):
    '''Uma passada completa pelo treino. Devolve (perda média, acurácia).
    Atenção: a acurácia de treino é medida COM aumento de dados e dropout ativos.'''
    modelo.train()                                   # ativa dropout e BN em modo treino
    soma_perda, acertos, n = 0.0, 0, 0
    for x, y in tqdm(loader, desc='  treino', leave=False):
        x = x.to(DEVICE, non_blocking=True, memory_format=torch.channels_last)
        y = y.to(DEVICE, non_blocking=True)
        otimizador.zero_grad(set_to_none=True)       # zera os gradientes do lote anterior
        with torch.autocast(device_type=DEVICE.type, dtype=torch.float16, enabled=USAR_AMP):
            saida = modelo(x)                        # (1) forward
            perda, logits = calcular_perda(saida, y, criterio)   # (2) entropia cruzada
        scaler.scale(perda).backward()               # (3) retropropagação (com escala p/ float16)
        scaler.unscale_(otimizador)                  # desfaz a escala antes de recortar
        nn.utils.clip_grad_norm_(modelo.parameters(), CLIP_GRAD)
        scaler.step(otimizador)                      # (4) atualização dos pesos
        scaler.update()
        escalonador.step()                           # (5) LR do próximo lote
        # estatísticas da época
        soma_perda += perda.item() * y.size(0)
        acertos += (logits.argmax(1) == y).sum().item()
        n += y.size(0)
    return soma_perda / n, acertos / n

@torch.no_grad()                                     # sem gradientes: mais rápido e econômico
def avaliar(modelo, loader, criterio):
    '''Avalia o modelo e devolve perda, acurácia, F1 macro, probabilidades softmax e rótulos.'''
    modelo.eval()                                    # desliga dropout; BN usa as médias acumuladas
    soma_perda, todas_probs, todos_rotulos = 0.0, [], []
    for x, y in tqdm(loader, desc='  avaliação', leave=False):
        x = x.to(DEVICE, non_blocking=True, memory_format=torch.channels_last)
        y = y.to(DEVICE, non_blocking=True)
        with torch.autocast(device_type=DEVICE.type, dtype=torch.float16, enabled=USAR_AMP):
            logits = modelo(x)
        logits = logits.float()
        soma_perda += criterio(logits, y).item() * y.size(0)
        todas_probs.append(torch.softmax(logits, dim=1).cpu())   # p(c|x) para cada classe
        todos_rotulos.append(y.cpu())
    probs = torch.cat(todas_probs).numpy()
    rotulos = torch.cat(todos_rotulos).numpy()
    preds = probs.argmax(1)
    return {'perda': soma_perda / len(rotulos),
            'acuracia': accuracy_score(rotulos, preds),
            'f1_macro': f1_score(rotulos, preds, average='macro', labels=np.arange(bd.K), zero_division=0),
            'probs': probs, 'rotulos': rotulos}


# ------------------------------------------------------------------
# 5.2 Treino completo com parada antecipada, checkpoints e retomada
# ------------------------------------------------------------------
def salvar_atomico(objeto, caminho):
    '''Salva num arquivo temporário e renomeia: se a sessão cair no meio do
    salvamento, o checkpoint anterior continua íntegro.'''
    tmp = caminho.with_suffix('.tmp')
    torch.save(objeto, tmp)
    os.replace(tmp, caminho)

def treinar_modelo(nome_modelo, experimento, semente, lr=None, max_epocas=None, paciencia=None,
                   pretreinado=False, pesos=None, nome_pesos=None, config=None):
    '''Treina `nome_modelo` (do zero ou com ajuste fino) e devolve um resumo da execução.
    - pretreinado=True: pesos oficiais da ImageNet-1k (Exp. 2).
    - pesos=<caminho>: pesos de um pré-treino próprio (Exp. 4); `nome_pesos` descreve a origem.
    - config: variação da FolhaNet (só na busca de topologia); None = versão em uso.
    - Se a execução já terminou (concluido.json), apenas devolve o resumo.
    - Se existe ultimo.pt, RETOMA da última época salva.'''
    ajuste_fino = pretreinado or pesos is not None
    if lr is None:
        lr = LR_AJUSTE if ajuste_fino else LR
    if pretreinado:
        pesos_iniciais = 'ImageNet-1k'
    elif pesos is not None:
        pesos_iniciais = nome_pesos or 'pré-treino próprio'
    else:
        pesos_iniciais = 'aleatórios'
    max_epocas = MAX_EPOCAS if max_epocas is None else max_epocas
    paciencia = PACIENCIA if paciencia is None else paciencia
    run_id = f'{experimento}_{nome_modelo}_s{semente}'
    dir_run = DIR_CKPT / run_id
    dir_run.mkdir(parents=True, exist_ok=True)
    arq_fim, arq_ultimo, arq_melhor = dir_run / 'concluido.json', dir_run / 'ultimo.pt', dir_run / 'melhor.pt'

    if arq_fim.exists():                                        # já treinado: nada a fazer
        print(f'✔ {run_id} já concluído.')
        return json.loads(arq_fim.read_text())

    print(f'\n{"=" * 70}\n▶ {run_id} | {NOMES_EXIBICAO.get(nome_modelo, nome_modelo)} | '
            f'entrada {TAMANHO_ENTRADA[nome_modelo]} | pesos {pesos_iniciais} | LR {lr}\n{"=" * 70}')
    definir_sementes(semente)
    loader_treino, gerador = bd.criar_loader_treino(TAMANHO_ENTRADA[nome_modelo], semente)
    loader_val = bd.criar_loader_avaliacao(bd.df_val, TAMANHO_ENTRADA[nome_modelo])

    # Modelo, perda, otimizador, escalonador de LR e escalador da precisão mista
    modelo = criar_modelo(nome_modelo, pretreinado=pretreinado, config=config)
    if pesos is not None:
        carregar_pretreino(modelo, pesos)
    modelo = modelo.to(DEVICE, memory_format=torch.channels_last)
    criterio = nn.CrossEntropyLoss()
    otimizador = torch.optim.SGD(modelo.parameters(), lr=lr, momentum=MOMENTO,
                                 nesterov=True, weight_decay=DECAIMENTO_PESOS)
    passos_totais = max_epocas * len(loader_treino)
    passos_aquec = max(1, min(EPOCAS_AQUECIMENTO * len(loader_treino), passos_totais - 1))
    def fator_lr(passo):
        if passo < passos_aquec:                                # aquecimento linear
            return (passo + 1) / passos_aquec
        progresso = (passo - passos_aquec) / max(1, passos_totais - passos_aquec)
        return 0.5 * (1 + math.cos(math.pi * min(1.0, progresso)))   # decaimento cosseno
    escalonador = torch.optim.lr_scheduler.LambdaLR(otimizador, fator_lr)
    scaler = torch.amp.GradScaler(DEVICE.type, enabled=USAR_AMP)

    estado = {'epoca': 0, 'historico': [], 'melhor_f1': -1.0, 'melhor_epoca': 0, 'sem_melhora': 0}
    if arq_ultimo.exists():                                     # RETOMADA após queda da sessão
        ck = torch.load(arq_ultimo, map_location=DEVICE, weights_only=False)
        modelo.load_state_dict(ck['modelo']); otimizador.load_state_dict(ck['otimizador'])
        escalonador.load_state_dict(ck['escalonador']); scaler.load_state_dict(ck['scaler'])
        estado = ck['estado']
        print(f'↻ Retomando da época {estado["epoca"]} (melhor F1 val até agora: {estado["melhor_f1"]:.4f})')

    for epoca in range(estado['epoca'] + 1, max_epocas + 1):
        if estado['sem_melhora'] >= paciencia:                  # já tinha parado antes da queda
            break
        # Re-semeia a cada época: ordem dos lotes, aumento de dados e dropout reprodutíveis
        gerador.manual_seed(semente * 1000 + epoca)
        torch.manual_seed(semente * 1000 + epoca)
        if DEVICE.type == 'cuda':
            torch.cuda.reset_peak_memory_stats()

        t0 = time.time()
        perda_tr, acc_tr = treinar_uma_epoca(modelo, loader_treino, otimizador, escalonador, scaler, criterio)
        t_treino = time.time() - t0
        t0 = time.time()
        val = avaliar(modelo, loader_val, criterio)
        t_val = time.time() - t0
        mem = torch.cuda.max_memory_allocated() / 2**20 if DEVICE.type == 'cuda' else 0.0

        estado['historico'].append({
            'epoca': epoca, 'lr': otimizador.param_groups[0]['lr'],
            'perda_treino': perda_tr, 'acc_treino': acc_tr,
            'perda_val': val['perda'], 'acc_val': val['acuracia'], 'f1_val': val['f1_macro'],
            'tempo_treino_s': t_treino, 'tempo_val_s': t_val, 'mem_gpu_mb': mem})

        # Critério de decisão: F1 macro de VALIDAÇÃO
        melhorou = val['f1_macro'] > estado['melhor_f1']
        if melhorou:
            estado.update(melhor_f1=val['f1_macro'], melhor_epoca=epoca, sem_melhora=0)
            salvar_atomico(modelo.state_dict(), arq_melhor)    # checkpoint da melhor época
        else:
            estado['sem_melhora'] += 1
        estado['epoca'] = epoca

        # Checkpoint de TODA época (para retomar) e histórico em CSV
        salvar_atomico({'modelo': modelo.state_dict(), 'otimizador': otimizador.state_dict(),
                        'escalonador': escalonador.state_dict(), 'scaler': scaler.state_dict(),
                        'estado': estado}, arq_ultimo)
        pd.DataFrame(estado['historico']).to_csv(DIR_HIST / f'{run_id}.csv', index=False)

        print(f'época {epoca:2d}/{max_epocas} | perda tr {perda_tr:.4f} val {val["perda"]:.4f} | '
              f'acc tr {acc_tr:.4f} val {val["acuracia"]:.4f} | F1 val {val["f1_macro"]:.4f}'
              f'{" ★" if melhorou else ""} | {t_treino:.0f}s+{t_val:.0f}s | {mem / 1024:.1f} GB')
        if estado['sem_melhora'] >= paciencia:
            print(f'⏹ Parada antecipada: {paciencia} épocas sem melhora da F1 macro de validação.')
            break

    hist = pd.DataFrame(estado['historico'])
    resumo = {'run_id': run_id, 'experimento': experimento, 'rede': nome_modelo, 'semente': semente,
              'lr': lr, 'pesos_iniciais': pesos_iniciais, 'melhor_epoca': estado['melhor_epoca'], 'melhor_f1_val': estado['melhor_f1'],
              'epocas_treinadas': int(estado['epoca']),
              'parada': 'antecipada' if estado['sem_melhora'] >= paciencia else 'orçamento',
              'tempo_medio_epoca_s': float(hist.tempo_treino_s.mean()),
              'tempo_total_min': float((hist.tempo_treino_s + hist.tempo_val_s).sum() / 60),
              'mem_gpu_max_mb': float(hist.mem_gpu_mb.max()),
              'n_parametros': contar_parametros(modelo),
              'gpu': torch.cuda.get_device_name(0) if DEVICE.type == 'cuda' else 'cpu'}
    arq_fim.write_text(json.dumps(resumo, indent=2))
    print(f'✔ {run_id}: melhor F1 val = {resumo["melhor_f1_val"]:.4f} na época {resumo["melhor_epoca"]}')
    del modelo, otimizador
    if DEVICE.type == 'cuda':
        torch.cuda.empty_cache()
    return resumo

def listar_execucoes(apenas_concluidas=True):
    '''Resumos de todas as execuções previstas em EXPERIMENTOS que já terminaram.'''
    execucoes = []
    for exp, redes in EXPERIMENTOS.items():
        for rede, sementes in redes.items():
            for s in sementes:
                arq = DIR_CKPT / f'{exp}_{rede}_s{s}' / 'concluido.json'
                if arq.exists():
                    execucoes.append(json.loads(arq.read_text()))
                elif apenas_concluidas:
                    print(f'⚠ ainda não treinada: {exp}_{rede}_s{s}')
    return execucoes

# ------------------------------------------------------------------
# 6.1 Busca da LR na ResNet-18 (uma para o treino do zero e outra para o ajuste fino)
# ------------------------------------------------------------------
def buscar_lr(pretreinado=False):
    '''Define a LR usada por treinar_modelo: carrega o .json já salvo, faz a busca
    (se BUSCAR_LR) ou mantém a LR padrão do config.'''
    global LR, LR_AJUSTE
    sufixo = '_ajuste' if pretreinado else ''
    grade = GRADE_LR_AJUSTE if pretreinado else GRADE_LR
    arq_lr = DIR_SAIDA / f'lr_escolhida{sufixo}.json'
    tipo = 'ajuste fino' if pretreinado else 'treino do zero'

    if arq_lr.exists():
        lr = json.loads(arq_lr.read_text(encoding='utf-8'))['lr']
        print(f'LR ({tipo}) carregada de {arq_lr.name}: {lr}')
    elif BUSCAR_LR:
        resultados = []
        for lr_teste in grade:
            r = treinar_modelo('resnet18', f'buscaLR{sufixo}{lr_teste:g}', SEMENTE_PRINCIPAL, lr=lr_teste,
                               max_epocas=EPOCAS_BUSCA, paciencia=EPOCAS_BUSCA, pretreinado=pretreinado)
            resultados.append({'lr': lr_teste, 'melhor_f1_val': r['melhor_f1_val']})
        tab_busca = pd.DataFrame(resultados)
        tab_busca.to_csv(DIR_TAB / f'busca_lr{sufixo}.csv', index=False)
        display(tab_busca)
        lr = float(tab_busca.loc[tab_busca.melhor_f1_val.idxmax(), 'lr'])
        arq_lr.write_text(json.dumps({'lr': lr, 'grade': grade, 'epocas_por_config': EPOCAS_BUSCA,
                                      'rede': 'resnet18', 'criterio': 'F1 macro de validação'}, indent=2),
                          encoding='utf-8')
        print(f'LR ({tipo}) escolhida: {lr}')
    else:
        lr = LR_AJUSTE if pretreinado else LR
        print(f'Sem busca ({tipo}): usando a LR padrão = {lr} (declarar no relatório).')

    if pretreinado:
        LR_AJUSTE = lr
    else:
        LR = lr

# ------------------------------------------------------------------
# 6.2 Busca da topologia própria: variações da FolhaNet (item 4.1.4)
# ------------------------------------------------------------------
def buscar_topologia():
    '''Treina cada variação de VARIACOES_FOLHANET por EPOCAS_VARIACAO épocas (semente principal,
    LR do treino do zero) e escolhe a de maior F1 macro de validação. A escolha fica em
    topologia_escolhida.json e passa a ser a FolhaNet dos Exp. 3 e 4 (e da análise).
    Se o .json já existe, só o carrega. Chame depois de buscar_lr().'''
    arq = DIR_SAIDA / 'topologia_escolhida.json'
    if arq.exists():
        escolha = json.loads(arq.read_text(encoding='utf-8'))
        print(f'Topologia (FolhaNet) carregada de {arq.name}: versão "{escolha["nome"]}"')
    elif BUSCAR_TOPOLOGIA:
        resultados = []
        for nome, cfg in VARIACOES_FOLHANET.items():
            n_par = contar_parametros(criar_modelo('folhanet', config=cfg))
            assert n_par <= 5_000_000, f'A variação {nome} excede 5 M parâmetros ({n_par:,})'
            r = treinar_modelo('folhanet', f'varTopo_{nome}', SEMENTE_PRINCIPAL,
                               max_epocas=EPOCAS_VARIACAO, paciencia=EPOCAS_VARIACAO, config=cfg)
            resultados.append({'variacao': nome, 'estagios (canais, blocos, kernel)': str(cfg['estagios']),
                               'parametros': n_par, 'melhor_f1_val': r['melhor_f1_val'],
                               'melhor_epoca': r['melhor_epoca'],
                               'tempo_medio_epoca_s': r['tempo_medio_epoca_s']})
        tab_topo = pd.DataFrame(resultados)
        tab_topo.to_csv(DIR_TAB / 'busca_topologia.csv', index=False)
        display(tab_topo)
        # maior F1 macro de validação; em empate, a de menos parâmetros (rede pensada para celular)
        vencedora = tab_topo.sort_values(['melhor_f1_val', 'parametros'], ascending=[False, True]).iloc[0]
        escolha = {'nome': vencedora['variacao'], 'config': VARIACOES_FOLHANET[vencedora['variacao']],
                   'parametros': int(vencedora['parametros']), 'variacoes': list(VARIACOES_FOLHANET),
                   'epocas_por_config': EPOCAS_VARIACAO, 'semente': SEMENTE_PRINCIPAL, 'lr': LR,
                   'criterio': 'F1 macro de validação (Exp. 3); empate: menos parâmetros'}
        arq.write_text(json.dumps(escolha, indent=2, ensure_ascii=False), encoding='utf-8')
        print(f'Topologia escolhida: "{escolha["nome"]}" ({escolha["parametros"]:,} parâmetros)')
    else:
        escolha = {'nome': TOPOLOGIA_PADRAO, 'config': VARIACOES_FOLHANET[TOPOLOGIA_PADRAO]}
        print(f'Sem busca de topologia: usando a versão "{TOPOLOGIA_PADRAO}" (declarar no relatório).')
    definir_config_folhanet(escolha['config'])
    return escolha
