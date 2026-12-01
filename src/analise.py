'''Análise dos resultados (itens A1 a A6), McNemar e escolha do modelo final.
As contas ficam em metricas.py e as figuras em graficos.py; aqui ficam as tabelas
e a ordem da análise (rodar_analise, no fim do arquivo).'''
import json

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import classification_report, confusion_matrix
from statsmodels.stats.multitest import multipletests
from tqdm.auto import tqdm

from .config import *
from . import dados as bd
from . import graficos
from . import modelos
from .experimentos import exp1, exp2, exp3, exp4
from .metricas import (METRICAS, ROTULOS_MET, TIPOS_CONFUSAO, calcular_metricas, ic_bootstrap_f1, media_dp,
                       medir_tempo_predicao, tabela_por_classe, teste_mcnemar, tipo_confusao)
from .modelos import criar_modelo
from .pretreino import RUN_ID as RUN_PRETREINO
from .treino import avaliar, listar_execucoes
from .utils import display, Markdown

# Classes a exibir na galeria (14.2): None = as 5 de pior F1 no modelo final;
# ou uma lista de nomes de pasta; ou 'todas' (gera 38 figuras).
CLASSES_EXEMPLOS = None

# Ordem de exibição dos modelos (experimento, rede) nas tabelas e gráficos
ORDEM_EXPS = [exp1.NOME, exp2.NOME, exp3.NOME, exp4.NOME]
ORDEM_REDES = ['resnet18', 'inception_v3', 'vgg16_bn', 'folhanet']


def nome_modelo(exp, rede):
    '''Ex.: ("exp2", "resnet18") -> "ResNet-18 (Exp. 2)".'''
    return f'{NOMES_EXIBICAO[rede]} (Exp. {exp.replace("exp", "")})'


def ajustar_holm(tab):
    '''Vários McNemar ao mesmo tempo aumentam a chance de um falso "significativo".
    Acrescenta o p-valor ajustado por Holm-Bonferroni e a conclusão com ele.'''
    if len(tab) > 1:
        tab['p-valor (Holm)'] = multipletests(tab['p-valor'], method='holm')[1]
        tab['conclusão (Holm, α = 5%)'] = np.where(tab['p-valor (Holm)'] < 0.05, 'diferença significativa',
                                                    'sem evidência de diferença')
    return tab


# ------------------------------------------------------------------
# 9.2 Tabela-resumo do treinamento
# ------------------------------------------------------------------
def etapa_da_execucao(nome):
    '''Classifica uma pasta de checkpoint pela etapa do projeto (para somar o tempo de GPU).'''
    if nome.startswith('buscaLR'):
        return 'busca de LR'
    if nome.startswith('varTopo'):
        return 'busca de topologia'
    if nome.startswith('pretreino'):
        return 'pré-treino no Tiny ImageNet (Exp. 4)'
    return f'Exp. {nome.split("_")[0].replace("exp", "")}'

def resumo_treinamento(EXECUCOES):
    tab_treino = pd.DataFrame(EXECUCOES)[['experimento', 'rede', 'semente', 'lr', 'epocas_treinadas', 'melhor_epoca',
                                          'parada', 'melhor_f1_val', 'tempo_medio_epoca_s', 'tempo_total_min', 'gpu']]
    tab_treino['rede'] = tab_treino.rede.map(NOMES_EXIBICAO)
    tab_treino.to_csv(DIR_TAB / 'resumo_treinamento.csv', index=False)
    display(tab_treino.style.format({'melhor_f1_val': '{:.4f}', 'tempo_medio_epoca_s': '{:.0f}',
                                     'tempo_total_min': '{:.0f}'}))

    # Tempo de GPU de TODO o projeto (o relatório exige incluir o pré-treino do Exp. 4):
    # buscas de LR e de topologia, pré-treino e os treinos dos experimentos.
    linhas = []
    for arq in sorted(DIR_CKPT.glob('*/concluido.json')):
        r = json.loads(arq.read_text())
        linhas.append({'etapa': etapa_da_execucao(arq.parent.name), 'tempo_min': r['tempo_total_min']})
    if linhas:
        tab_gpu = (pd.DataFrame(linhas).groupby('etapa', sort=False)
                   .agg(execuções=('tempo_min', 'size'), tempo_min=('tempo_min', 'sum')))
        ordem = ['busca de LR', 'busca de topologia', 'pré-treino no Tiny ImageNet (Exp. 4)',
                 'Exp. 1', 'Exp. 2', 'Exp. 3', 'Exp. 4']
        tab_gpu = tab_gpu.reindex([e for e in ordem if e in tab_gpu.index] +
                                  [e for e in tab_gpu.index if e not in ordem])
        tab_gpu.loc['TOTAL'] = [tab_gpu['execuções'].sum(), tab_gpu.tempo_min.sum()]
        tab_gpu['tempo_h'] = tab_gpu.tempo_min / 60
        tab_gpu.reset_index().to_csv(DIR_TAB / 'tempo_gpu_total.csv', index=False)
        display(Markdown('### Tempo de GPU por etapa (inclui buscas e pré-treino)'))
        display(tab_gpu.style.format({'tempo_min': '{:.0f}', 'tempo_h': '{:.1f}', 'execuções': '{:.0f}'}))
        print(f'Tempo total de GPU do projeto: {tab_gpu.loc["TOTAL", "tempo_h"]:.1f} h')


# ------------------------------------------------------------------
# 9.3 Pré-treino do Exp. 4 no Tiny ImageNet (item 4.1 do enunciado)
# ------------------------------------------------------------------
def resumo_pretreino():
    '''Base de origem, resolução, épocas, tempo de GPU e acurácia na validação da base de origem.'''
    arq = DIR_CKPT / RUN_PRETREINO / 'concluido.json'
    if not arq.exists():
        print('⚠ Pré-treino do Exp. 4 ainda não concluído: tabela e curvas do pré-treino não geradas.')
        return
    r = json.loads(arq.read_text())
    tab = pd.DataFrame([{'base de origem': r['base'], 'classes': r['n_classes'],
                         'resolução': f'{r["resolucao"]}×{r["resolucao"]}', 'LR': r['lr'],
                         'épocas': r['epocas'], 'melhor época': r['melhor_epoca'],
                         'top-1 val (melhor época)': r['melhor_top1_val'],
                         'top-5 val (melhor época)': r['top5_val_na_melhor'],
                         'tempo médio por época (s)': r['tempo_medio_epoca_s'],
                         'tempo total de GPU (min)': r['tempo_total_min'], 'GPU': r['gpu']}])
    tab.to_csv(DIR_TAB / 'pretreino_tiny_imagenet.csv', index=False)
    display(Markdown('### Pré-treino da FolhaNet no Tiny ImageNet (Exp. 4)'))
    display(tab.style.format({'top-1 val (melhor época)': '{:.4f}', 'top-5 val (melhor época)': '{:.4f}',
                              'tempo médio por época (s)': '{:.0f}', 'tempo total de GPU (min)': '{:.0f}'}))
    graficos.curvas_pretreino(pd.read_csv(DIR_HIST / f'{RUN_PRETREINO}.csv'), r)


# ------------------------------------------------------------------
# 10.1 Predições de validação e teste (calculadas uma vez e guardadas)
# ------------------------------------------------------------------
def obter_predicoes(execucao, conjunto, DADOS_CONJ):
    '''Carrega (ou calcula e salva) as probabilidades softmax do melhor checkpoint.'''
    arq = DIR_PRED / f'{execucao["run_id"]}_{conjunto}.npz'
    if arq.exists():
        d = np.load(arq)
        return {'y': d['y'], 'probs': d['probs']}
    modelo = criar_modelo(execucao['rede']).to(DEVICE, memory_format=torch.channels_last)
    modelo.load_state_dict(torch.load(DIR_CKPT / execucao['run_id'] / 'melhor.pt', map_location=DEVICE))
    loader = bd.criar_loader_avaliacao(DADOS_CONJ[conjunto], TAMANHO_ENTRADA[execucao['rede']])
    r = avaliar(modelo, loader, nn.CrossEntropyLoss())
    np.savez_compressed(arq, y=r['rotulos'], probs=r['probs'])
    del modelo
    if DEVICE.type == 'cuda':
        torch.cuda.empty_cache()
    return {'y': r['rotulos'], 'probs': r['probs']}

def calcular_predicoes(EXECUCOES, CONJUNTOS, DADOS_CONJ):
    PRED = {}     # PRED[(run_id, conjunto)] = {'y': rótulos verdadeiros, 'probs': matriz N×38}
    for ex in tqdm(EXECUCOES, desc='Predições'):
        for conj in CONJUNTOS:
            PRED[(ex['run_id'], conj)] = obter_predicoes(ex, conj, DADOS_CONJ)
    return PRED


def execucoes_com_checkpoint(EXECUCOES):
    """Retorna as execuções dos Experimentos 1–4 que têm predições disponíveis:
    o melhor.pt (para calculá-las) ou as predições já salvas em predicoes/*.npz.

    Os arquivos concluido.json indicam que uma execução terminou, mas nem toda
    execução concluída possui checkpoint ou predições para as análises A1–A6.
    Com os .npz versionados, a análise é refeita sem os pesos e sem retreinar.
    """
    conjuntos = ['val'] + (['teste'] if LIBERAR_TESTE else [])
    disponiveis = []
    faltantes = []
    for ex in EXECUCOES:
        if ex['experimento'] not in ORDEM_EXPS:
            continue
        tem_pesos = (DIR_CKPT / ex['run_id'] / 'melhor.pt').exists()
        tem_predicoes = all((DIR_PRED / f'{ex["run_id"]}_{c}.npz').exists() for c in conjuntos)
        if tem_pesos or tem_predicoes:
            disponiveis.append(ex)
        else:
            faltantes.append(ex['run_id'])

    if faltantes:
        print('⚠ Execuções sem melhor.pt e sem predições salvas foram excluídas das análises de predição:')
        for run_id in faltantes:
            print(f'  - {run_id}')
    return disponiveis


# ------------------------------------------------------------------
# 10.3 Tabela por execução (rede × semente) em validação e teste  [A1]
# ------------------------------------------------------------------
def tabela_por_execucao(EXECUCOES, PRED, CONJUNTOS):
    linhas = []
    for ex in EXECUCOES:
        for conj in CONJUNTOS:
            d = PRED[(ex['run_id'], conj)]
            linha = {'run_id': ex['run_id'], 'experimento': ex['experimento'], 'rede': ex['rede'],
                     'semente': ex['semente'], 'conjunto': conj, **calcular_metricas(d['y'], d['probs'])}
            if conj == 'teste':
                linha['f1_ic95_inf'], linha['f1_ic95_sup'] = ic_bootstrap_f1(d['y'], d['probs'])
            linhas.append(linha)
    tab_exec = pd.DataFrame(linhas)
    tab_exec.to_csv(DIR_TAB / 'A1_metricas_por_execucao.csv', index=False)
    return tab_exec

def escolher_modelo_final(tab_exec, EXECUCOES):
    '''Escolha do MODELO FINAL: maior F1 macro de VALIDAÇÃO.'''
    val_exec = tab_exec[tab_exec.conjunto == 'val'].set_index('run_id')
    MELHOR_RUN = val_exec.f1_macro.idxmax()
    MELHOR = next(ex for ex in EXECUCOES if ex['run_id'] == MELHOR_RUN)
    # Melhor execução de cada experimento (também pela validação)
    MELHOR_POR_EXP = {exp: next(ex for ex in EXECUCOES if ex['run_id'] == g.f1_macro.idxmax())
                      for exp, g in val_exec.groupby('experimento')}

    fmt4 = {c: '{:.4f}' for c in METRICAS + ['f1_ic95_inf', 'f1_ic95_sup']}
    display(Markdown('### Métricas de cada execução (★ = modelo final, escolhido pela F1 macro de validação)'))
    tab_vis = tab_exec.assign(rede=tab_exec.rede.map(NOMES_EXIBICAO),
                              final=np.where(tab_exec.run_id == MELHOR_RUN, '★', ''))
    display(tab_vis.drop(columns='run_id').style.format(fmt4, na_rep='–')
            .apply(lambda r: ['background-color: #fff3b0' if r.final == '★' else '' for _ in r], axis=1))
    return MELHOR_RUN, MELHOR, MELHOR_POR_EXP


# ------------------------------------------------------------------
# 10.4 Resultados POR REDE: média ± desvio padrão entre sementes  [A1]
# ------------------------------------------------------------------
def tabela_por_rede(tab_exec, CONJUNTOS, MELHOR):
    linhas_rede = []
    for (exp, rede), g in tab_exec.groupby(['experimento', 'rede'], sort=False):
        linha = {'Exp.': exp.replace('exp', ''), 'Rede': NOMES_EXIBICAO[rede], 'sementes': g.semente.nunique()}
        for conj in CONJUNTOS:
            gc = g[g.conjunto == conj]
            for m in METRICAS:
                linha[f'{ROTULOS_MET[m]} ({conj})'] = media_dp(gc[m])
        if LIBERAR_TESTE:  # IC 95% da semente principal
            gp = g[(g.conjunto == 'teste') & (g.semente == SEMENTE_PRINCIPAL)]
            if len(gp):
                linha['IC 95% F1 (teste, s42)'] = f'[{gp.f1_ic95_inf.iloc[0]:.4f}; {gp.f1_ic95_sup.iloc[0]:.4f}]'
        linha['_f1_val_media'] = g[g.conjunto == 'val'].f1_macro.mean()
        linha['_chave'] = (exp, rede)
        linhas_rede.append(linha)
    tab_rede = pd.DataFrame(linhas_rede)
    # A "melhor rede" é um MODELO (experimento + rede): a ResNet-18 do Exp. 1 e a do Exp. 2 são modelos diferentes
    i_melhor = tab_rede._f1_val_media.idxmax()
    melhor = tab_rede.loc[i_melhor, '_chave']
    tab_vis = tab_rede.drop(columns=['_f1_val_media', '_chave'])
    tab_vis.to_csv(DIR_TAB / 'A1_tabela_geral_por_rede.csv', index=False)

    display(Markdown(f'### Tabela geral por modelo: 🏆 melhor modelo (maior F1 macro de validação, média das '
                     f'sementes): **{nome_modelo(*melhor)}** | ★ modelo final (melhor execução individual): '
                     f'**{nome_modelo(MELHOR["experimento"], MELHOR["rede"])} s{MELHOR["semente"]}**'))
    display(tab_vis.style
            .apply(lambda r: ['background-color: #c8f7c5; font-weight: bold' if r.name == i_melhor else ''
                              for _ in r], axis=1))
    return melhor


# ------------------------------------------------------------------
# 10.7 Valor da transferência de aprendizado  [A2]
# ------------------------------------------------------------------
# Cada par isola o efeito do pré-treinamento numa arquitetura: (exp. do zero, exp. pré-treinado, rede)
PARES_TRANSFERENCIA = [(exp1.NOME, exp2.NOME, 'resnet18'),
                       (exp1.NOME, exp2.NOME, 'inception_v3'),
                       (exp1.NOME, exp2.NOME, 'vgg16_bn'),
                       (exp3.NOME, exp4.NOME, 'folhanet')]
FRAC_CONVERGENCIA = 0.99   # "convergiu" = 1ª época com F1 val >= 99% da melhor F1 val da execução

def convergencia(execucao):
    '''F1 de validação na 1ª época e 1ª época em que a F1 de validação chega a
    FRAC_CONVERGENCIA da melhor F1 da própria execução (velocidade de convergência).'''
    h = pd.read_csv(DIR_HIST / f'{execucao["run_id"]}.csv')
    alvo = FRAC_CONVERGENCIA * h.f1_val.max()
    return {'f1_epoca1': float(h.f1_val.iloc[0]),
            'epoca_convergencia': int(h.loc[h.f1_val >= alvo, 'epoca'].iloc[0]),
            'melhor_epoca': execucao['melhor_epoca']}

def valor_transferencia(EXECUCOES, tab_exec, PRED, CONJUNTOS, CONJ):
    '''A2: ganho de F1 macro (pré-treinada - do zero) por arquitetura, McNemar na semente
    principal e número de épocas até a melhor validação / até convergir.'''
    linhas, linhas_mcnemar, pares_ok = [], [], []
    ids = {ex['run_id'] for ex in EXECUCOES}
    for e_zero, e_pre, rede in PARES_TRANSFERENCIA:
        g_zero = tab_exec[(tab_exec.experimento == e_zero) & (tab_exec.rede == rede)]
        g_pre = tab_exec[(tab_exec.experimento == e_pre) & (tab_exec.rede == rede)]
        if g_zero.empty or g_pre.empty:
            print(f'⚠ A2: faltam execuções de {NOMES_EXIBICAO[rede]} em {e_zero} ou {e_pre}; par ignorado.')
            continue
        pares_ok.append((e_zero, e_pre, rede))
        linha = {'Rede': NOMES_EXIBICAO[rede], 'comparação': f'{e_zero} → {e_pre}',
                 'sementes': f'{g_zero.semente.nunique()} × {g_pre.semente.nunique()}'}

        # (a) Desempenho final: F1 macro (média ± dp entre sementes) e ganho absoluto
        for conj in CONJUNTOS:
            f_zero = g_zero[g_zero.conjunto == conj].f1_macro
            f_pre = g_pre[g_pre.conjunto == conj].f1_macro
            linha[f'F1 {conj} (do zero)'] = media_dp(f_zero)
            linha[f'F1 {conj} (pré-treinada)'] = media_dp(f_pre)
            linha[f'ganho F1 {conj}'] = f_pre.mean() - f_zero.mean()
            # ganho relativo no ERRO: quanto da F1 que faltava (1 - F1) o pré-treino recuperou
            linha[f'redução do erro (1-F1) {conj}'] = 1 - (1 - f_pre.mean()) / max(1e-12, 1 - f_zero.mean())

        # (b) Velocidade de convergência
        for rotulo, exp in (('do zero', e_zero), ('pré-treinada', e_pre)):
            conv = pd.DataFrame([convergencia(ex) for ex in EXECUCOES
                                 if ex['experimento'] == exp and ex['rede'] == rede])
            linha[f'F1 val época 1 ({rotulo})'] = media_dp(conv.f1_epoca1)
            linha[f'épocas até {FRAC_CONVERGENCIA:.0%} da melhor F1 ({rotulo})'] = media_dp(conv.epoca_convergencia, 1)
            linha[f'melhor época ({rotulo})'] = media_dp(conv.melhor_epoca, 1)
        linhas.append(linha)

        # (c) McNemar: mesmas imagens, semente principal (A = do zero, B = pré-treinada)
        par = (f'{e_zero}_{rede}_s{SEMENTE_PRINCIPAL}', f'{e_pre}_{rede}_s{SEMENTE_PRINCIPAL}')
        if set(par) <= ids:
            linhas_mcnemar.append({'Rede': NOMES_EXIBICAO[rede], 'conjunto': CONJ,
                                   **teste_mcnemar(PRED, par[0], par[1], CONJ)})

    if not linhas:
        print('A2: treine pelo menos um par (Exp. 1 e 2, ou Exp. 3 e 4) para medir a transferência.')
        return None
    tab_a2 = pd.DataFrame(linhas)
    tab_a2.to_csv(DIR_TAB / 'A2_valor_transferencia.csv', index=False)
    display(Markdown('### A2: valor da transferência de aprendizado (pré-treinada − do zero)'))
    fmt = {c: '{:+.4f}' for c in tab_a2.columns if c.startswith('ganho')}
    fmt.update({c: '{:.1%}' for c in tab_a2.columns if c.startswith('redução')})
    display(tab_a2.style.format(fmt))

    if linhas_mcnemar:
        tab_mc = ajustar_holm(pd.DataFrame(linhas_mcnemar))
        tab_mc.to_csv(DIR_TAB / 'A2_mcnemar_transferencia.csv', index=False)
        aviso = '' if CONJ == 'teste' else ' ⚠ ainda na VALIDAÇÃO: o protocolo pede o TESTE (LIBERAR_TESTE = True)'
        display(Markdown(f'### A2: McNemar do zero × pré-treinada, semente {SEMENTE_PRINCIPAL}, '
                         f'conjunto {CONJ}{aviso}'))
        display(tab_mc.style.format({'estatística': '{:.3f}', 'p-valor': '{:.4g}', 'p-valor (Holm)': '{:.4g}'}))

    # Leitura rápida: o ganho é o mesmo para todas? Pesa mais no final ou na convergência?
    col_ganho = f'ganho F1 {CONJ}'
    for _, r in tab_a2.iterrows():
        print(f'  {r.Rede:20s} ganho F1 ({CONJ}) = {r[col_ganho]:+.4f} | melhor época: '
              f'{r["melhor época (do zero)"]} → {r["melhor época (pré-treinada)"]} | F1 val na época 1: '
              f'{r["F1 val época 1 (do zero)"]} → {r["F1 val época 1 (pré-treinada)"]}')

    graficos.curvas_transferencia(EXECUCOES, pares_ok)
    return tab_a2


# ------------------------------------------------------------------
# 10.6 Relatório de classificação (por classe) de cada rede, semente principal
# ------------------------------------------------------------------
def relatorios_classificacao(EXECUCOES, PRED, CONJ):
    for ex in EXECUCOES:
        if ex['semente'] != SEMENTE_PRINCIPAL:
            continue
        d = PRED[(ex['run_id'], CONJ)]
        print(f'\n{"=" * 80}\n{NOMES_EXIBICAO[ex["rede"]]} ({ex["experimento"]}, s{ex["semente"]}), conjunto: {CONJ}\n{"=" * 80}')
        # recall = sensibilidade; support = nº de imagens reais da classe
        print(classification_report(d['y'], d['probs'].argmax(1), labels=np.arange(bd.K),
                                    target_names=bd.NOMES_CURTOS, digits=4, zero_division=0))


# ------------------------------------------------------------------
# 11.1 Desempenho × custo  [A3]
# ------------------------------------------------------------------
def tabela_custo(ordem, EXECUCOES, tab_exec, CONJ):
    '''A3: uma linha por MODELO (experimento + rede), para não misturar do zero com pré-treinada.
    O tempo de predição depende só da arquitetura (não dos pesos): é medido uma vez por rede.'''
    tempos_predicao, linhas_custo = {}, []
    for exp, rede in ordem:
        execs = [ex for ex in EXECUCOES if ex['experimento'] == exp and ex['rede'] == rede]
        f1s = tab_exec[(tab_exec.experimento == exp) & (tab_exec.rede == rede) & (tab_exec.conjunto == CONJ)].f1_macro
        linha = {'experimento': exp, 'rede': rede, 'Exp.': exp.replace('exp', ''), 'Rede': NOMES_EXIBICAO[rede],
                 'parâmetros (M)': execs[0]['n_parametros'] / 1e6,
                 'entrada': TAMANHO_ENTRADA[rede],
                 'tempo/época treino (s)': np.mean([e['tempo_medio_epoca_s'] for e in execs]),
                 'memória GPU treino (GB)': max(e['mem_gpu_max_mb'] for e in execs) / 1024,
                 f'F1 macro ({CONJ})': f1s.mean()}
        if rede not in tempos_predicao:
            t = {}
            if DEVICE.type == 'cuda':
                t['predição 1000 imgs GPU (s)'] = medir_tempo_predicao(rede, DEVICE, N_IMGS_TEMPO_GPU, 100)
            if MEDIR_CPU:
                t['predição 1000 imgs CPU (s, extrap.)'] = medir_tempo_predicao(rede, torch.device('cpu'),
                                                                                N_IMGS_TEMPO_CPU, 1)
            tempos_predicao[rede] = t
        linha.update(tempos_predicao[rede])
        linhas_custo.append(linha)
    tab_custo = pd.DataFrame(linhas_custo)
    tab_custo.drop(columns=['experimento', 'rede']).to_csv(DIR_TAB / 'A3_desempenho_custo.csv', index=False)
    display(tab_custo.drop(columns=['experimento', 'rede']).style.format(precision=3))
    return tab_custo


# ------------------------------------------------------------------
# 12.1 Tabela por classe (um-contra-todos)  [A4]
# ------------------------------------------------------------------
def tabelas_por_classe(MELHOR_POR_EXP, PRED, CONJ):
    TAB_CLASSE = {}
    for exp, ex in MELHOR_POR_EXP.items():
        d = PRED[(ex['run_id'], CONJ)]
        TAB_CLASSE[exp] = tabela_por_classe(d['y'], d['probs'])
        TAB_CLASSE[exp].to_csv(DIR_TAB / f'A4_por_classe_{ex["run_id"]}_{CONJ}.csv', index=False)
        display(Markdown(f'### {exp.upper()}: melhor execução = {NOMES_EXIBICAO[ex["rede"]]} '
                         f'(s{ex["semente"]}), conjunto {CONJ}, ordenado pela F1 (piores primeiro)'))
        display(TAB_CLASSE[exp].sort_values('F1').style
                .format({'precisão': '{:.4f}', 'sensibilidade': '{:.4f}', 'F1': '{:.4f}', 'AUC': '{:.5f}'})
                .background_gradient(subset=['F1'], cmap='RdYlGn', vmin=TAB_CLASSE[exp].F1.min(), vmax=1))
    return TAB_CLASSE


# ------------------------------------------------------------------
# 13.2 e 13.3 Modelo final: matriz de confusão e pares mais confundidos  [A5]
# ------------------------------------------------------------------
def confusoes_modelo_final(PRED, MELHOR_RUN, MELHOR, CONJ):
    K, CLASSES, NOMES_CURTOS = bd.K, bd.CLASSES, bd.NOMES_CURTOS
    d_final = PRED[(MELHOR_RUN, CONJ)]
    y_f, pred_f = d_final['y'], d_final['probs'].argmax(1)
    cm_norm = confusion_matrix(y_f, pred_f, labels=np.arange(K), normalize='true')
    cm_cont = confusion_matrix(y_f, pred_f, labels=np.arange(K))

    display(Markdown(f'## 🏆 Modelo final: **{NOMES_EXIBICAO[MELHOR["rede"]]}** ({MELHOR["experimento"]}, '
                     f'semente {MELHOR["semente"]}), F1 macro de validação = {MELHOR["melhor_f1_val"]:.4f}'))
    graficos.matriz_modelo_final(cm_norm, MELHOR, CONJ)

    # 13.3 Os 10 pares de classes mais confundidos e o tipo de cada confusão
    pares = [{'real': NOMES_CURTOS[i], 'predita': NOMES_CURTOS[j], 'n_erros': int(cm_cont[i, j]),
              '% da classe real': cm_norm[i, j] * 100, 'tipo': tipo_confusao(CLASSES[i], CLASSES[j])}
             for i in range(K) for j in range(K) if i != j and cm_cont[i, j] > 0]
    tab_pares = pd.DataFrame(pares, columns=['real', 'predita', 'n_erros', '% da classe real', 'tipo'])
    tab_pares = tab_pares.sort_values('n_erros', ascending=False)
    tab_pares.head(10).to_csv(DIR_TAB / 'A5_top10_pares_confundidos.csv', index=False)
    display(Markdown('### 10 pares mais confundidos (modelo final)'))
    display(tab_pares.head(10).reset_index(drop=True).style.format({'% da classe real': '{:.2f}%'}))

    # Distribuição de TODOS os erros por tipo (a direção doença -> sadia fica separada do alarme falso)
    resumo_tipos = tab_pares.groupby('tipo').n_erros.sum().reindex(TIPOS_CONFUSAO).fillna(0).astype(int)
    resumo_tipos.rename_axis('tipo').reset_index().to_csv(DIR_TAB / 'A5_tipos_de_erro.csv', index=False)
    display(Markdown(f'**Total de erros: {int(resumo_tipos.sum())} em {len(y_f)} imagens**'))
    graficos.tipos_de_erro(resumo_tipos)

    # Visão binária doente × sadia, qualquer que seja a cultura (discussão crítica, item 1):
    # quantas folhas doentes o app chamaria de sadias (o erro mais caro) e quantos alarmes falsos.
    sadia = np.array([bd.eh_sadia(c) for c in CLASSES])
    real_doente, pred_doente = ~sadia[y_f], ~sadia[pred_f]
    n_doentes, n_sadias = int(real_doente.sum()), int((~real_doente).sum())
    nao_detectadas = int((real_doente & ~pred_doente).sum())
    alarmes = int((~real_doente & pred_doente).sum())
    tab_bin = pd.DataFrame([{
        'folhas doentes': n_doentes, 'doentes preditas como sadias (não detectadas)': nao_detectadas,
        'sensibilidade para doença': 1 - nao_detectadas / max(1, n_doentes),
        'folhas sadias': n_sadias, 'sadias preditas como doentes (alarme falso)': alarmes,
        'especificidade (sadia)': 1 - alarmes / max(1, n_sadias)}])
    tab_bin.to_csv(DIR_TAB / f'A5_doente_vs_sadia_{CONJ}.csv', index=False)
    display(Markdown('### Doente × sadia (qualquer cultura), modelo final'))
    display(tab_bin.style.format({'sensibilidade para doença': '{:.4f}', 'especificidade (sadia)': '{:.4f}'}))
    return d_final, y_f, resumo_tipos


# ------------------------------------------------------------------
# 14.1 Contagem de VP, FP, FN, VN de todas as classes (modelo final)
# ------------------------------------------------------------------
def vp_fp_fn_vn_modelo_final(y_f, d_final, MELHOR, CONJ):
    tab_final = tabela_por_classe(y_f, d_final['probs'])
    tab_final.to_csv(DIR_TAB / f'vp_fp_fn_vn_modelo_final_{CONJ}.csv', index=False)
    graficos.vp_fn_fp_por_classe(tab_final, MELHOR, CONJ)
    return tab_final


# ------------------------------------------------------------------
# 14.2 e 14.3 Galerias de exemplos VP / FP / FN / VN
# ------------------------------------------------------------------
def galerias_exemplos(tab_final, y_f, d_final, MELHOR, MELHOR_RUN, MELHOR_POR_EXP, TAB_CLASSE, PRED,
                      DADOS_CONJ, CONJ):
    CLASSES = bd.CLASSES
    if CLASSES_EXEMPLOS is None:
        indices_ex = list(tab_final.F1.sort_values().index[:5])
    elif CLASSES_EXEMPLOS == 'todas':
        indices_ex = list(range(bd.K))
    else:
        indices_ex = [bd.CLASSE_PARA_IDX[c] for c in CLASSES_EXEMPLOS]

    arquivos_conj = DADOS_CONJ[CONJ].arquivo.to_numpy()    # mesma ordem das predições (loader sem embaralhar)
    for c in indices_ex:
        fig = graficos.mostrar_vp_fp_fn_vn(c, y_f, d_final['probs'], arquivos_conj,
                                           titulo=f'Modelo final: {NOMES_EXIBICAO[MELHOR["rede"]]}, {CONJ}. '
                                                  f'F1_c = {tab_final.F1[c]:.4f}')
        graficos.salvar_figura(fig, f'12_exemplos_vp_fp_fn_vn_{CLASSES[c]}'); graficos.plt.show()

    # 14.3 Os mesmos exemplos para a melhor execução de CADA experimento (pior classe de cada uma)
    for exp, ex in MELHOR_POR_EXP.items():
        if ex['run_id'] == MELHOR_RUN:
            continue                                           # já exibido acima
        d = PRED[(ex['run_id'], CONJ)]
        c = int(TAB_CLASSE[exp].F1.idxmin())
        fig = graficos.mostrar_vp_fp_fn_vn(c, d['y'], d['probs'], arquivos_conj,
                                           titulo=f'{exp.upper()}: {NOMES_EXIBICAO[ex["rede"]]}, {CONJ}. '
                                                  f'F1_c = {TAB_CLASSE[exp].F1[c]:.4f}')
        graficos.salvar_figura(fig, f'12_exemplos_{ex["run_id"]}_{CLASSES[c]}'); graficos.plt.show()


# ------------------------------------------------------------------
# 15.1 Desempenho em culturas de classe única × culturas com várias condições  [A6]
# ------------------------------------------------------------------
def especie_ou_sintoma(MELHOR_POR_EXP, PRED, TAB_CLASSE, CONJ):
    cultura_idx = np.array([bd.separar_classe(c)[0] for c in bd.CLASSES])
    grupo_classe = np.where(np.isin(cultura_idx, bd.CULTURAS_UNICAS), 'classe única (espécie basta)',
                            'várias condições (sintoma)')
    linhas_a6, linhas_erros, dados_plot = [], [], []
    for exp, ex in MELHOR_POR_EXP.items():
        d = PRED[(ex['run_id'], CONJ)]
        y, pred = d['y'], d['probs'].argmax(1)
        tc = TAB_CLASSE[exp].assign(grupo=grupo_classe)
        # (a) F1 e sensibilidade médias por grupo de classes
        for g, gg in tc.groupby('grupo'):
            linhas_a6.append({'experimento': exp, 'rede': NOMES_EXIBICAO[ex['rede']], 'grupo': g,
                              'nº classes': len(gg), 'F1 média': gg.F1.mean(), 'F1 mínima': gg.F1.min(),
                              'sensibilidade média': gg.sensibilidade.mean()})
        # (b) nas culturas com várias condições: o erro foi de CULTURA ou de SINTOMA?
        multi = ~np.isin(cultura_idx[y], bd.CULTURAS_UNICAS)
        erro = pred != y
        erro_cultura = erro & (cultura_idx[pred] != cultura_idx[y])
        linhas_erros.append({'experimento': exp, 'rede': NOMES_EXIBICAO[ex['rede']],
                             'imagens (várias condições)': int(multi.sum()), 'erros': int(erro[multi].sum()),
                             'erros de CULTURA': int(erro_cultura[multi].sum()),
                             'erros de SINTOMA (cultura certa)': int((erro & ~erro_cultura)[multi].sum()),
                             'acurácia da cultura': float(np.mean(~erro_cultura[multi])),
                             'acurácia da condição': float(np.mean(~erro[multi]))})
        dados_plot.append(tc.assign(rede=f'{exp.upper()}: {NOMES_EXIBICAO[ex["rede"]]}'))

    tab_a6 = pd.DataFrame(linhas_a6)
    tab_a6.to_csv(DIR_TAB / 'A6_especie_vs_sintoma.csv', index=False)
    display(Markdown('### F1 por grupo de culturas'))
    display(tab_a6.style.format({'F1 média': '{:.4f}', 'F1 mínima': '{:.4f}', 'sensibilidade média': '{:.4f}'}))
    tab_erros_a6 = pd.DataFrame(linhas_erros)
    tab_erros_a6.to_csv(DIR_TAB / 'A6_erros_cultura_vs_sintoma.csv', index=False)
    display(Markdown('### Culturas com várias condições: erro de cultura × erro de sintoma'))
    display(tab_erros_a6.style.format({'acurácia da cultura': '{:.4f}', 'acurácia da condição': '{:.4f}'}))

    graficos.especie_vs_sintoma(dados_plot)


# ------------------------------------------------------------------
# 16.1 Teste de McNemar: Exp. 1 × Exp. 3
# ------------------------------------------------------------------
def mcnemar_exp1_vs_exp3(EXECUCOES, MELHOR_POR_EXP, PRED, CONJ):
    E1, E3 = exp1.NOME, exp3.NOME
    ids = {ex['run_id'] for ex in EXECUCOES}
    comparacoes = []
    par_principal = (f'{E1}_resnet18_s{SEMENTE_PRINCIPAL}', f'{E3}_folhanet_s{SEMENTE_PRINCIPAL}')
    if set(par_principal) <= ids:
        comparacoes.append(par_principal)
    if {E1, E3} <= set(MELHOR_POR_EXP):
        par_melhores = (MELHOR_POR_EXP[E1]['run_id'], MELHOR_POR_EXP[E3]['run_id'])
        if par_melhores not in comparacoes:
            comparacoes.append(par_melhores)
    # Todas as redes do Exp. 1 contra a FolhaNet (semente principal)
    for ex in EXECUCOES:
        par = (ex['run_id'], f'{E3}_folhanet_s{SEMENTE_PRINCIPAL}')
        if ex['experimento'] == E1 and ex['semente'] == SEMENTE_PRINCIPAL and par[1] in ids and par not in comparacoes:
            comparacoes.append(par)

    if comparacoes:
        tab_mcnemar = ajustar_holm(pd.DataFrame([teste_mcnemar(PRED, a, b, CONJ) for a, b in comparacoes]))
        tab_mcnemar.to_csv(DIR_TAB / 'mcnemar_exp1_vs_exp3.csv', index=False)
        display(tab_mcnemar.style.format({'estatística': '{:.3f}', 'p-valor': '{:.4g}', 'p-valor (Holm)': '{:.4g}'}))
    else:
        print('Treine as redes dos dois experimentos para rodar o McNemar.')


# ------------------------------------------------------------------
# 17.1 Quadro-resumo e destaque do modelo final
# ------------------------------------------------------------------
def resumo_modelo_final(tab_exec, tab_custo, tab_final, resumo_tipos, EXECUCOES, MELHOR_RUN, MELHOR, CONJ):
    final_val = tab_exec[(tab_exec.run_id == MELHOR_RUN) & (tab_exec.conjunto == 'val')].iloc[0]
    final_conj = tab_exec[(tab_exec.run_id == MELHOR_RUN) & (tab_exec.conjunto == CONJ)].iloc[0]
    custo_final = tab_custo[(tab_custo.rede == MELHOR['rede']) &
                            (tab_custo.experimento == MELHOR['experimento'])].iloc[0]

    texto = f'''
## 🏆 Modelo final: {NOMES_EXIBICAO[MELHOR["rede"]]} ({MELHOR["experimento"].upper()}, semente {MELHOR["semente"]})

| | Validação | {CONJ.capitalize()} |
|---|---|---|
| Acurácia | {final_val.acuracia:.4f} | {final_conj.acuracia:.4f} |
| Precisão macro | {final_val.precisao_macro:.4f} | {final_conj.precisao_macro:.4f} |
| **Sensibilidade macro** | {final_val.sensibilidade_macro:.4f} | {final_conj.sensibilidade_macro:.4f} |
| **F1 macro** | **{final_val.f1_macro:.4f}** | **{final_conj.f1_macro:.4f}** |
| AUC macro | {final_val.auc_macro:.5f} | {final_conj.auc_macro:.5f} |

* Escolhido pela **F1 macro de validação** entre {len(EXECUCOES)} execuções; melhor época = {MELHOR["melhor_epoca"]} de {MELHOR["epocas_treinadas"]} treinadas.
* Tamanho: {custo_final["parâmetros (M)"]:.2f} M parâmetros; entrada {TAMANHO_ENTRADA[MELHOR["rede"]]}×{TAMANHO_ENTRADA[MELHOR["rede"]]}.
* Classe mais difícil: **{tab_final.loc[tab_final.F1.idxmin(), "classe"]}** (F1 = {tab_final.F1.min():.4f}).
* Erros: {int(resumo_tipos.sum())} no total, sendo {int(resumo_tipos.get(TIPOS_CONFUSAO[3], 0))} entre culturas e {int(resumo_tipos.get(TIPOS_CONFUSAO[0], 0))} de doença classificada como sadia na mesma cultura.
'''
    display(Markdown(texto))
    (DIR_TAB / 'resumo_modelo_final.md').write_text(texto, encoding='utf-8')
    print('Todos os artefatos (tabelas .csv, figuras .png, históricos e partição) estão em:', DIR_SAIDA)


# ==================================================================
# Ordem da análise (seções 9 a 17 do notebook)
# ==================================================================
def rodar_analise():
    # 4.3 Documentação da FolhaNet na versão escolhida pela busca (tabela, parâmetros, campo receptivo)
    modelos.documentar_folhanet()

    # 9.1 e 9.2 Curvas de treino, tempo de GPU e pré-treino do Exp. 4
    EXECUCOES = listar_execucoes()
    if not EXECUCOES:
        print('Nenhuma execução concluída: nada a analisar.')
        return
    EXECUCOES_PRED = execucoes_com_checkpoint(EXECUCOES)
    for ex in EXECUCOES:
        graficos.plotar_curvas(ex)
    graficos.comparacao_curvas(EXECUCOES)
    resumo_treinamento(EXECUCOES)
    resumo_pretreino()

    # 10.1 Conjunto usado nas análises finais e predições
    CONJ = 'teste' if LIBERAR_TESTE else 'val'
    CONJUNTOS = ['val'] + (['teste'] if LIBERAR_TESTE else [])
    DADOS_CONJ = {'val': bd.df_val, 'teste': bd.df_teste}
    print(f'Análises finais sobre: {CONJ.upper()}' + ('' if LIBERAR_TESTE else '  (teste ainda bloqueado)'))
    if not EXECUCOES_PRED:
        print('Nenhuma execução dos Experimentos 1–4 possui melhor.pt; análises finais não podem ser calculadas.')
        return
    PRED = calcular_predicoes(EXECUCOES_PRED, CONJUNTOS, DADOS_CONJ)

    # 10.3 a 10.6 A1: tabela geral e modelo final
    tab_exec = tabela_por_execucao(EXECUCOES_PRED, PRED, CONJUNTOS)
    MELHOR_RUN, MELHOR, MELHOR_POR_EXP = escolher_modelo_final(tab_exec, EXECUCOES_PRED)
    melhor_modelo = tabela_por_rede(tab_exec, CONJUNTOS, MELHOR)
    # Modelos = pares (experimento, rede) já treinados, na ordem Exp. 1..4
    presentes = set(zip(tab_exec.experimento, tab_exec.rede))
    ordem = [(e, r) for e in ORDEM_EXPS for r in ORDEM_REDES if (e, r) in presentes]
    graficos.metricas_por_rede(tab_exec, ordem, CONJ, melhor_modelo)
    relatorios_classificacao(EXECUCOES_PRED, PRED, CONJ)

    # A2: valor da transferência (Exp. 1 → 2 em cada consagrada; Exp. 3 → 4 na FolhaNet)
    valor_transferencia(EXECUCOES_PRED, tab_exec, PRED, CONJUNTOS, CONJ)

    # 11 A3: desempenho × custo
    tab_custo = tabela_custo(ordem, EXECUCOES_PRED, tab_exec, CONJ)
    graficos.f1_vs_tempo(tab_custo, CONJ)

    # 12 A4: métricas por classe e ROC
    TAB_CLASSE = tabelas_por_classe(MELHOR_POR_EXP, PRED, CONJ)
    for exp, ex in MELHOR_POR_EXP.items():
        graficos.plotar_roc(ex, PRED, CONJ)

    # 13 e 14 A5: modelo final
    graficos.matrizes_por_rede(EXECUCOES_PRED, PRED, tab_exec, MELHOR_RUN, CONJ)
    d_final, y_f, resumo_tipos = confusoes_modelo_final(PRED, MELHOR_RUN, MELHOR, CONJ)
    tab_final = vp_fp_fn_vn_modelo_final(y_f, d_final, MELHOR, CONJ)
    galerias_exemplos(tab_final, y_f, d_final, MELHOR, MELHOR_RUN, MELHOR_POR_EXP, TAB_CLASSE, PRED,
                      DADOS_CONJ, CONJ)

    # 15 A6: espécie ou sintoma
    especie_ou_sintoma(MELHOR_POR_EXP, PRED, TAB_CLASSE, CONJ)

    # 16 McNemar e 17 resumo
    mcnemar_exp1_vs_exp3(EXECUCOES_PRED, MELHOR_POR_EXP, PRED, CONJ)
    resumo_modelo_final(tab_exec, tab_custo, tab_final, resumo_tipos, EXECUCOES_PRED, MELHOR_RUN, MELHOR, CONJ)
