'''Funções de métricas: macro, AUC/ROC, bootstrap, tabela por classe, McNemar e tempo de predição.'''
import math
import time

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             precision_recall_fscore_support, multilabel_confusion_matrix,
                             roc_curve, auc)
from sklearn.preprocessing import label_binarize
from statsmodels.stats.contingency_tables import mcnemar

from .config import *
from . import dados as bd
from .modelos import criar_modelo

METRICAS = ['acuracia', 'precisao_macro', 'sensibilidade_macro', 'f1_macro', 'auc_macro']
ROTULOS_MET = {'acuracia': 'Acurácia', 'precisao_macro': 'Precisão', 'sensibilidade_macro': 'Sensibilidade',
               'f1_macro': 'F1 macro', 'auc_macro': 'AUC macro'}


def auc_por_classe(y, probs):
    '''AUC um-contra-todos de cada classe (NaN se a classe não tem positivos ou negativos).'''
    K = bd.K
    Y = label_binarize(y, classes=np.arange(K))
    aucs = np.full(K, np.nan)
    for c in range(K):
        if 0 < Y[:, c].sum() < len(y):
            fpr, tpr, _ = roc_curve(Y[:, c], probs[:, c])
            aucs[c] = auc(fpr, tpr)
    return aucs

def calcular_metricas(y, probs):
    pred = probs.argmax(1)
    rotulos = np.arange(bd.K)
    return {'acuracia': accuracy_score(y, pred),
            'precisao_macro': precision_score(y, pred, average='macro', labels=rotulos, zero_division=0),
            'sensibilidade_macro': recall_score(y, pred, average='macro', labels=rotulos, zero_division=0),
            'f1_macro': f1_score(y, pred, average='macro', labels=rotulos, zero_division=0),
            'auc_macro': np.nanmean(auc_por_classe(y, probs))}

def f1_macro_rapido(y, pred):
    K = bd.K
    cm = np.bincount(y * K + pred, minlength=K * K).reshape(K, K)
    vp = np.diag(cm)
    fp = cm.sum(0) - vp
    fn = cm.sum(1) - vp
    denom = 2 * vp + fp + fn
    return np.mean(np.where(denom > 0, 2 * vp / np.maximum(denom, 1), 0.0))

def ic_bootstrap_f1(y, probs, n=N_BOOTSTRAP, semente=SEMENTE_PRINCIPAL):
    '''IC 95% (percentis 2,5 e 97,5) da F1 macro, reamostrando as imagens com reposição.'''
    rng = np.random.default_rng(semente)
    pred = probs.argmax(1)
    N = len(y)
    valores = [f1_macro_rapido(y[idx], pred[idx]) for idx in (rng.integers(0, N, N) for _ in range(n))]
    return np.percentile(valores, [2.5, 97.5])


def media_dp(serie, casas=4):
    '''"0.9876 ± 0.0012" com 2+ sementes; só a média com 1 semente.'''
    serie = pd.Series(serie, dtype=float)
    if len(serie) > 1:
        return f'{serie.mean():.{casas}f} ± {serie.std(ddof=1):.{casas}f}'
    return f'{serie.mean():.{casas}f}'

@torch.inference_mode()
def medir_tempo_predicao(rede, dispositivo, n_imgs, lote):
    tam = TAMANHO_ENTRADA[rede]
    modelo = criar_modelo(rede).eval().to(dispositivo)
    x = torch.randn(lote, 3, tam, tam, device=dispositivo)
    if dispositivo.type == 'cuda':
        modelo = modelo.to(memory_format=torch.channels_last)
        x = x.contiguous(memory_format=torch.channels_last)
    sincronizar = torch.cuda.synchronize if dispositivo.type == 'cuda' else (lambda: None)
    n_lotes = math.ceil(n_imgs / lote)
    with torch.autocast(device_type=dispositivo.type, dtype=torch.float16, enabled=dispositivo.type == 'cuda'):
        for _ in range(3):            
            modelo(x)
        sincronizar()
        t0 = time.perf_counter()
        for _ in range(n_lotes):
            modelo(x)
        sincronizar()                   
    dt = time.perf_counter() - t0
    del modelo
    return dt * 1000 / (n_lotes * lote)


def tabela_por_classe(y, probs):
    K = bd.K
    pred = probs.argmax(1)
    p, r, f, s = precision_recall_fscore_support(y, pred, labels=np.arange(K), zero_division=0)
    mcm = multilabel_confusion_matrix(y, pred, labels=np.arange(K))   # por classe: [[VN, FP], [FN, VP]]
    return pd.DataFrame({'classe': bd.NOMES_CURTOS,
                         'cultura': [bd.CULTURA_PT[bd.separar_classe(c)[0]] for c in bd.CLASSES],
                         'suporte': s, 'VP': mcm[:, 1, 1], 'FP': mcm[:, 0, 1], 'FN': mcm[:, 1, 0],
                         'VN': mcm[:, 0, 0], 'precisão': p, 'sensibilidade': r, 'F1': f,
                         'AUC': auc_por_classe(y, probs)})


def curvas_roc(y, probs):
    K = bd.K
    Y = label_binarize(y, classes=np.arange(K))
    fpr, tpr, aucs = {}, {}, np.full(K, np.nan)
    validas = [c for c in range(K) if 0 < Y[:, c].sum() < len(y)]
    for c in validas:
        fpr[c], tpr[c], _ = roc_curve(Y[:, c], probs[:, c])
        aucs[c] = auc(fpr[c], tpr[c])
    fpr['micro'], tpr['micro'], _ = roc_curve(Y.ravel(), probs.ravel())
    grade = np.unique(np.concatenate([fpr[c] for c in validas]))         # eixo comum de TFP
    tpr['macro'] = np.mean([np.interp(grade, fpr[c], tpr[c]) for c in validas], axis=0)
    fpr['macro'] = grade
    return fpr, tpr, aucs, auc(fpr['micro'], tpr['micro']), auc(fpr['macro'], tpr['macro'])


TIPOS_CONFUSAO = ['mesma cultura: doença → sadia (não detectada)',
                  'mesma cultura: sadia → doença (alarme falso)',
                  'mesma cultura: doença × doença',
                  'entre culturas']

def tipo_confusao(real, predita):
    cult_r, cult_p = bd.separar_classe(real)[0], bd.separar_classe(predita)[0]
    if cult_r != cult_p:
        return TIPOS_CONFUSAO[3]
    if not bd.eh_sadia(real) and bd.eh_sadia(predita):
        return TIPOS_CONFUSAO[0]
    if bd.eh_sadia(real) and not bd.eh_sadia(predita):
        return TIPOS_CONFUSAO[1]
    return TIPOS_CONFUSAO[2]


def teste_mcnemar(PRED, run_a, run_b, conjunto):
    da, db = PRED[(run_a, conjunto)], PRED[(run_b, conjunto)]
    assert np.array_equal(da['y'], db['y']), 'As predições precisam ser das mesmas imagens!'
    ok_a = da['probs'].argmax(1) == da['y']
    ok_b = db['probs'].argmax(1) == db['y']
    tabela = [[int(np.sum(ok_a & ok_b)), int(np.sum(ok_a & ~ok_b))],
              [int(np.sum(~ok_a & ok_b)), int(np.sum(~ok_a & ~ok_b))]]
    b, c = tabela[0][1], tabela[1][0]
    r = mcnemar(tabela, exact=(b + c) < 25, correction=True)
    return {'A': run_a, 'B': run_b, 'A certo, B errado (b)': b, 'A errado, B certo (c)': c,
            'estatística': r.statistic, 'p-valor': r.pvalue,
            'conclusão (α = 5%)': 'diferença significativa' if r.pvalue < 0.05 else 'sem evidência de diferença'}
