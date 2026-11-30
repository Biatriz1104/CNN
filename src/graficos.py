'''Todas as figuras do projeto (salvas em DIR_FIG para o relatório e os slides).'''
import math
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from matplotlib.colors import LogNorm
from PIL import Image
from sklearn.metrics import confusion_matrix

from .config import *
from . import dados as bd
from .metricas import METRICAS, ROTULOS_MET, curvas_roc

# Estilo dos gráficos
sns.set_theme(style='whitegrid', context='notebook')
plt.rcParams['figure.dpi'] = 110
warnings.filterwarnings('ignore', category=UserWarning)


def salvar_figura(fig, nome):
    '''Salva a figura em PNG na pasta de figuras (para o relatório e os slides).'''
    fig.savefig(DIR_FIG / f'{nome}.png', dpi=150, bbox_inches='tight')


# Experimentos com pesos pré-treinados: aparecem tracejados / hachurados / com triângulo
EXPS_PRETREINADOS = {'exp2', 'exp4'}

def rotulo_modelo(exp, rede, quebra=False):
    '''Ex.: ("exp2", "resnet18") -> "ResNet-18 (Exp. 2)".'''
    return f'{NOMES_EXIBICAO[rede]}{chr(10) if quebra else " "}(Exp. {exp.replace("exp", "")})'


# ------------------------------------------------------------------
# 1.4.1 Contagem de imagens por classe
# ------------------------------------------------------------------
def contagem_por_classe(df):
    contagem = (df.classe.value_counts().rename_axis('classe').reset_index(name='n_imagens'))
    contagem['cultura'] = contagem.classe.map(lambda c: bd.CULTURA_PT[bd.separar_classe(c)[0]])
    contagem['rotulo']  = contagem.classe.map(bd.nome_curto)
    contagem.to_csv(DIR_TAB / 'contagem_por_classe.csv', index=False)

    fig, ax = plt.subplots(figsize=(10, 11))
    sns.barplot(data=contagem, y='rotulo', x='n_imagens', hue='cultura', dodge=False, ax=ax, palette='tab20')
    ax.set_xlabel('Número de imagens'); ax.set_ylabel('')
    ax.set_title('PlantVillage (color): imagens por classe')
    ax.legend(title='Cultura', bbox_to_anchor=(1.01, 1), loc='upper left')
    salvar_figura(fig, '01_contagem_por_classe'); plt.show()

    razao = contagem.n_imagens.max() / contagem.n_imagens.min()
    print(f'Maior classe: {contagem.iloc[0].classe} ({contagem.n_imagens.max()} imagens)')
    print(f'Menor classe: {contagem.iloc[-1].classe} ({contagem.n_imagens.min()} imagens)')
    print(f'Razão de desbalanceamento (maior/menor): {razao:.1f}x')


# ------------------------------------------------------------------
# 1.4.2 Mosaico com um exemplo de cada classe
# ------------------------------------------------------------------
def mosaico_classes(df):
    fig, axes = plt.subplots(5, 8, figsize=(18, 12.5))
    for ax, classe in zip(axes.flat, bd.CLASSES):
        exemplo = df[df.classe == classe].sample(1, random_state=SEMENTE_PARTICAO).arquivo.iloc[0]
        ax.imshow(Image.open(DIR_DADOS / exemplo))
        ax.set_title(bd.nome_curto(classe, 20), fontsize=8)
    for ax in axes.flat:
        ax.axis('off')
    fig.suptitle('Um exemplo de cada uma das 38 classes (repare no fundo uniforme do laboratório)', fontsize=13)
    plt.tight_layout(); salvar_figura(fig, '02_mosaico_classes'); plt.show()


# ------------------------------------------------------------------
# 3.3 Visualização do aumento de dados: 1 imagem original e 7 versões aumentadas
# ------------------------------------------------------------------
def desnormalizar(t):
    '''Desfaz a normalização da ImageNet para exibir o tensor como imagem.'''
    m = torch.tensor(MEDIA_IMAGENET).view(3, 1, 1)
    s = torch.tensor(DESVIO_IMAGENET).view(3, 1, 1)
    return (t * s + m).clamp(0, 1).permute(1, 2, 0).numpy()

def aumento_de_dados(df_treino):
    tf_treino_vis, _ = bd.criar_transformacoes(224)
    arq_exemplo = df_treino[df_treino.classe.str.contains('Late_blight')].arquivo.iloc[0]
    img = Image.open(DIR_DADOS / arq_exemplo).convert('RGB')

    fig, axes = plt.subplots(1, 8, figsize=(20, 3))
    axes[0].imshow(img); axes[0].set_title('original')
    for ax in axes[1:]:
        ax.imshow(desnormalizar(tf_treino_vis(img))); ax.set_title('aumentada')
    for ax in axes:
        ax.axis('off')
    fig.suptitle(f'Aumento de dados online: {bd.nome_curto(arq_exemplo.split("/")[0])}')
    salvar_figura(fig, '03_aumento_de_dados'); plt.show()


# ------------------------------------------------------------------
# 9.1 Curvas por execução
# ------------------------------------------------------------------
def plotar_curvas(execucao):
    h = pd.read_csv(DIR_HIST / f'{execucao["run_id"]}.csv')
    melhor = execucao['melhor_epoca']
    ep_sobreajuste = int(h.loc[h.perda_val.idxmin(), 'epoca'])   # mínimo da perda de validação
    houve_sobreajuste = ep_sobreajuste < h.epoca.max()

    fig, ax = plt.subplots(1, 3, figsize=(18, 4.3))
    ax[0].plot(h.epoca, h.perda_treino, 'o-', label='treino')
    ax[0].plot(h.epoca, h.perda_val, 's-', label='validação')
    ax[0].set_title('Perda (entropia cruzada)'); ax[0].set_yscale('log')
    ax[1].plot(h.epoca, h.acc_treino, 'o-', label='treino')
    ax[1].plot(h.epoca, h.acc_val, 's-', label='validação')
    ax[1].set_title('Acurácia')
    ax[2].plot(h.epoca, h.f1_val, 'D-', color='purple', label='F1 macro (validação)')
    ax[2].set_title('F1 macro de validação (critério de decisão)')
    for a in ax:
        a.axvline(melhor, color='green', ls='--', lw=1.5, label=f'melhor época ({melhor})')
        if houve_sobreajuste:
            a.axvline(ep_sobreajuste, color='red', ls=':', lw=1.5,
                      label=f'início do sobreajuste ({ep_sobreajuste})')
        a.set_xlabel('época'); a.legend(fontsize=8)
    fig.suptitle(f'{NOMES_EXIBICAO[execucao["rede"]]}, {execucao["experimento"].upper()}, '
                 f'semente {execucao["semente"]}: melhor F1 val = {execucao["melhor_f1_val"]:.4f}', fontsize=12)
    plt.tight_layout(); salvar_figura(fig, f'curvas_{execucao["run_id"]}'); plt.show()

    # Diagnóstico textual do sobreajuste
    ultima = h.iloc[-1]
    if houve_sobreajuste:
        print(f'  → Perda de validação mínima na época {ep_sobreajuste}; '
              f'depois disso subiu {ultima.perda_val / h.perda_val.min() - 1:+.0%} '
              f'enquanto a de treino variou {ultima.perda_treino / h.loc[h.epoca == ep_sobreajuste, "perda_treino"].iloc[0] - 1:+.0%}.')
    else:
        print('  → A perda de validação ainda caía na última época: sem sinal claro de sobreajuste.')


# ------------------------------------------------------------------
# 9.2 Todas as redes juntas: F1 macro de validação por época
# ------------------------------------------------------------------
def comparacao_curvas(EXECUCOES):
    '''Cor = rede; linha cheia = do zero, tracejada = pré-treinada; uma curva por semente,
    com uma única entrada de legenda por modelo (experimento + rede).'''
    fig, ax = plt.subplots(1, 2, figsize=(16, 5.5))
    na_legenda = set()
    for ex in EXECUCOES:
        h = pd.read_csv(DIR_HIST / f'{ex["run_id"]}.csv')
        chave = (ex['experimento'], ex['rede'])
        kw = dict(color=CORES_REDE[ex['rede']], alpha=0.85, lw=1.4,
                  ls='--' if ex['experimento'] in EXPS_PRETREINADOS else '-',
                  label=rotulo_modelo(*chave) if chave not in na_legenda else None)
        na_legenda.add(chave)
        ax[0].plot(h.epoca, h.f1_val, **kw)
        ax[1].plot(h.epoca, h.perda_val, **kw)
    ax[0].set_title('F1 macro de validação'); ax[1].set_title('Perda de validação'); ax[1].set_yscale('log')
    for a in ax:
        a.set_xlabel('época'); a.legend(fontsize=8, ncol=2)
    fig.suptitle('Todas as execuções (cheia = do zero, tracejada = pré-treinada; uma curva por semente)')
    plt.tight_layout(); salvar_figura(fig, '04_comparacao_curvas'); plt.show()


# ------------------------------------------------------------------
# 9.3 Pré-treino do Exp. 4 no Tiny ImageNet
# ------------------------------------------------------------------
def curvas_pretreino(h, resumo):
    '''Perda e acurácia (treino × validação) do pré-treino; top-1 e top-5 na validação da base de origem.'''
    melhor = resumo['melhor_epoca']
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.3))
    ax[0].plot(h.epoca, h.perda_treino, 'o-', label='treino')
    ax[0].plot(h.epoca, h.perda_val, 's-', label='validação')
    ax[0].set_title('Perda (entropia cruzada)')
    ax[1].plot(h.epoca, h.acc_treino, 'o-', label='acurácia treino')
    ax[1].plot(h.epoca, h.top1_val, 's-', label='top-1 validação')
    ax[1].plot(h.epoca, h.top5_val, 'D-', label='top-5 validação')
    ax[1].set_title('Acurácia')
    for a in ax:
        a.axvline(melhor, color='green', ls='--', lw=1.5, label=f'melhor época ({melhor})')
        a.set_xlabel('época'); a.legend(fontsize=8)
    fig.suptitle(f'Pré-treino da FolhaNet: {resumo["base"]} ({resumo["n_classes"]} classes, '
                 f'{resumo["resolucao"]}×{resumo["resolucao"]}); top-1 val = {resumo["melhor_top1_val"]:.4f}')
    plt.tight_layout(); salvar_figura(fig, '14_pretreino_tiny_imagenet'); plt.show()


# ------------------------------------------------------------------
# 10.7 A2: F1 macro de validação por época, do zero × pré-treinada, uma arquitetura por painel
# ------------------------------------------------------------------
def curvas_transferencia(EXECUCOES, pares):
    '''Mostra se o pré-treinamento muda mais o ponto de partida/velocidade ou o resultado final.'''
    if not pares:
        return
    fig, axes = plt.subplots(1, len(pares), figsize=(5.2 * len(pares), 4.3), squeeze=False)
    estilos = {42: '-', 43: '--', 44: ':'}
    for ax, (e_zero, e_pre, rede) in zip(axes[0], pares):
        for exp, cor, rotulo in ((e_zero, '#7f7f7f', 'do zero'), (e_pre, CORES_REDE[rede], 'pré-treinada')):
            for ex in EXECUCOES:
                if ex['experimento'] == exp and ex['rede'] == rede:
                    h = pd.read_csv(DIR_HIST / f'{ex["run_id"]}.csv')
                    ax.plot(h.epoca, h.f1_val, color=cor, ls=estilos.get(ex['semente'], '-'),
                            label=f'{rotulo} ({exp}) s{ex["semente"]}')
                    ax.plot(ex['melhor_epoca'], ex['melhor_f1_val'], 'o', color=cor, ms=6)
        ax.set_title(f'{NOMES_EXIBICAO[rede]}: {e_zero} × {e_pre}')
        ax.set_xlabel('época'); ax.set_ylabel('F1 macro (validação)'); ax.legend(fontsize=7)
    fig.suptitle('A2: valor da transferência (pontos = melhor época de cada execução)')
    plt.tight_layout(); salvar_figura(fig, '05b_transferencia_curvas'); plt.show()


# ------------------------------------------------------------------
# 10.5 Gráfico de barras: métricas por rede (média ± dp entre sementes)
# ------------------------------------------------------------------
def metricas_por_rede(tab_exec, ordem, CONJ, melhor):
    '''Uma barra por MODELO (experimento + rede), média ± dp entre sementes.
    ordem: lista de (experimento, rede); melhor: (experimento, rede) de maior F1 macro de validação.'''
    fig, axes = plt.subplots(1, len(METRICAS), figsize=(len(METRICAS) * (1.4 + 0.55 * len(ordem)), 5.5))
    dados = tab_exec[tab_exec.conjunto == CONJ]
    indice = pd.MultiIndex.from_tuples(ordem, names=['experimento', 'rede'])
    rotulos = [rotulo_modelo(e, r, quebra=True) for e, r in ordem]
    for ax, m in zip(axes, METRICAS):
        estat = dados.groupby(['experimento', 'rede'])[m].agg(['mean', 'std']).reindex(indice).fillna(0)
        barras = ax.bar(range(len(ordem)), estat['mean'], yerr=estat['std'], capsize=4,
                        color=[CORES_REDE[r] for _, r in ordem],
                        edgecolor=['black' if k == melhor else 'white' for k in ordem], linewidth=2)
        for b, (e, _) in zip(barras, ordem):
            if e in EXPS_PRETREINADOS:
                b.set_hatch('//')
        for b, v in zip(barras, estat['mean']):
            ax.text(b.get_x() + b.get_width() / 2, v, f'{v:.4f}', ha='center', va='bottom', fontsize=7, rotation=90)
        lo = max(0, estat['mean'].min() - 3 * max(estat['std'].max(), 0.005))
        ax.set_ylim(lo, 1.0); ax.set_title(ROTULOS_MET[m])
        ax.set_xticks(range(len(ordem))); ax.set_xticklabels(rotulos, rotation=90, fontsize=8)
    fig.suptitle(f'Métricas por modelo no conjunto de {CONJ} (hachurado = pré-treinado; '
                 f'contorno preto = melhor modelo pela validação)')
    plt.tight_layout(); salvar_figura(fig, '05_metricas_por_rede'); plt.show()


# ------------------------------------------------------------------
# 11.2 Gráfico F1 macro × tempo de predição (tamanho do ponto ∝ nº de parâmetros)
# ------------------------------------------------------------------
def f1_vs_tempo(tab_custo, CONJ):
    cols_tempo = [c for c in tab_custo.columns if c.startswith('predição')]
    if not cols_tempo:
        # no notebook era raise SystemExit; num script isso encerraria o pipeline inteiro
        print('Sem medições de tempo (sem GPU e MEDIR_CPU=False): gráfico não gerado.')
        return
    fig, axes = plt.subplots(1, len(cols_tempo), figsize=(8 * len(cols_tempo), 5.5), squeeze=False)
    for ax, col in zip(axes[0], cols_tempo):
        for _, r in tab_custo.iterrows():
            pre = r.experimento in EXPS_PRETREINADOS
            ax.scatter(r[col], r[f'F1 macro ({CONJ})'], s=60 + 8 * r['parâmetros (M)'], color=CORES_REDE[r.rede],
                       marker='^' if pre else 'o', alpha=0.75, edgecolor='black')
            ax.annotate(f"{rotulo_modelo(r.experimento, r.rede)}\n{r['parâmetros (M)']:.1f} M par.",
                        (r[col], r[f'F1 macro ({CONJ})']), textcoords='offset points', xytext=(10, -5), fontsize=8)
        # legenda só do formato do marcador (a cor e o rótulo já dizem a rede)
        ax.scatter([], [], marker='o', color='gray', edgecolor='black', label='do zero (Exp. 1 e 3)')
        ax.scatter([], [], marker='^', color='gray', edgecolor='black', label='pré-treinada (Exp. 2 e 4)')
        ax.legend(fontsize=8, loc='lower right')
        ax.set_xscale('log'); ax.set_xlabel(f'{col} (escala log)'); ax.set_ylabel(f'F1 macro ({CONJ})')
        ax.set_title('Desempenho × custo de predição: o canto superior esquerdo é o ideal')
    plt.tight_layout(); salvar_figura(fig, '06_f1_vs_tempo_predicao'); plt.show()


# ------------------------------------------------------------------
# 12.2 Curvas ROC: micro, macro e as 5 classes de menor AUC
# ------------------------------------------------------------------
def plotar_roc(execucao, PRED, conjunto):
    d = PRED[(execucao['run_id'], conjunto)]
    fpr, tpr, aucs, auc_micro, auc_macro = curvas_roc(d['y'], d['probs'])
    piores = [c for c in np.argsort(np.nan_to_num(aucs, nan=2.0))[:5]]
    clip = lambda v: np.clip(v, 1e-5, 1)       # o eixo log não aceita TFP = 0
    fig, ax = plt.subplots(1, 3, figsize=(19, 5.5))
    # (a) escala linear: tudo parece "perfeito"
    ax[0].plot(fpr['micro'], tpr['micro'], lw=2, label=f'micro (AUC = {auc_micro:.5f})')
    ax[0].plot(fpr['macro'], tpr['macro'], lw=2, ls='--', label=f'macro (AUC = {auc_macro:.5f})')
    ax[0].set_title('ROC micro e macro (escala linear)')
    # (b) TFP em escala log: revela as diferenças na região de interesse (poucos falsos positivos)
    ax[1].plot(clip(fpr['micro']), tpr['micro'], lw=2, label='micro')
    ax[1].plot(clip(fpr['macro']), tpr['macro'], lw=2, ls='--', label='macro')
    ax[1].set_xscale('log'); ax[1].set_title('ROC micro e macro (TFP em escala log)')
    # (c) as 5 classes de menor AUC
    for c in piores:
        ax[2].plot(clip(fpr[c]), tpr[c], lw=1.8, label=f'{bd.NOMES_CURTOS[c]} (AUC = {aucs[c]:.4f})')
    ax[2].set_xscale('log'); ax[2].set_title('5 classes de menor AUC (TFP em escala log)')
    for a in ax:
        a.plot([1e-5, 1], [1e-5, 1], 'k:', lw=0.8)
        a.set_xlabel('Taxa de falsos positivos (TFP)'); a.set_ylabel('Taxa de verdadeiros positivos (sensibilidade)')
        a.legend(fontsize=8, loc='lower right')
    fig.suptitle(f'ROC: {NOMES_EXIBICAO[execucao["rede"]]} ({execucao["experimento"]}, s{execucao["semente"]}), {conjunto}')
    plt.tight_layout(); salvar_figura(fig, f'07_roc_{execucao["run_id"]}_{conjunto}'); plt.show()


# ------------------------------------------------------------------
# 13.1 Visão geral: matriz de confusão normalizada de cada rede (semente principal)
# ------------------------------------------------------------------
def matrizes_por_rede(EXECUCOES, PRED, tab_exec, MELHOR_RUN, CONJ):
    K = bd.K
    execs_principais = [ex for ex in EXECUCOES if ex['semente'] == SEMENTE_PRINCIPAL]
    n = len(execs_principais)
    if n == 0:
        return
    ncols = min(4, n)                                  # grade de até 4 colunas (8 modelos -> 2 × 4)
    nrows = math.ceil(n / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(5.2 * ncols, 5.6 * nrows), squeeze=False)
    for ax in axes.flat[n:]:
        ax.axis('off')
    for ax, ex in zip(axes.flat, execs_principais):
        d = PRED[(ex['run_id'], CONJ)]
        cm = confusion_matrix(d['y'], d['probs'].argmax(1), labels=np.arange(K), normalize='true')
        # escala log nas cores: deixa visíveis os erros pequenos fora da diagonal
        sns.heatmap(np.clip(cm, 1e-3, 1), ax=ax, cmap='magma_r', cbar=False, square=True,
                    norm=LogNorm(1e-3, 1), xticklabels=False, yticklabels=False)
        f1 = tab_exec[(tab_exec.run_id == ex['run_id']) & (tab_exec.conjunto == CONJ)].f1_macro.iloc[0]
        ax.set_title(f'{rotulo_modelo(ex["experimento"], ex["rede"])}\nF1 macro = {f1:.4f}'
                     + ('  ★' if ex['run_id'] == MELHOR_RUN else ''))
        ax.set_xlabel('predita'); ax.set_ylabel('real')
    fig.suptitle(f'Matrizes de confusão normalizadas por linha ({CONJ}; cor em escala log)')
    plt.tight_layout(); salvar_figura(fig, '08_matrizes_confusao_por_rede'); plt.show()


# ------------------------------------------------------------------
# 13.2 Matriz de confusão detalhada do MODELO FINAL
# ------------------------------------------------------------------
def matriz_modelo_final(cm_norm, MELHOR, CONJ):
    K, CLASSES, NOMES_CURTOS = bd.K, bd.CLASSES, bd.NOMES_CURTOS
    fig, ax = plt.subplots(figsize=(20, 17))
    anot = np.where(cm_norm >= 0.005, np.vectorize(lambda v: f'{v:.2f}'.lstrip('0') if v < 1 else '1')(cm_norm), '')
    sns.heatmap(cm_norm, annot=anot, fmt='', annot_kws={'fontsize': 6.5}, cmap='Blues', vmin=0, vmax=1,
                xticklabels=NOMES_CURTOS, yticklabels=NOMES_CURTOS, linewidths=0.3, linecolor='#eee',
                cbar_kws={'label': 'fração da classe real', 'shrink': 0.6}, ax=ax)
    # Linhas separando as culturas: confusões fora dos blocos = erro de cultura
    culturas_ord = [bd.separar_classe(c)[0] for c in CLASSES]
    for i in range(1, K):
        if culturas_ord[i] != culturas_ord[i - 1]:
            ax.axhline(i, color='red', lw=0.8); ax.axvline(i, color='red', lw=0.8)
    ax.set_xlabel('Classe predita'); ax.set_ylabel('Classe real')
    ax.set_title(f'Matriz de confusão normalizada por linha: {NOMES_EXIBICAO[MELHOR["rede"]]} ({CONJ}); '
                 f'blocos vermelhos = culturas')
    plt.xticks(rotation=90, fontsize=8); plt.yticks(fontsize=8)
    plt.tight_layout(); salvar_figura(fig, '09_matriz_confusao_modelo_final'); plt.show()


# ------------------------------------------------------------------
# 13.3 Distribuição de TODOS os erros por tipo
# ------------------------------------------------------------------
def tipos_de_erro(resumo_tipos):
    fig, ax = plt.subplots(figsize=(9, 3.4))
    resumo_tipos.plot.barh(ax=ax, color=['#c44e52', '#dd8452', '#4c72b0', '#8172b3'][:len(resumo_tipos)])
    for i, v in enumerate(resumo_tipos):
        ax.text(v, i, f' {v} ({v / max(1, resumo_tipos.sum()):.0%})', va='center')
    ax.set_xlabel('nº de erros'); ax.set_title('Tipos de erro do modelo final')
    plt.tight_layout(); salvar_figura(fig, '10_tipos_de_erro'); plt.show()


# ------------------------------------------------------------------
# 14.1 VP, FN e FP por classe (modelo final)
# ------------------------------------------------------------------
def vp_fn_fp_por_classe(tab_final, MELHOR, CONJ):
    fig, ax = plt.subplots(figsize=(14, 10))
    base = tab_final.set_index('classe')[['VP', 'FN', 'FP']].sort_values('VP')
    base.plot.barh(stacked=False, ax=ax, color=['#55a868', '#c44e52', '#dd8452'], width=0.8, logx=True)
    ax.set_xlabel('contagem (escala log)')
    ax.set_title(f'VP, FN e FP por classe: {NOMES_EXIBICAO[MELHOR["rede"]]} ({CONJ}). '
                 'O VN, da ordem de milhares, fica na tabela acima.')
    plt.tight_layout(); salvar_figura(fig, '11_vp_fn_fp_por_classe'); plt.show()


# ------------------------------------------------------------------
# 14.2 Galeria de exemplos VP / FP / FN / VN
# ------------------------------------------------------------------
def mostrar_vp_fp_fn_vn(c, y, probs, arquivos, n=5, titulo='', semente=SEMENTE_PRINCIPAL):
    '''Mostra até n exemplos de cada célula da matriz um-contra-todos da classe c.'''
    NOMES_CURTOS, CLASSES = bd.NOMES_CURTOS, bd.CLASSES
    pred = probs.argmax(1)
    pc = probs[:, c]                                   # probabilidade atribuída à classe c
    rng = np.random.default_rng(semente)
    idx_vp = np.where((y == c) & (pred == c))[0]
    idx_fp = np.where((y != c) & (pred == c))[0]
    idx_fn = np.where((y == c) & (pred != c))[0]
    idx_vn = np.where((y != c) & (pred != c))[0]
    grupos = [
        ('VP', len(idx_vp), rng.permutation(idx_vp)[:n], '#2ca02c'),           # aleatórios
        ('FP', len(idx_fp), idx_fp[np.argsort(-pc[idx_fp])][:n], '#ff7f0e'),   # mais confiantes
        ('FN', len(idx_fn), idx_fn[np.argsort(pc[idx_fn])][:n], '#d62728'),    # menos confiantes
        ('VN', len(idx_vn), idx_vn[np.argsort(-pc[idx_vn])][:n], '#1f77b4'),   # negativos difíceis
    ]
    fig, axes = plt.subplots(4, n, figsize=(3.1 * n, 14))
    for linha, (sigla, total, idxs, cor) in enumerate(grupos):
        for col in range(n):
            ax = axes[linha, col]
            ax.set_xticks([]); ax.set_yticks([])
            if col < len(idxs):
                i = idxs[col]
                ax.imshow(Image.open(DIR_DADOS / arquivos[i]))
                ax.set_title(f'real: {NOMES_CURTOS[y[i]]}\npred: {NOMES_CURTOS[pred[i]]}\np(c) = {pc[i]:.3f}',
                             fontsize=7.5)
                for s in ax.spines.values():
                    s.set_edgecolor(cor); s.set_linewidth(4)
            else:
                ax.text(0.5, 0.5, 'sem exemplos', ha='center', va='center', color='gray')
                for s in ax.spines.values():
                    s.set_visible(False)
            if col == 0:
                ax.set_ylabel(f'{sigla}\n(total = {total})', fontsize=13, color=cor, fontweight='bold')
    fig.suptitle(f'Classe positiva c = {NOMES_CURTOS[c]} ({CLASSES[c]})\n{titulo}', fontsize=13)
    plt.tight_layout(rect=[0, 0, 1, 0.955])   # reserva espaço para o título geral
    return fig


# ------------------------------------------------------------------
# 15.1 F1 por classe: culturas de classe única × culturas com várias condições
# ------------------------------------------------------------------
def especie_vs_sintoma(dados_plot):
    fig, ax = plt.subplots(figsize=(11, 4.5))
    sns.stripplot(data=pd.concat(dados_plot), x='F1', y='rede', hue='grupo', dodge=True, size=7, alpha=0.8, ax=ax)
    ax.set_title('F1 por classe: culturas de classe única × culturas com várias condições')
    ax.legend(loc='lower left', fontsize=9)
    plt.tight_layout(); salvar_figura(fig, '13_especie_vs_sintoma'); plt.show()
