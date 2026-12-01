'''Demonstração ao vivo: o modelo final classifica uma imagem nova.

Uso (a partir da raiz do projeto):
    python main.py prever foto.jpg                       # modelo final (maior F1 macro de validação)
    python main.py prever foto1.jpg foto2.png pasta/     # várias imagens ou uma pasta inteira
    python main.py prever foto.jpg --modelo exp3_folhanet_s42   # escolhe a execução
    python main.py prever foto.jpg --mostrar             # abre a figura numa janela (para a apresentação)

Não precisa da base de dados: os nomes das 38 classes vêm do particao.csv, e o modelo,
do melhor.pt da execução escolhida.'''
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torchvision import transforms as T

from .config import *
from . import dados as bd
from .modelos import criar_modelo

EXTENSOES = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}


# ------------------------------------------------------------------
# Classes: as mesmas 38, na mesma ordem do treino
# ------------------------------------------------------------------
def carregar_classes():
    '''Mesma ordem do treino (bd.carregar_base usa sorted das classes), sem varrer a base.'''
    arq = DIR_SAIDA / 'particao.csv'
    if not arq.exists():
        raise SystemExit(f'Não encontrei {arq}. Copie o particao.csv para a pasta de resultados.')
    classes = sorted(pd.read_csv(arq, usecols=['classe']).classe.unique())
    assert len(classes) == 38, f'Esperávamos 38 classes, encontramos {len(classes)}'
    return classes


# ------------------------------------------------------------------
# Qual modelo usar
# ------------------------------------------------------------------
def execucoes_disponiveis():
    '''Execuções dos experimentos que têm melhor.pt e concluido.json nesta máquina.'''
    disp = []
    for exp, redes in EXPERIMENTOS.items():
        for rede, sementes in redes.items():
            for s in sementes:
                d = DIR_CKPT / f'{exp}_{rede}_s{s}'
                if (d / 'melhor.pt').exists() and (d / 'concluido.json').exists():
                    disp.append(json.loads((d / 'concluido.json').read_text()))
    return disp

def escolher_modelo(run_id=None):
    '''Sem run_id: o MODELO FINAL do protocolo = maior F1 macro de VALIDAÇÃO.
    Usa a tabela da análise (A1) se ela existir; senão, a F1 de validação gravada no treino.'''
    disp = {ex['run_id']: ex for ex in execucoes_disponiveis()}
    if not disp:
        raise SystemExit(f'Nenhum melhor.pt encontrado em {DIR_CKPT}. '
                         'Copie as pastas de checkpoint (melhor.pt + concluido.json) para lá.')
    if run_id:
        if run_id not in disp:
            raise SystemExit(f'Execução "{run_id}" sem melhor.pt/concluido.json. Disponíveis: {sorted(disp)}')
        return disp[run_id], 'escolhida pelo usuário (--modelo)'

    arq_a1 = DIR_TAB / 'A1_metricas_por_execucao.csv'
    if arq_a1.exists():
        a1 = pd.read_csv(arq_a1)
        a1 = a1[(a1.conjunto == 'val') & (a1.run_id.isin(disp))]
        if len(a1):
            melhor = a1.loc[a1.f1_macro.idxmax()]
            return disp[melhor.run_id], f'maior F1 macro de validação na análise ({melhor.f1_macro:.4f})'
    melhor = max(disp.values(), key=lambda ex: ex['melhor_f1_val'])
    return melhor, f'maior F1 macro de validação no treino ({melhor["melhor_f1_val"]:.4f})'


# ------------------------------------------------------------------
# Pré-processamento: o MESMO da avaliação, com um recorte central antes
# ------------------------------------------------------------------
def transformacao(tam):
    '''As imagens da base são quadradas (256×256) e a avaliação só redimensiona. Uma foto de
    celular costuma ser retangular: recortamos o quadrado central antes, para não achatar a folha.
    Em imagens quadradas o recorte não muda nada, e o resultado é idêntico ao da avaliação.'''
    return T.Compose([
        T.Lambda(lambda im: T.functional.center_crop(im, min(im.size))),
        T.Resize((tam, tam), antialias=True),
        T.ToTensor(),
        T.Normalize(MEDIA_IMAGENET, DESVIO_IMAGENET),
    ])

def listar_imagens(caminhos):
    arquivos = []
    for c in map(Path, caminhos):
        if c.is_dir():
            arquivos += sorted(p for p in c.iterdir() if p.suffix.lower() in EXTENSOES)
        elif c.exists():
            arquivos.append(c)
        else:
            print(f'⚠ não encontrado: {c}')
    return arquivos


# ------------------------------------------------------------------
# Figura para a apresentação: a foto e as probabilidades do top-k
# ------------------------------------------------------------------
def salvar_figura(imagem, top, nomes, titulo, destino, mostrar):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.6), gridspec_kw={'width_ratios': [1, 1.5]})
    ax[0].imshow(imagem); ax[0].axis('off'); ax[0].set_title('Imagem de entrada')
    probs = [p for _, p in top][::-1]
    rotulos = [nomes[i] for i, _ in top][::-1]
    cores = ['#bbbbbb'] * (len(top) - 1) + ['#2ca02c']
    ax[1].barh(rotulos, probs, color=cores)
    for y, p in enumerate(probs):
        ax[1].text(min(p, 0.98), y, f' {p:.1%}', va='center', ha='left' if p < 0.8 else 'right',
                   color='black' if p < 0.8 else 'white', fontweight='bold')
    ax[1].set_xlim(0, 1); ax[1].set_xlabel('probabilidade (softmax)')
    ax[1].set_title(f'Top-{len(top)} classes')
    fig.suptitle(titulo, fontsize=11)
    plt.tight_layout()
    destino.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(destino, dpi=150, bbox_inches='tight')
    if mostrar:
        plt.show()
    plt.close(fig)


# ------------------------------------------------------------------
# Comando principal
# ------------------------------------------------------------------
def rodar(caminhos, run_id=None, top_k=5, mostrar=False):
    if mostrar:
        import matplotlib.pyplot as plt
        try:
            plt.switch_backend('TkAgg')      # o main.py usa 'Agg' (sem janela); aqui queremos ver a figura
        except Exception:
            print('⚠ não foi possível abrir janela; a figura será só salva.')

    classes = carregar_classes()
    nomes = [bd.nome_curto(c, n=40) for c in classes]
    imagens = listar_imagens(caminhos)
    if not imagens:
        raise SystemExit('Nenhuma imagem para classificar. Ex.: python main.py prever foto.jpg')

    ex, motivo = escolher_modelo(run_id)
    rede, tam = ex['rede'], TAMANHO_ENTRADA[ex['rede']]
    modelo = criar_modelo(rede, n_classes=len(classes))
    estado = torch.load(DIR_CKPT / ex['run_id'] / 'melhor.pt', map_location='cpu', weights_only=True)
    modelo.load_state_dict(estado)
    modelo.to(DEVICE).eval()
    tf = transformacao(tam)

    print(f'\nModelo: {NOMES_EXIBICAO[rede]} | {ex["experimento"].upper()} | semente {ex["semente"]} '
          f'| melhor época {ex["melhor_epoca"]} | {motivo}')
    print(f'Entrada {tam}×{tam} | dispositivo {DEVICE}\n')

    pasta_fig = DIR_FIG / 'demo'
    for arq in imagens:
        imagem = Image.open(arq).convert('RGB')
        with torch.no_grad():
            probs = torch.softmax(modelo(tf(imagem).unsqueeze(0).to(DEVICE)).float(), dim=1)[0].cpu().numpy()
        ordem = np.argsort(-probs)[:top_k]
        top = [(int(i), float(probs[i])) for i in ordem]

        # Se a imagem estiver numa pasta com o nome de uma classe (ex.: a própria base), mostra a real
        real = arq.parent.name if arq.parent.name in classes else None
        print(f'📷 {arq.name}' + (f'   (classe real: {bd.nome_curto(real, n=40)})' if real else ''))
        for pos, (i, p) in enumerate(top, 1):
            marca = '  ✔' if real and classes[i] == real else ''
            print(f'   {pos}. {nomes[i]:45s} {p:7.2%}{marca}')
        c_top = classes[top[0][0]]
        diag = 'folha SADIA' if bd.eh_sadia(c_top) else 'DOENÇA detectada'
        print(f'   → {diag}: {nomes[top[0][0]]} (confiança {top[0][1]:.1%})')
        if top[0][1] < 0.5:
            print('   ⚠ confiança baixa: a imagem pode estar fora do que o modelo conhece '
                  '(outra cultura, foto de campo, fundo diferente).')
        print()

        titulo = (f'{NOMES_EXIBICAO[rede]} ({ex["experimento"].upper()}, s{ex["semente"]}): '
                  f'{nomes[top[0][0]]} ({top[0][1]:.1%})'
                  + (f'  |  classe real: {bd.nome_curto(real, n=40)}' if real else ''))
        salvar_figura(imagem, top, nomes, titulo, pasta_fig / f'demo_{arq.stem}.png', mostrar)
    print(f'Figuras salvas em: {pasta_fig}')
