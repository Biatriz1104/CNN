'''Pré-treino da equipe (Exp. 4): FolhaNet treinada do zero no Tiny ImageNet.

Tiny ImageNet: 200 classes da ImageNet, 500 imagens de treino e 50 de validação por classe,
todas em 64×64. O conjunto de teste oficial não tem rótulos, então usamos a validação oficial
para acompanhar o pré-treino. Não há sobreposição com o PlantVillage.

O pré-treino é feito UMA vez (semente principal). As sementes do Exp. 4 variam só o ajuste fino,
como no Exp. 2, em que todas as sementes partem dos mesmos pesos da ImageNet-1k.'''
import json
import math
import time
import urllib.request
import zipfile

import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms as T
from tqdm.auto import tqdm

from .config import *
from .modelos import config_folhanet, criar_modelo
from .treino import salvar_atomico, treinar_uma_epoca
from .utils import definir_sementes, semear_worker

RUN_ID = f'pretreino_tiny_folhanet_s{SEMENTE_PRINCIPAL}'


# ------------------------------------------------------------------
# Download (só na primeira vez; ~240 MB)
# ------------------------------------------------------------------
def baixar_tiny():
    if (DIR_TINY / 'wnids.txt').exists():
        print('Tiny ImageNet já disponível em', DIR_TINY)
        return
    DIR_TINY.parent.mkdir(parents=True, exist_ok=True)
    arq_zip = DIR_TINY.parent / 'tiny-imagenet-200.zip'
    if not arq_zip.exists():
        barra = tqdm(unit='B', unit_scale=True, desc='Baixando Tiny ImageNet')
        def progresso(blocos, tam_bloco, total):
            barra.total = total
            barra.update(blocos * tam_bloco - barra.n)
        tmp = arq_zip.with_suffix('.tmp')
        urllib.request.urlretrieve(URL_TINY, tmp, reporthook=progresso)
        barra.close()
        tmp.replace(arq_zip)                        # só vira .zip quando o download termina
    print('Extraindo', arq_zip.name, '...')
    with zipfile.ZipFile(arq_zip) as z:
        z.extractall(DIR_TINY.parent)               # o zip já contém a pasta tiny-imagenet-200/
    arq_zip.unlink()


# ------------------------------------------------------------------
# Listagem das imagens
# ------------------------------------------------------------------
def listar_tiny():
    '''Devolve (df_treino, df_val, classes) com colunas arquivo (caminho completo) e rotulo.'''
    classes = sorted((DIR_TINY / 'wnids.txt').read_text().split())
    idx = {c: i for i, c in enumerate(classes)}

    treino = [{'arquivo': str(arq), 'rotulo': idx[c]}
              for c in classes for arq in sorted((DIR_TINY / 'train' / c / 'images').glob('*.JPEG'))]
    # val_annotations.txt: arquivo \t classe \t caixa (x0 y0 x1 y1); a caixa não é usada
    anot = pd.read_csv(DIR_TINY / 'val' / 'val_annotations.txt', sep='\t', header=None,
                       usecols=[0, 1], names=['arq', 'classe'])
    val = [{'arquivo': str(DIR_TINY / 'val' / 'images' / a), 'rotulo': idx[c]}
           for a, c in zip(anot.arq, anot.classe)]
    df_tr, df_val = pd.DataFrame(treino), pd.DataFrame(val)

    if MODO_RAPIDO:
        reduzir = lambda d: (d.groupby('rotulo', group_keys=False)
                             .sample(frac=0.10, random_state=0).reset_index(drop=True))
        df_tr, df_val = reduzir(df_tr), reduzir(df_val)
    print(f'Tiny ImageNet: {len(df_tr):,} imagens de treino e {len(df_val):,} de validação '
          f'em {len(classes)} classes')
    return df_tr, df_val, classes


class TinyDataset(Dataset):
    def __init__(self, dados, transformacao):
        self.caminhos = dados.arquivo.tolist()
        self.rotulos = dados.rotulo.to_numpy()
        self.transformacao = transformacao

    def __len__(self):
        return len(self.caminhos)

    def __getitem__(self, i):
        imagem = Image.open(self.caminhos[i]).convert('RGB')   # algumas imagens são em tons de cinza
        return self.transformacao(imagem), int(self.rotulos[i])


def criar_loaders_tiny(df_tr, df_val, semente):
    normalizar = T.Normalize(MEDIA_IMAGENET, DESVIO_IMAGENET)  # mesma normalização do protocolo
    tf_treino = T.Compose([
        T.RandomCrop(TAM_PRETREINO, padding=4, padding_mode='reflect'),
        T.RandomHorizontalFlip(),
        T.ToTensor(),
        normalizar,
    ])
    tf_val = T.Compose([T.ToTensor(), normalizar])            # já está em 64×64
    gerador = torch.Generator()
    gerador.manual_seed(semente)
    loader_tr = DataLoader(TinyDataset(df_tr, tf_treino), batch_size=TAM_LOTE_PRETREINO, shuffle=True,
                           num_workers=N_WORKERS, pin_memory=True, drop_last=True,
                           worker_init_fn=semear_worker, generator=gerador)
    loader_val = DataLoader(TinyDataset(df_val, tf_val), batch_size=TAM_LOTE_PRETREINO * 2,
                            shuffle=False, num_workers=N_WORKERS, pin_memory=True)
    return loader_tr, loader_val, gerador


@torch.no_grad()
def avaliar_tiny(modelo, loader, criterio):
    '''Perda, acurácia top-1 e top-5 na validação do Tiny ImageNet.'''
    modelo.eval()
    soma_perda, top1, top5, n = 0.0, 0, 0, 0
    for x, y in tqdm(loader, desc='  avaliação', leave=False):
        x = x.to(DEVICE, non_blocking=True, memory_format=torch.channels_last)
        y = y.to(DEVICE, non_blocking=True)
        with torch.autocast(device_type=DEVICE.type, dtype=torch.float16, enabled=USAR_AMP):
            logits = modelo(x)
        logits = logits.float()
        soma_perda += criterio(logits, y).item() * y.size(0)
        melhores5 = logits.topk(min(5, logits.size(1)), dim=1).indices
        top1 += (melhores5[:, 0] == y).sum().item()
        top5 += (melhores5 == y[:, None]).any(1).sum().item()
        n += y.size(0)
    return {'perda': soma_perda / n, 'top1': top1 / n, 'top5': top5 / n}


# ------------------------------------------------------------------
# Pré-treino com checkpoints e retomada (mesmo esquema do treinar_modelo)
# ------------------------------------------------------------------
def pretreinar_folhanet():
    '''Pré-treina a FolhaNet no Tiny ImageNet e devolve o caminho dos pesos da MELHOR época
    (maior top-1 de validação). Se já terminou, só devolve o caminho; se caiu, retoma.'''
    dir_run = DIR_CKPT / RUN_ID
    dir_run.mkdir(parents=True, exist_ok=True)
    arq_fim, arq_ultimo, arq_melhor = dir_run / 'concluido.json', dir_run / 'ultimo.pt', dir_run / 'melhor.pt'
    if arq_fim.exists():
        print(f'✔ {RUN_ID} já concluído.')
        return arq_melhor

    baixar_tiny()
    df_tr, df_val, classes = listar_tiny()
    semente = SEMENTE_PRINCIPAL
    print(f'\n{"=" * 70}\n▶ {RUN_ID} | FolhaNet | entrada {TAM_PRETREINO} | '
          f'{len(classes)} classes | LR {LR_PRETREINO}\n{"=" * 70}')
    definir_sementes(semente)
    loader_tr, loader_val, gerador = criar_loaders_tiny(df_tr, df_val, semente)

    modelo = criar_modelo('folhanet', n_classes=len(classes)).to(DEVICE, memory_format=torch.channels_last)
    criterio = nn.CrossEntropyLoss()
    otimizador = torch.optim.SGD(modelo.parameters(), lr=LR_PRETREINO, momentum=MOMENTO,
                                 nesterov=True, weight_decay=DECAIMENTO_PESOS)
    passos_totais = EPOCAS_PRETREINO * len(loader_tr)
    passos_aquec = max(1, min(AQUECIMENTO_PRETREINO * len(loader_tr), passos_totais - 1))
    def fator_lr(passo):
        if passo < passos_aquec:
            return (passo + 1) / passos_aquec
        progresso = (passo - passos_aquec) / max(1, passos_totais - passos_aquec)
        return 0.5 * (1 + math.cos(math.pi * min(1.0, progresso)))
    escalonador = torch.optim.lr_scheduler.LambdaLR(otimizador, fator_lr)
    scaler = torch.amp.GradScaler(DEVICE.type, enabled=USAR_AMP)

    estado = {'epoca': 0, 'historico': [], 'melhor_top1': -1.0, 'melhor_epoca': 0}
    if arq_ultimo.exists():
        ck = torch.load(arq_ultimo, map_location=DEVICE, weights_only=False)
        modelo.load_state_dict(ck['modelo']); otimizador.load_state_dict(ck['otimizador'])
        escalonador.load_state_dict(ck['escalonador']); scaler.load_state_dict(ck['scaler'])
        estado = ck['estado']
        print(f'↻ Retomando da época {estado["epoca"]} (melhor top-1 até agora: {estado["melhor_top1"]:.4f})')

    for epoca in range(estado['epoca'] + 1, EPOCAS_PRETREINO + 1):
        gerador.manual_seed(semente * 1000 + epoca)
        torch.manual_seed(semente * 1000 + epoca)
        t0 = time.time()
        perda_tr, acc_tr = treinar_uma_epoca(modelo, loader_tr, otimizador, escalonador, scaler, criterio)
        t_treino = time.time() - t0
        t0 = time.time()
        val = avaliar_tiny(modelo, loader_val, criterio)
        t_val = time.time() - t0

        estado['historico'].append({'epoca': epoca, 'lr': otimizador.param_groups[0]['lr'],
                                    'perda_treino': perda_tr, 'acc_treino': acc_tr,
                                    'perda_val': val['perda'], 'top1_val': val['top1'],
                                    'top5_val': val['top5'], 'tempo_treino_s': t_treino,
                                    'tempo_val_s': t_val})
        melhorou = val['top1'] > estado['melhor_top1']
        if melhorou:
            estado.update(melhor_top1=val['top1'], melhor_epoca=epoca)
            salvar_atomico(modelo.state_dict(), arq_melhor)
        estado['epoca'] = epoca
        salvar_atomico({'modelo': modelo.state_dict(), 'otimizador': otimizador.state_dict(),
                        'escalonador': escalonador.state_dict(), 'scaler': scaler.state_dict(),
                        'estado': estado}, arq_ultimo)
        pd.DataFrame(estado['historico']).to_csv(DIR_HIST / f'{RUN_ID}.csv', index=False)
        print(f'época {epoca:2d}/{EPOCAS_PRETREINO} | perda tr {perda_tr:.4f} val {val["perda"]:.4f} | '
              f'acc tr {acc_tr:.4f} | top-1 val {val["top1"]:.4f} top-5 {val["top5"]:.4f}'
              f'{" ★" if melhorou else ""} | {t_treino:.0f}s')

    hist = pd.DataFrame(estado['historico'])
    resumo = {'run_id': RUN_ID, 'base': 'Tiny ImageNet', 'n_classes': len(classes),
              'config_folhanet': config_folhanet(),
              'resolucao': TAM_PRETREINO, 'lr': LR_PRETREINO, 'epocas': int(estado['epoca']),
              'melhor_epoca': estado['melhor_epoca'], 'melhor_top1_val': estado['melhor_top1'],
              'top5_val_na_melhor': float(hist.loc[hist.epoca == estado['melhor_epoca'], 'top5_val'].iloc[0]),
              'tempo_medio_epoca_s': float(hist.tempo_treino_s.mean()),
              'tempo_total_min': float((hist.tempo_treino_s + hist.tempo_val_s).sum() / 60),
              'gpu': torch.cuda.get_device_name(0) if DEVICE.type == 'cuda' else 'cpu'}
    arq_fim.write_text(json.dumps(resumo, indent=2))
    print(f'✔ {RUN_ID}: melhor top-1 val = {resumo["melhor_top1_val"]:.4f} na época {resumo["melhor_epoca"]}')
    del modelo, otimizador
    if DEVICE.type == 'cuda':
        torch.cuda.empty_cache()
    return arq_melhor
