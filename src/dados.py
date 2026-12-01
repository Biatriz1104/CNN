'''Base de dados: download, limpeza, partição, transformações, Dataset e DataLoaders.'''
import hashlib
import subprocess
from collections import Counter

import pandas as pd
import torch
from PIL import Image
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms as T
from tqdm.auto import tqdm

from .config import *
from .utils import display, semear_worker


CLASSES = None          
K = None                
CLASSE_PARA_IDX = None  
NOMES_CURTOS = None    
CULTURAS_UNICAS = None   
df_treino = df_val = df_teste = None


def baixar_base():
    if not DIR_DADOS.exists():
        subprocess.run(['git', 'clone', '--depth', '1', '--filter=blob:none', '--sparse',
                        'https://github.com/spMohanty/PlantVillage-Dataset.git', str(DIR_REPO)], check=True)
        subprocess.run(['git', '-C', str(DIR_REPO), 'sparse-checkout', 'set', 'raw/color'], check=True)
    else:
        print('Base já disponível em', DIR_DADOS)


CULTURA_PT = {'Apple': 'Maçã', 'Blueberry': 'Mirtilo', 'Cherry_(including_sour)': 'Cereja',
              'Corn_(maize)': 'Milho', 'Grape': 'Uva', 'Orange': 'Laranja', 'Peach': 'Pêssego',
              'Pepper,_bell': 'Pimentão', 'Potato': 'Batata', 'Raspberry': 'Framboesa',
              'Soybean': 'Soja', 'Squash': 'Abóbora', 'Strawberry': 'Morango', 'Tomato': 'Tomate'}

def separar_classe(nome):
    cultura, condicao = nome.split('___')
    return cultura, condicao

def eh_sadia(nome):
    return 'healthy' in separar_classe(nome)[1].lower()

def nome_curto(nome, n=26):
    cultura, condicao = separar_classe(nome)
    condicao = 'sadia' if eh_sadia(nome) else condicao.replace('_', ' ')
    return f'{CULTURA_PT.get(cultura, cultura)}: {condicao[:n]}'


def md5_arquivo(caminho):
    with open(caminho, 'rb') as f:
        return hashlib.md5(f.read()).hexdigest()


def carregar_base():
    global CLASSES, K, CLASSE_PARA_IDX, NOMES_CURTOS, CULTURAS_UNICAS
    baixar_base()

    EXTENSOES = {'.jpg', '.jpeg', '.png'}
    registros = []
    for pasta in sorted(p for p in DIR_DADOS.iterdir() if p.is_dir()):
        for arq in sorted(pasta.iterdir()):
            if arq.suffix.lower() in EXTENSOES:                
                registros.append({'arquivo': f'{pasta.name}/{arq.name}', 'classe': pasta.name})
    df_bruto = pd.DataFrame(registros)
    print(f'Imagens encontradas: {len(df_bruto):,} em {df_bruto.classe.nunique()} classes')

    df_bruto['md5'] = [md5_arquivo(DIR_DADOS / a) for a in tqdm(df_bruto.arquivo, desc='Calculando hashes')]

    classes_por_hash = df_bruto.groupby('md5').classe.nunique()
    hash_ambiguos = set(classes_por_hash[classes_por_hash > 1].index)
    df = df_bruto[~df_bruto.md5.isin(hash_ambiguos)].drop_duplicates('md5', keep='first').reset_index(drop=True)

    print(f'Duplicatas exatas removidas: {len(df_bruto) - len(df):,} '
          f'(incluindo {df_bruto.md5.isin(hash_ambiguos).sum()} arquivos com rótulos conflitantes)')
    print(f'Total após a limpeza: {len(df):,} imagens')

    CLASSES = sorted(df.classe.unique())
    K = len(CLASSES)
    CLASSE_PARA_IDX = {c: i for i, c in enumerate(CLASSES)}
    NOMES_CURTOS = [nome_curto(c) for c in CLASSES]
    assert K == 38, f'Esperávamos 38 classes, encontramos {K}'

    culturas = Counter(separar_classe(c)[0] for c in CLASSES)
    CULTURAS_UNICAS = sorted(c for c, n in culturas.items() if n == 1)
    print('Culturas de classe única:', [CULTURA_PT[c] for c in CULTURAS_UNICAS])
    return df


def conferir_dimensoes(df):
    amostra = df.sample(min(500, len(df)), random_state=SEMENTE_PARTICAO)
    tamanhos = Counter(Image.open(DIR_DADOS / a).size for a in amostra.arquivo)
    modos    = Counter(Image.open(DIR_DADOS / a).mode for a in amostra.arquivo)
    print('Dimensões (largura, altura) encontradas na amostra:', dict(tamanhos))
    print('Modos de cor na amostra:', dict(modos))


def carregar_particao(df):
    '''Gera a partição 70/15/15 uma única vez (particao.csv) e preenche df_treino, df_val e df_teste.'''
    global df_treino, df_val, df_teste
    ARQ_PARTICAO = DIR_SAIDA / 'particao.csv'

    if ARQ_PARTICAO.exists():
        particao = pd.read_csv(ARQ_PARTICAO)
        print('Partição existente carregada de', ARQ_PARTICAO)
    else:
        treino, resto = train_test_split(df, test_size=0.30, stratify=df.classe, random_state=SEMENTE_PARTICAO)
        val, teste = train_test_split(resto, test_size=0.50, stratify=resto.classe, random_state=SEMENTE_PARTICAO)
        particao = pd.concat([treino.assign(conjunto='treino'), val.assign(conjunto='val'),
                              teste.assign(conjunto='teste')])[['arquivo', 'classe', 'conjunto']]
        particao = particao.sort_values(['conjunto', 'classe', 'arquivo']).reset_index(drop=True)
        particao.to_csv(ARQ_PARTICAO, index=False)
        print('Nova partição salva em', ARQ_PARTICAO)

    assert particao.arquivo.is_unique, 'Arquivo repetido entre conjuntos!'
    md5_por_arquivo = dict(zip(df.arquivo, df.md5))
    assert particao.arquivo.map(md5_por_arquivo).is_unique, 'Imagem idêntica em mais de um conjunto!'

    df_treino = particao[particao.conjunto == 'treino'].reset_index(drop=True)
    df_val    = particao[particao.conjunto == 'val'].reset_index(drop=True)
    df_teste  = particao[particao.conjunto == 'teste'].reset_index(drop=True)

    if FRACAO_TREINO < 1.0:
        df_treino = (df_treino.groupby('classe', group_keys=False)
                     .sample(frac=FRACAO_TREINO, random_state=SEMENTE_PARTICAO).reset_index(drop=True))
        df_treino.to_csv(DIR_SAIDA / 'subamostra_treino.csv', index=False)
        print(f'Usando subamostra de {FRACAO_TREINO:.0%} do treino (declarar no relatório).')

    if MODO_RAPIDO:
        reduzir = lambda d: (d.groupby('classe', group_keys=False)
                             .sample(frac=FRACAO_RAPIDO, random_state=0).reset_index(drop=True))
        df_treino, df_val, df_teste = reduzir(df_treino), reduzir(df_val), reduzir(df_teste)

    resumo_part = pd.DataFrame({
        nome: {'imagens': len(d), 'menor classe': d.classe.value_counts().min(),
               'maior classe': d.classe.value_counts().max()}
        for nome, d in [('treino', df_treino), ('validação', df_val), ('teste', df_teste)]}).T
    display(resumo_part)
    return df_treino, df_val, df_teste

def criar_transformacoes(tam):
    normalizar = T.Normalize(MEDIA_IMAGENET, DESVIO_IMAGENET)
    treino = T.Compose([
        T.RandomResizedCrop(tam, scale=(0.75, 1.0), ratio=(0.9, 1.1), antialias=True), 
        T.RandomHorizontalFlip(),                                                        
        T.RandomVerticalFlip(),
        T.RandomChoice([T.RandomRotation((a, a)) for a in (0, 90, 180, 270)]),          
        T.ColorJitter(brightness=0.15, contrast=0.15),                                   
        T.ToTensor(),                                                                    
        normalizar,
    ])
    avaliacao = T.Compose([
        T.Resize((tam, tam), antialias=True),  
        T.ToTensor(),
        normalizar,
    ])
    return treino, avaliacao


class FolhasDataset(Dataset):
    '''Lê as imagens do disco sob demanda e aplica as transformações.'''
    def __init__(self, dados, transformacao):
        self.caminhos = [str(DIR_DADOS / a) for a in dados.arquivo]         
        self.rotulos = dados.classe.map(CLASSE_PARA_IDX).to_numpy()            
        self.transformacao = transformacao

    def __len__(self):
        return len(self.caminhos)

    def __getitem__(self, i):
        imagem = Image.open(self.caminhos[i]).convert('RGB')   
        return self.transformacao(imagem), int(self.rotulos[i])

def criar_loader_treino(tam, semente):
    '''DataLoader de treino embaralhado. Devolve também o gerador, que é re-semeado a
    cada época: assim a ordem dos lotes é reprodutível, mesmo após retomar um checkpoint.'''
    tf_treino, _ = criar_transformacoes(tam)
    gerador = torch.Generator()
    gerador.manual_seed(semente)
    loader = DataLoader(FolhasDataset(df_treino, tf_treino), batch_size=TAM_LOTE, shuffle=True,
                        num_workers=N_WORKERS, pin_memory=True, drop_last=True,   
                        worker_init_fn=semear_worker, generator=gerador)
    return loader, gerador

def criar_loader_avaliacao(dados, tam):
    '''DataLoader de validação/teste: SEM aumento de dados e SEM embaralhar (ordem = ordem do DataFrame).'''
    _, tf_aval = criar_transformacoes(tam)
    return DataLoader(FolhasDataset(dados, tf_aval), batch_size=TAM_LOTE * 2, shuffle=False,
                      num_workers=N_WORKERS, pin_memory=True)
