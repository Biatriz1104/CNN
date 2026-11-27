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

# Preenchidos por carregar_base() e carregar_particao().
# Nos outros módulos, acesse como bd.K, bd.CLASSES, bd.df_val etc.
CLASSES = None           # lista ordenada das 38 classes
K = None                 # número de classes
CLASSE_PARA_IDX = None   # classe -> índice 0..37
NOMES_CURTOS = None      # rótulos curtos para gráficos
CULTURAS_UNICAS = None   # culturas com uma única classe
df_treino = df_val = df_teste = None


# ------------------------------------------------------------------
# 1.1 Download (só na primeira vez; leva alguns minutos)
# ------------------------------------------------------------------
def baixar_base():
    if not DIR_DADOS.exists():
        # --filter=blob:none + --sparse: clona só a "estrutura" do repositório...
        subprocess.run(['git', 'clone', '--depth', '1', '--filter=blob:none', '--sparse',
                        'https://github.com/spMohanty/PlantVillage-Dataset.git', str(DIR_REPO)], check=True)
        # ...e depois baixa apenas os arquivos da pasta raw/color
        subprocess.run(['git', '-C', str(DIR_REPO), 'sparse-checkout', 'set', 'raw/color'], check=True)
    else:
        print('Base já disponível em', DIR_DADOS)


# --- Tradução das culturas, para gráficos mais legíveis ----------------
CULTURA_PT = {'Apple': 'Maçã', 'Blueberry': 'Mirtilo', 'Cherry_(including_sour)': 'Cereja',
              'Corn_(maize)': 'Milho', 'Grape': 'Uva', 'Orange': 'Laranja', 'Peach': 'Pêssego',
              'Pepper,_bell': 'Pimentão', 'Potato': 'Batata', 'Raspberry': 'Framboesa',
              'Soybean': 'Soja', 'Squash': 'Abóbora', 'Strawberry': 'Morango', 'Tomato': 'Tomate'}

def separar_classe(nome):
    '''"Tomato___Late_blight" -> ("Tomato", "Late_blight"): cultura e condição.'''
    cultura, condicao = nome.split('___')
    return cultura, condicao

def eh_sadia(nome):
    '''True se a classe é de folha sadia.'''
    return 'healthy' in separar_classe(nome)[1].lower()

def nome_curto(nome, n=26):
    '''Rótulo curto para gráficos: "Tomate: Late blight".'''
    cultura, condicao = separar_classe(nome)
    condicao = 'sadia' if eh_sadia(nome) else condicao.replace('_', ' ')
    return f'{CULTURA_PT.get(cultura, cultura)}: {condicao[:n]}'


# ------------------------------------------------------------------
# 1.3 Limpeza: duplicatas EXATAS (mesmo conteúdo em bytes)
# ------------------------------------------------------------------
# Uma mesma imagem duplicada poderia cair no treino e no teste: é vazamento.
# Calculamos o hash MD5 de cada arquivo; arquivos com o mesmo hash são idênticos.
# Obs.: isso NÃO resolve o vazamento "da mesma folha em orientações diferentes"
# (fotos diferentes da mesma folha), que deve ser discutido como limitação.
def md5_arquivo(caminho):
    with open(caminho, 'rb') as f:
        return hashlib.md5(f.read()).hexdigest()


def carregar_base():
    '''1.1 a 1.3: baixa a base (se preciso), lista as imagens e remove duplicatas exatas.
    Preenche CLASSES, K, CLASSE_PARA_IDX, NOMES_CURTOS e CULTURAS_UNICAS. Devolve o df limpo.'''
    global CLASSES, K, CLASSE_PARA_IDX, NOMES_CURTOS, CULTURAS_UNICAS
    baixar_base()

    EXTENSOES = {'.jpg', '.jpeg', '.png'}
    registros = []
    for pasta in sorted(p for p in DIR_DADOS.iterdir() if p.is_dir()):
        for arq in sorted(pasta.iterdir()):
            if arq.suffix.lower() in EXTENSOES:                 # ignora arquivos que não são imagem
                registros.append({'arquivo': f'{pasta.name}/{arq.name}', 'classe': pasta.name})
    df_bruto = pd.DataFrame(registros)
    print(f'Imagens encontradas: {len(df_bruto):,} em {df_bruto.classe.nunique()} classes')

    df_bruto['md5'] = [md5_arquivo(DIR_DADOS / a) for a in tqdm(df_bruto.arquivo, desc='Calculando hashes')]

    # Duplicatas com rótulos DIFERENTES são ambíguas: descartamos todas as cópias.
    classes_por_hash = df_bruto.groupby('md5').classe.nunique()
    hash_ambiguos = set(classes_por_hash[classes_por_hash > 1].index)
    # Duplicatas dentro da mesma classe: mantemos só a primeira cópia.
    df = df_bruto[~df_bruto.md5.isin(hash_ambiguos)].drop_duplicates('md5', keep='first').reset_index(drop=True)

    print(f'Duplicatas exatas removidas: {len(df_bruto) - len(df):,} '
          f'(incluindo {df_bruto.md5.isin(hash_ambiguos).sum()} arquivos com rótulos conflitantes)')
    print(f'Total após a limpeza: {len(df):,} imagens')

    # Lista ordenada das classes e mapeamento classe -> índice (0..37)
    CLASSES = sorted(df.classe.unique())
    K = len(CLASSES)
    CLASSE_PARA_IDX = {c: i for i, c in enumerate(CLASSES)}
    NOMES_CURTOS = [nome_curto(c) for c in CLASSES]
    assert K == 38, f'Esperávamos 38 classes, encontramos {K}'

    # Culturas com uma única classe: aqui reconhecer a espécie basta para acertar
    culturas = Counter(separar_classe(c)[0] for c in CLASSES)
    CULTURAS_UNICAS = sorted(c for c, n in culturas.items() if n == 1)
    print('Culturas de classe única:', [CULTURA_PT[c] for c in CULTURAS_UNICAS])
    return df


# ------------------------------------------------------------------
# 1.4.3 Conferência das dimensões das imagens (amostra de 500)
# ------------------------------------------------------------------
def conferir_dimensoes(df):
    amostra = df.sample(min(500, len(df)), random_state=SEMENTE_PARTICAO)
    tamanhos = Counter(Image.open(DIR_DADOS / a).size for a in amostra.arquivo)
    modos    = Counter(Image.open(DIR_DADOS / a).mode for a in amostra.arquivo)
    print('Dimensões (largura, altura) encontradas na amostra:', dict(tamanhos))
    print('Modos de cor na amostra:', dict(modos))


# ------------------------------------------------------------------
# 2.1 Gera (ou carrega) a partição
# ------------------------------------------------------------------
def carregar_particao(df):
    '''Gera a partição 70/15/15 uma única vez (particao.csv) e preenche df_treino, df_val e df_teste.'''
    global df_treino, df_val, df_teste
    ARQ_PARTICAO = DIR_SAIDA / 'particao.csv'

    if ARQ_PARTICAO.exists():
        particao = pd.read_csv(ARQ_PARTICAO)
        print('Partição existente carregada de', ARQ_PARTICAO)
    else:
        # 1º corte: 70% treino / 30% restante (estratificado por classe)
        treino, resto = train_test_split(df, test_size=0.30, stratify=df.classe, random_state=SEMENTE_PARTICAO)
        # 2º corte: o restante vira 15% validação / 15% teste (de novo estratificado)
        val, teste = train_test_split(resto, test_size=0.50, stratify=resto.classe, random_state=SEMENTE_PARTICAO)
        particao = pd.concat([treino.assign(conjunto='treino'), val.assign(conjunto='val'),
                              teste.assign(conjunto='teste')])[['arquivo', 'classe', 'conjunto']]
        particao = particao.sort_values(['conjunto', 'classe', 'arquivo']).reset_index(drop=True)
        particao.to_csv(ARQ_PARTICAO, index=False)
        print('Nova partição salva em', ARQ_PARTICAO)

    # Verificação de vazamento: nenhum arquivo (nem hash) pode estar em dois conjuntos
    assert particao.arquivo.is_unique, 'Arquivo repetido entre conjuntos!'
    md5_por_arquivo = dict(zip(df.arquivo, df.md5))
    assert particao.arquivo.map(md5_por_arquivo).is_unique, 'Imagem idêntica em mais de um conjunto!'

    df_treino = particao[particao.conjunto == 'treino'].reset_index(drop=True)
    df_val    = particao[particao.conjunto == 'val'].reset_index(drop=True)
    df_teste  = particao[particao.conjunto == 'teste'].reset_index(drop=True)

    # Subamostra estratificada FIXA do treino (opcional; a mesma para todos os experimentos)
    if FRACAO_TREINO < 1.0:
        df_treino = (df_treino.groupby('classe', group_keys=False)
                     .sample(frac=FRACAO_TREINO, random_state=SEMENTE_PARTICAO).reset_index(drop=True))
        df_treino.to_csv(DIR_SAIDA / 'subamostra_treino.csv', index=False)
        print(f'Usando subamostra de {FRACAO_TREINO:.0%} do treino (declarar no relatório).')

    # Modo rápido: ~10% de cada conjunto, só para depuração
    if MODO_RAPIDO:
        reduzir = lambda d: (d.groupby('classe', group_keys=False)
                             .sample(frac=FRACAO_RAPIDO, random_state=0).reset_index(drop=True))
        df_treino, df_val, df_teste = reduzir(df_treino), reduzir(df_val), reduzir(df_teste)

    # Tabela-resumo: imagens por conjunto (total e da menor classe)
    resumo_part = pd.DataFrame({
        nome: {'imagens': len(d), 'menor classe': d.classe.value_counts().min(),
               'maior classe': d.classe.value_counts().max()}
        for nome, d in [('treino', df_treino), ('validação', df_val), ('teste', df_teste)]}).T
    display(resumo_part)
    return df_treino, df_val, df_teste


# ------------------------------------------------------------------
# 3.1 Transformações
# ------------------------------------------------------------------
def criar_transformacoes(tam):
    '''Devolve (transformações de treino, transformações de avaliação) para a resolução `tam`.'''
    normalizar = T.Normalize(MEDIA_IMAGENET, DESVIO_IMAGENET)
    treino = T.Compose([
        T.RandomResizedCrop(tam, scale=(0.75, 1.0), ratio=(0.9, 1.1), antialias=True),  # enquadramento
        T.RandomHorizontalFlip(),                                                        # espelhamento
        T.RandomVerticalFlip(),
        T.RandomChoice([T.RandomRotation((a, a)) for a in (0, 90, 180, 270)]),           # rotações retas
        T.ColorJitter(brightness=0.15, contrast=0.15),                                   # iluminação (sem matiz!)
        T.ToTensor(),                                                                    # [0,255] -> [0,1]
        normalizar,
    ])
    avaliacao = T.Compose([
        T.Resize((tam, tam), antialias=True),   # 256x256 -> 224x224 (ou 299x299 na InceptionV3)
        T.ToTensor(),
        normalizar,
    ])
    return treino, avaliacao


# ------------------------------------------------------------------
# 3.2 Dataset e DataLoaders
# ------------------------------------------------------------------
class FolhasDataset(Dataset):
    '''Lê as imagens do disco sob demanda e aplica as transformações.'''
    def __init__(self, dados, transformacao):
        self.caminhos = [str(DIR_DADOS / a) for a in dados.arquivo]            # caminhos completos
        self.rotulos = dados.classe.map(CLASSE_PARA_IDX).to_numpy()            # classe -> índice 0..37
        self.transformacao = transformacao

    def __len__(self):
        return len(self.caminhos)

    def __getitem__(self, i):
        imagem = Image.open(self.caminhos[i]).convert('RGB')   # garante 3 canais
        return self.transformacao(imagem), int(self.rotulos[i])

def criar_loader_treino(tam, semente):
    '''DataLoader de treino embaralhado. Devolve também o gerador, que é re-semeado a
    cada época: assim a ordem dos lotes é reprodutível, mesmo após retomar um checkpoint.'''
    tf_treino, _ = criar_transformacoes(tam)
    gerador = torch.Generator()
    gerador.manual_seed(semente)
    loader = DataLoader(FolhasDataset(df_treino, tf_treino), batch_size=TAM_LOTE, shuffle=True,
                        num_workers=N_WORKERS, pin_memory=True, drop_last=True,   # drop_last: lotes cheios p/ a BN
                        worker_init_fn=semear_worker, generator=gerador)
    return loader, gerador

def criar_loader_avaliacao(dados, tam):
    '''DataLoader de validação/teste: SEM aumento de dados e SEM embaralhar (ordem = ordem do DataFrame).'''
    _, tf_aval = criar_transformacoes(tam)
    return DataLoader(FolhasDataset(dados, tf_aval), batch_size=TAM_LOTE * 2, shuffle=False,
                      num_workers=N_WORKERS, pin_memory=True)
