import os
from pathlib import Path

import torch
MODO_RAPIDO = os.environ.get('PP02_RAPIDO') == '1'

LIBERAR_TESTE = False

SEMENTE_PARTICAO   = 42   
FRACAO_TREINO      = 1.0  
TAM_LOTE           = 64    
MAX_EPOCAS         = 30    
PACIENCIA          = 6     
EPOCAS_AQUECIMENTO = 2     

LR               = 0.01   
MOMENTO          = 0.9
DECAIMENTO_PESOS = 5e-4   
CLIP_GRAD        = 5.0     
PESO_AUX_INCEPTION = 0.4   

BUSCAR_LR   =  True                 
GRADE_LR    = [0.003, 0.01, 0.03]    
EPOCAS_BUSCA = 5                    

LR_AJUSTE       = 0.001                    
GRADE_LR_AJUSTE = [0.0003, 0.001, 0.003]  

BUSCAR_TOPOLOGIA = True
EPOCAS_VARIACAO  = 5
VARIACOES_FOLHANET = {
    'base':    {'estagios': [(64, 2, 3), (128, 2, 3), (256, 2, 3), (512, 2, 3)]},
    'rasa':    {'estagios': [(64, 1, 3), (128, 1, 3), (256, 1, 3), (512, 1, 3)]},  
    'larga':   {'estagios': [(96, 2, 3), (192, 2, 3), (384, 2, 3), (768, 2, 3)]},   
    'kernel5': {'estagios': [(64, 2, 5), (128, 2, 5), (256, 2, 5), (512, 2, 5)]},  
}
TOPOLOGIA_PADRAO = 'base'  


EXPERIMENTOS = {
    'exp1': {'resnet18': [42, 43, 44], 'inception_v3': [42], 'vgg16_bn': [42]},
    'exp2': {'resnet18': [42, 43, 44], 'inception_v3': [42], 'vgg16_bn': [42]},
    'exp3': {'folhanet': [42, 43, 44]},
    'exp4': {'folhanet': [42, 43, 44]},   
}


TAM_LOTE_PRETREINO    = 128
EPOCAS_PRETREINO      = 20    
AQUECIMENTO_PRETREINO = 2
LR_PRETREINO          = 0.05  

SEMENTE_PRINCIPAL = 42


TAMANHO_ENTRADA = {'resnet18': 224, 'vgg16_bn': 224, 'inception_v3': 299, 'folhanet': 224}

NOMES_EXIBICAO = {'resnet18': 'ResNet-18', 'vgg16_bn': 'VGG-16 (BN)',
                  'inception_v3': 'InceptionV3', 'folhanet': 'FolhaNet (própria)'}
CORES_REDE = {'resnet18': '#1f77b4', 'vgg16_bn': '#d62728',
              'inception_v3': '#2ca02c', 'folhanet': '#ff7f0e'}

MEDIA_IMAGENET  = [0.485, 0.456, 0.406]
DESVIO_IMAGENET = [0.229, 0.224, 0.225]

N_BOOTSTRAP      = 1000  
N_IMGS_TEMPO_GPU = 1000   
MEDIR_CPU        = True  
N_IMGS_TEMPO_CPU = 50     

if MODO_RAPIDO:
    FRACAO_RAPIDO = 0.10
    MAX_EPOCAS, PACIENCIA, EPOCAS_AQUECIMENTO = 2, 2, 1
    EXPERIMENTOS = {e: {r: [SEMENTE_PRINCIPAL] for r in redes} for e, redes in EXPERIMENTOS.items()}
    N_BOOTSTRAP, GRADE_LR, EPOCAS_BUSCA = 100, [0.01], 1
    GRADE_LR_AJUSTE = [0.001]
    EPOCAS_PRETREINO, AQUECIMENTO_PRETREINO = 1, 1
    EPOCAS_VARIACAO = 1
    VARIACOES_FOLHANET = {k: VARIACOES_FOLHANET[k] for k in ('base', 'rasa')}



assert MODO_RAPIDO or FRACAO_TREINO >= 0.5, 'O enunciado só permite subamostrar até 50% do treino.'

DEVICE    = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
USAR_AMP  = DEVICE.type == 'cuda'         
N_WORKERS = min(8, os.cpu_count() or 2)  
torch.backends.cudnn.benchmark = True     

RAIZ = Path(__file__).resolve().parent.parent         
DIR_REPO  = Path(os.environ.get('PP02_DADOS', RAIZ / 'dados')) / 'PlantVillage-Dataset'
DIR_DADOS = DIR_REPO / 'raw' / 'color'
URL_TINY = 'https://cs231n.stanford.edu/tiny-imagenet-200.zip'
DIR_TINY = Path(os.environ.get('PP02_DADOS', RAIZ / 'dados')) / 'tiny-imagenet-200'


USAR_DRIVE = True
DIR_SAIDA = RAIZ / 'resultados'                  
if USAR_DRIVE:
    try:
        from google.colab import drive            
        DIR_SAIDA = Path('/content/drive/MyDrive/PP02')
    except Exception:
        pass                                     
if MODO_RAPIDO:
    DIR_SAIDA = DIR_SAIDA.parent / (DIR_SAIDA.name + '_modo_rapido')

DIR_CKPT = DIR_SAIDA / 'checkpoints'  
DIR_HIST = DIR_SAIDA / 'historicos'   
DIR_FIG  = DIR_SAIDA / 'figuras'     
DIR_TAB  = DIR_SAIDA / 'tabelas'     
DIR_PRED = DIR_SAIDA / 'predicoes'     
for d in (DIR_CKPT, DIR_HIST, DIR_FIG, DIR_TAB, DIR_PRED):
    d.mkdir(parents=True, exist_ok=True)
