Windows PowerShell 5.1
Direitos Autorais (C) Microsoft Corporation. Todos os direitos reservados.

PS C:\Users\Ofinesio> cd CNN
PS C:\Users\Ofinesio\CNN> git pull
remote: Enumerating objects: 48, done.
remote: Counting objects: 100% (48/48), done.
remote: Compressing objects: 100% (15/15), done.
remote: Total 35 (delta 19), reused 34 (delta 18), pack-reused 0 (from 0)
Unpacking objects: 100% (35/35), 22.44 KiB | 675.00 KiB/s, done.
From https://github.com/Biatriz1104/CNN
   ef48189..2d7259c  main       -> origin/main
Updating ef48189..2d7259c
Fast-forward
 README.md                                       | 145 ++++++++++++----
 main.py                                         |  10 +-
 resultados/tabelas/folhanet_camada_a_camada.csv |  14 ++
 src/analise.py                                  |  93 +++++++++-
 src/config.py                                   |  34 ++++
 src/experimentos/__init__.py                    |   4 +-
 src/experimentos/exp4.py                        |  23 +++
 src/graficos.py                                 |  23 +++
 src/metricas.py                                 |   7 +-
 src/modelos.py                                  |  67 ++++++--
 src/pretreino.py                                | 218 ++++++++++++++++++++++++
 src/topologia.py                                | 171 ++++++++++++++-----
 src/treino.py                                   |  66 ++++++-
 13 files changed, 768 insertions(+), 107 deletions(-)
 create mode 100644 resultados/tabelas/folhanet_camada_a_camada.csv
 create mode 100644 src/experimentos/exp4.py
 create mode 100644 src/pretreino.py
PS C:\Users\Ofinesio\CNN> python -m venv venv
PS C:\Users\Ofinesio\CNN> .\venv\Scripts\Activate.ps1
.\venv\Scripts\Activate.ps1 : O arquivo C:\Users\Ofinesio\CNN\venv\Scripts\Activate.ps1 não pode ser carregado porque
a execução de scripts foi desabilitada neste sistema. Para obter mais informações, consulte about_Execution_Policies
em https://go.microsoft.com/fwlink/?LinkID=135170.
No linha:1 caractere:1
+ .\venv\Scripts\Activate.ps1
+ ~~~~~~~~~~~~~~~~~~~~~~~~~~~
    + CategoryInfo          : ErrodeSegurança: (:) [], PSSecurityException
    + FullyQualifiedErrorId : UnauthorizedAccess
PS C:\Users\Ofinesio\CNN> python -m venv venv
PS C:\Users\Ofinesio\CNN> .\venv\Scripts\Activate.ps1
.\venv\Scripts\Activate.ps1 : O arquivo C:\Users\Ofinesio\CNN\venv\Scripts\Activate.ps1 não pode ser carregado porque
a execução de scripts foi desabilitada neste sistema. Para obter mais informações, consulte about_Execution_Policies
em https://go.microsoft.com/fwlink/?LinkID=135170.
No linha:1 caractere:1
+ .\venv\Scripts\Activate.ps1
+ ~~~~~~~~~~~~~~~~~~~~~~~~~~~
    + CategoryInfo          : ErrodeSegurança: (:) [], PSSecurityException
    + FullyQualifiedErrorId : UnauthorizedAccess
PS C:\Users\Ofinesio\CNN> .\venv\Scripts\Activate.ps1
.\venv\Scripts\Activate.ps1 : O arquivo C:\Users\Ofinesio\CNN\venv\Scripts\Activate.ps1 não pode ser carregado porque
a execução de scripts foi desabilitada neste sistema. Para obter mais informações, consulte about_Execution_Policies
em https://go.microsoft.com/fwlink/?LinkID=135170.
No linha:1 caractere:1
+ .\venv\Scripts\Activate.ps1
+ ~~~~~~~~~~~~~~~~~~~~~~~~~~~
    + CategoryInfo          : ErrodeSegurança: (:) [], PSSecurityException
    + FullyQualifiedErrorId : UnauthorizedAccess
PS C:\Users\Ofinesio\CNN> python -m venv venv
PS C:\Users\Ofinesio\CNN> .\venv\Scripts\Activate.ps1
.\venv\Scripts\Activate.ps1 : O arquivo C:\Users\Ofinesio\CNN\venv\Scripts\Activate.ps1 não pode ser carregado porque
a execução de scripts foi desabilitada neste sistema. Para obter mais informações, consulte about_Execution_Policies
em https://go.microsoft.com/fwlink/?LinkID=135170.
No linha:1 caractere:1
+ .\venv\Scripts\Activate.ps1
+ ~~~~~~~~~~~~~~~~~~~~~~~~~~~
    + CategoryInfo          : ErrodeSegurança: (:) [], PSSecurityException
    + FullyQualifiedErrorId : UnauthorizedAccess
PS C:\Users\Ofinesio\CNN> Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
PS C:\Users\Ofinesio\CNN> .\venv\Scripts\Activate.ps1
(venv) PS C:\Users\Ofinesio\CNN> pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
Looking in indexes: https://download.pytorch.org/whl/cu128
Requirement already satisfied: torch in .\venv\Lib\site-packages (2.15.0+cu132)
Requirement already satisfied: torchvision in .\venv\Lib\site-packages (0.29.2+cu132)
Requirement already satisfied: filelock in .\venv\Lib\site-packages (from torch) (4.2.4)
Requirement already satisfied: typing-extensions>=4.13.0 in .\venv\Lib\site-packages (from torch) (4.16.0)
Requirement already satisfied: setuptools>=77.0.3 in .\venv\Lib\site-packages (from torch) (78.1.0)
Requirement already satisfied: sympy>=1.13.3 in .\venv\Lib\site-packages (from torch) (1.14.0)
Requirement already satisfied: networkx>=2.5.1 in .\venv\Lib\site-packages (from torch) (3.7)
Requirement already satisfied: jinja2 in .\venv\Lib\site-packages (from torch) (3.1.6)
Requirement already satisfied: fsspec>=0.8.5 in .\venv\Lib\site-packages (from torch) (2026.9.0)
Requirement already satisfied: numpy in .\venv\Lib\site-packages (from torchvision) (2.5.4)
Requirement already satisfied: pillow!=8.3.*,>=5.3.0 in .\venv\Lib\site-packages (from torchvision) (13.0.0)
Requirement already satisfied: mpmath<1.4,>=1.1.0 in .\venv\Lib\site-packages (from sympy>=1.13.3->torch) (1.3.0)
Requirement already satisfied: MarkupSafe>=2.0 in .\venv\Lib\site-packages (from jinja2->torch) (2.1.5)

[notice] A new release of pip is available: 26.2.2 -> 26.3
[notice] To update, run: python.exe -m pip install --upgrade pip
(venv) PS C:\Users\Ofinesio\CNN> pip install -r requirements.txt
Requirement already satisfied: torch>=2.3 in .\venv\Lib\site-packages (from -r requirements.txt (line 1)) (2.15.0+cu132)
Requirement already satisfied: torchvision>=0.18 in .\venv\Lib\site-packages (from -r requirements.txt (line 2)) (0.29.2+cu132)
Requirement already satisfied: numpy in .\venv\Lib\site-packages (from -r requirements.txt (line 3)) (2.5.4)
Requirement already satisfied: pandas in .\venv\Lib\site-packages (from -r requirements.txt (line 4)) (3.1.1)
Requirement already satisfied: matplotlib in .\venv\Lib\site-packages (from -r requirements.txt (line 5)) (3.11.2)
Requirement already satisfied: seaborn in .\venv\Lib\site-packages (from -r requirements.txt (line 6)) (0.13.2)
Requirement already satisfied: scipy in .\venv\Lib\site-packages (from -r requirements.txt (line 7)) (1.18.1)
Requirement already satisfied: scikit-learn in .\venv\Lib\site-packages (from -r requirements.txt (line 8)) (1.9.1)
Requirement already satisfied: Pillow in .\venv\Lib\site-packages (from -r requirements.txt (line 9)) (13.0.0)
Requirement already satisfied: tqdm in .\venv\Lib\site-packages (from -r requirements.txt (line 10)) (4.70.1)
Requirement already satisfied: torchinfo in .\venv\Lib\site-packages (from -r requirements.txt (line 11)) (1.8.0)
Requirement already satisfied: statsmodels in .\venv\Lib\site-packages (from -r requirements.txt (line 12)) (0.15.0)
Requirement already satisfied: jinja2 in .\venv\Lib\site-packages (from -r requirements.txt (line 13)) (3.1.6)
Requirement already satisfied: filelock in .\venv\Lib\site-packages (from torch>=2.3->-r requirements.txt (line 1)) (4.2.4)
Requirement already satisfied: typing-extensions>=4.13.0 in .\venv\Lib\site-packages (from torch>=2.3->-r requirements.txt (line 1)) (4.16.0)
Requirement already satisfied: setuptools>=77.0.3 in .\venv\Lib\site-packages (from torch>=2.3->-r requirements.txt (line 1)) (78.1.0)
Requirement already satisfied: sympy>=1.13.3 in .\venv\Lib\site-packages (from torch>=2.3->-r requirements.txt (line 1)) (1.14.0)
Requirement already satisfied: networkx>=2.5.1 in .\venv\Lib\site-packages (from torch>=2.3->-r requirements.txt (line 1)) (3.7)
Requirement already satisfied: fsspec>=0.8.5 in .\venv\Lib\site-packages (from torch>=2.3->-r requirements.txt (line 1)) (2026.9.0)
Requirement already satisfied: python-dateutil>=2.9.0 in .\venv\Lib\site-packages (from pandas->-r requirements.txt (line 4)) (4.0.0)
Requirement already satisfied: tzdata in .\venv\Lib\site-packages (from pandas->-r requirements.txt (line 4)) (2026.6)
Requirement already satisfied: contourpy>=1.0.1 in .\venv\Lib\site-packages (from matplotlib->-r requirements.txt (line 5)) (1.4.0)
Requirement already satisfied: cycler>=0.10 in .\venv\Lib\site-packages (from matplotlib->-r requirements.txt (line 5)) (0.12.1)
Requirement already satisfied: fonttools>=4.28.2 in .\venv\Lib\site-packages (from matplotlib->-r requirements.txt (line 5)) (4.69.1)
Requirement already satisfied: kiwisolver>=1.3.1 in .\venv\Lib\site-packages (from matplotlib->-r requirements.txt (line 5)) (1.5.1)
Requirement already satisfied: packaging>=20.0 in .\venv\Lib\site-packages (from matplotlib->-r requirements.txt (line 5)) (26.4)
Requirement already satisfied: pyparsing>=3 in .\venv\Lib\site-packages (from matplotlib->-r requirements.txt (line 5)) (3.3.3)
Requirement already satisfied: joblib>=1.4.0 in .\venv\Lib\site-packages (from scikit-learn->-r requirements.txt (line 8)) (1.6.0)
Requirement already satisfied: narwhals>=2.0.1 in .\venv\Lib\site-packages (from scikit-learn->-r requirements.txt (line 8)) (2.29.0)
Requirement already satisfied: threadpoolctl>=3.5.0 in .\venv\Lib\site-packages (from scikit-learn->-r requirements.txt (line 8)) (3.8.0)
Requirement already satisfied: colorama in .\venv\Lib\site-packages (from tqdm->-r requirements.txt (line 10)) (0.4.6)
Requirement already satisfied: patsy>=0.5.6 in .\venv\Lib\site-packages (from statsmodels->-r requirements.txt (line 12)) (1.0.3)
Requirement already satisfied: formulaic>=1.1.0 in .\venv\Lib\site-packages (from statsmodels->-r requirements.txt (line 12)) (1.2.2)
Requirement already satisfied: MarkupSafe>=2.0 in .\venv\Lib\site-packages (from jinja2->-r requirements.txt (line 13)) (2.1.5)
Requirement already satisfied: interface-meta>=1.2.0 in .\venv\Lib\site-packages (from formulaic>=1.1.0->statsmodels->-r requirements.txt (line 12)) (2.0.1)
Requirement already satisfied: wrapt>=1.17.0rc1 in .\venv\Lib\site-packages (from formulaic>=1.1.0->statsmodels->-r requirements.txt (line 12)) (2.6.0.dev1)
Requirement already satisfied: cloudpickle>=3.0 in .\venv\Lib\site-packages (from joblib>=1.4.0->scikit-learn->-r requirements.txt (line 8)) (3.1.3)
Requirement already satisfied: mpmath<1.4,>=1.1.0 in .\venv\Lib\site-packages (from sympy>=1.13.3->torch>=2.3->-r requirements.txt (line 1)) (1.3.0)

[notice] A new release of pip is available: 26.2.2 -> 26.3
[notice] To update, run: python.exe -m pip install --upgrade pip
(venv) PS C:\Users\Ofinesio\CNN> python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
2.15.0+cu132 True
(venv) PS C:\Users\Ofinesio\CNN> python main.py verificar
PyTorch 2.15.0+cu132 | torchvision 0.29.2+cu132
GPU: NVIDIA GeForce RTX 5070 Laptop GPU | memória: 7.9 GB | lote testado: 64
  resnet18      OK | pico  1.08 GB | 0.175 s por lote
  folhanet      OK | pico  1.31 GB | 0.271 s por lote
  inception_v3  OK | pico  4.14 GB | 0.699 s por lote
  vgg16_bn      OK | pico  6.52 GB | 1.230 s por lote
Resultado: todas as redes couberam com folga.
(venv) PS C:\Users\Ofinesio\CNN> python main.py dados
PyTorch 2.15.0+cu132 | torchvision 0.29.2+cu132
GPU: NVIDIA GeForce RTX 5070 Laptop GPU
Dispositivo: cuda | AMP: True | workers: 8 | modo rápido: False
Resultados serão salvos em: C:\Users\Ofinesio\CNN\resultados
Base já disponível em C:\Users\Ofinesio\CNN\dados\PlantVillage-Dataset\raw\color
Imagens encontradas: 54,305 em 38 classes
Calculando hashes: 100%|███████████████████████████████████████████████████████| 54305/54305 [00:15<00:00, 3596.12it/s]
Duplicatas exatas removidas: 21 (incluindo 0 arquivos com rótulos conflitantes)
Total após a limpeza: 54,284 imagens
Culturas de classe única: ['Mirtilo', 'Laranja', 'Framboesa', 'Soja', 'Abóbora']
Nova partição salva em C:\Users\Ofinesio\CNN\resultados\particao.csv
           imagens  menor classe  maior classe
treino       37998           106          3855
validação     8143            23           826
teste         8143            23           826
Maior classe: Orange___Haunglongbing_(Citrus_greening) (5507 imagens)
Menor classe: Potato___healthy (152 imagens)
Razão de desbalanceamento (maior/menor): 36.2x
Dimensões (largura, altura) encontradas na amostra: {(256, 256): 500}
Modos de cor na amostra: {'RGB': 500}
====================================================================================================
Layer (type:depth-idx)                             Output Shape              Param #
====================================================================================================
FolhaNet                                           [1, 38]                   --
├─Sequential: 1-1                                  [1, 32, 112, 112]         --
│    └─ConvBNReLU: 2-1                             [1, 32, 112, 112]         --
│    │    └─Conv2d: 3-1                            [1, 32, 112, 112]         864
│    │    └─BatchNorm2d: 3-2                       [1, 32, 112, 112]         64
│    │    └─ReLU: 3-3                              [1, 32, 112, 112]         --
│    └─ConvBNReLU: 2-2                             [1, 32, 112, 112]         --
│    │    └─Conv2d: 3-4                            [1, 32, 112, 112]         288
│    │    └─BatchNorm2d: 3-5                       [1, 32, 112, 112]         64
│    │    └─ReLU: 3-6                              [1, 32, 112, 112]         --
│    └─ConvBNReLU: 2-3                             [1, 32, 112, 112]         --
│    │    └─Conv2d: 3-7                            [1, 32, 112, 112]         1,024
│    │    └─BatchNorm2d: 3-8                       [1, 32, 112, 112]         64
│    │    └─ReLU: 3-9                              [1, 32, 112, 112]         --
├─Sequential: 1-2                                  [1, 512, 7, 7]            --
│    └─Sequential: 2-4                             [1, 64, 56, 56]           --
│    │    └─BlocoResidualSeparavel: 3-10           [1, 64, 56, 56]           9,632
│    │    └─BlocoResidualSeparavel: 3-11           [1, 64, 56, 56]           9,856
│    └─Sequential: 2-5                             [1, 128, 28, 28]          --
│    │    └─BlocoResidualSeparavel: 3-12           [1, 128, 28, 28]          35,648
│    │    └─BlocoResidualSeparavel: 3-13           [1, 128, 28, 28]          36,096
│    └─Sequential: 2-6                             [1, 256, 14, 14]          --
│    │    └─BlocoResidualSeparavel: 3-14           [1, 256, 14, 14]          136,832
│    │    └─BlocoResidualSeparavel: 3-15           [1, 256, 14, 14]          137,728
│    └─Sequential: 2-7                             [1, 512, 7, 7]            --
│    │    └─BlocoResidualSeparavel: 3-16           [1, 512, 7, 7]            535,808
│    │    └─BlocoResidualSeparavel: 3-17           [1, 512, 7, 7]            537,600
├─AdaptiveAvgPool2d: 1-3                           [1, 512, 1, 1]            --
├─Dropout: 1-4                                     [1, 512]                  --
├─Linear: 1-5                                      [1, 38]                   19,494
====================================================================================================
Total params: 1,461,062
Trainable params: 1,461,062
Non-trainable params: 0
Total mult-adds (Units.MEGABYTES): 244.71
====================================================================================================
Input size (MB): 0.60
Forward/backward pass size (MB): 70.45
Params size (MB): 5.84
Estimated Total Size (MB): 76.89
====================================================================================================
                           camada saída (C×H×W)  parâmetros
0    tronco.0 (conv 3×3, passo 2)    32×112×112         928
1        tronco.1 (depthwise 3×3)    32×112×112         352
2        tronco.2 (pointwise 1×1)    32×112×112        1088
3   estágio 1, bloco 1 (sep. 3×3)      64×56×56        9632
4   estágio 1, bloco 2 (sep. 3×3)      64×56×56        9856
5   estágio 2, bloco 1 (sep. 3×3)     128×28×28       35648
6   estágio 2, bloco 2 (sep. 3×3)     128×28×28       36096
7   estágio 3, bloco 1 (sep. 3×3)     256×14×14      136832
8   estágio 3, bloco 2 (sep. 3×3)     256×14×14      137728
9   estágio 4, bloco 1 (sep. 3×3)       512×7×7      535808
10  estágio 4, bloco 2 (sep. 3×3)       512×7×7      537600
11         pooling global (média)       512×1×1           0
12                densa + softmax            38       19494
FolhaNet: 1,461,062 parâmetros (13% da ResNet-18)
Campo receptivo teórico final: 427×427 pixels (salto acumulado = 32); cobre toda a imagem de 224×224.
Resoluções diferentes também funcionam: [(1, 38), (1, 38), (1, 38)]
 rede entrada parâmetros (M)
0 ResNet-18 224×224 11.20
1 VGG-16 (BN) 224×224 134.42
2 InceptionV3 299×299 24.45
3 FolhaNet (própria) 224×224 1.46

(venv) PS C:\Users\Ofinesio\CNN> python main.py treino --rapido
PyTorch 2.15.0+cu132 | torchvision 0.29.2+cu132
GPU: NVIDIA GeForce RTX 5070 Laptop GPU
Dispositivo: cuda | AMP: True | workers: 8 | modo rápido: True
Resultados serão salvos em: C:\Users\Ofinesio\CNN\resultados_modo_rapido
Base já disponível em C:\Users\Ofinesio\CNN\dados\PlantVillage-Dataset\raw\color
Imagens encontradas: 54,305 em 38 classes
Calculando hashes: 100%|██████████████████████████████████████████████████████| 54305/54305 [00:03<00:00, 17728.48it/s]
Duplicatas exatas removidas: 21 (incluindo 0 arquivos com rótulos conflitantes)
Total após a limpeza: 54,284 imagens
Culturas de classe única: ['Mirtilo', 'Laranja', 'Framboesa', 'Soja', 'Abóbora']
Partição existente carregada de C:\Users\Ofinesio\CNN\resultados_modo_rapido\particao.csv
           imagens  menor classe  maior classe
treino        3802            11           386
validação      815             2            83
teste          814             2            83
LR (treino do zero) carregada de lr_escolhida.json: 0.01
LR (ajuste fino) carregada de lr_escolhida_ajuste.json: 0.001

======================================================================
▶ varTopo_base_folhanet_s42 | FolhaNet (própria) | entrada 224 | pesos aleatórios | LR 0.01
======================================================================
época  1/1 | perda tr 3.0622 val 2.5110 | acc tr 0.2206 val 0.3288 | F1 val 0.1154 ★ | 87s+11s | 1.1 GB
✔ varTopo_base_folhanet_s42: melhor F1 val = 0.1154 na época 1

======================================================================
▶ varTopo_rasa_folhanet_s42 | FolhaNet (própria) | entrada 224 | pesos aleatórios | LR 0.01
======================================================================
época  1/1 | perda tr 3.0847 val 2.5136 | acc tr 0.2071 val 0.3485 | F1 val 0.1205 ★ | 70s+9s | 0.8 GB
✔ varTopo_rasa_folhanet_s42: melhor F1 val = 0.1205 na época 1
  variacao                  estagios (canais, blocos, kernel)  parametros  melhor_f1_val  melhor_epoca  tempo_medio_epoca_s
0     base  [(64, 2, 3), (128, 2, 3), (256, 2, 3), (512, 2...     1461062       0.115389             1            87.300381
1     rasa  [(64, 1, 3), (128, 1, 3), (256, 1, 3), (512, 1...      739782       0.120527             1            70.337115
Topologia escolhida: "rasa" (739,782 parâmetros)
====================================================================================================
Layer (type:depth-idx)                             Output Shape              Param #
====================================================================================================
FolhaNet                                           [1, 38]                   --
├─Sequential: 1-1                                  [1, 32, 112, 112]         --
│    └─ConvBNReLU: 2-1                             [1, 32, 112, 112]         --
│    │    └─Conv2d: 3-1                            [1, 32, 112, 112]         864
│    │    └─BatchNorm2d: 3-2                       [1, 32, 112, 112]         64
│    │    └─ReLU: 3-3                              [1, 32, 112, 112]         --
│    └─ConvBNReLU: 2-2                             [1, 32, 112, 112]         --
│    │    └─Conv2d: 3-4                            [1, 32, 112, 112]         288
│    │    └─BatchNorm2d: 3-5                       [1, 32, 112, 112]         64
│    │    └─ReLU: 3-6                              [1, 32, 112, 112]         --
│    └─ConvBNReLU: 2-3                             [1, 32, 112, 112]         --
│    │    └─Conv2d: 3-7                            [1, 32, 112, 112]         1,024
│    │    └─BatchNorm2d: 3-8                       [1, 32, 112, 112]         64
│    │    └─ReLU: 3-9                              [1, 32, 112, 112]         --
├─Sequential: 1-2                                  [1, 512, 7, 7]            --
│    └─Sequential: 2-4                             [1, 64, 56, 56]           --
│    │    └─BlocoResidualSeparavel: 3-10           [1, 64, 56, 56]           9,632
│    └─Sequential: 2-5                             [1, 128, 28, 28]          --
│    │    └─BlocoResidualSeparavel: 3-11           [1, 128, 28, 28]          35,648
│    └─Sequential: 2-6                             [1, 256, 14, 14]          --
│    │    └─BlocoResidualSeparavel: 3-12           [1, 256, 14, 14]          136,832
│    └─Sequential: 2-7                             [1, 512, 7, 7]            --
│    │    └─BlocoResidualSeparavel: 3-13           [1, 512, 7, 7]            535,808
├─AdaptiveAvgPool2d: 1-3                           [1, 512, 1, 1]            --
├─Dropout: 1-4                                     [1, 512]                  --
├─Linear: 1-5                                      [1, 38]                   19,494
====================================================================================================
Total params: 739,782
Trainable params: 739,782
Non-trainable params: 0
Total mult-adds (Units.MEGABYTES): 135.16
====================================================================================================
Input size (MB): 0.60
Forward/backward pass size (MB): 46.36
Params size (MB): 2.96
Estimated Total Size (MB): 49.92
====================================================================================================
                          camada saída (C×H×W)  parâmetros
0   tronco.0 (conv 3×3, passo 2)    32×112×112         928
1       tronco.1 (depthwise 3×3)    32×112×112         352
2       tronco.2 (pointwise 1×1)    32×112×112        1088
3  estágio 1, bloco 1 (sep. 3×3)      64×56×56        9632
4  estágio 2, bloco 1 (sep. 3×3)     128×28×28       35648
5  estágio 3, bloco 1 (sep. 3×3)     256×14×14      136832
6  estágio 4, bloco 1 (sep. 3×3)       512×7×7      535808
7         pooling global (média)       512×1×1           0
8                densa + softmax            38       19494
FolhaNet: 739,782 parâmetros (7% da ResNet-18)
Campo receptivo teórico final: 187×187 pixels (salto acumulado = 32); NÃO cobre a imagem inteira (224×224).
Resoluções diferentes também funcionam: [(1, 38), (1, 38), (1, 38)]

### EXP1: Arquiteturas consagradas treinadas do zero
✔ exp1_resnet18_s42 já concluído.
✔ exp1_inception_v3_s42 já concluído.
✔ exp1_vgg16_bn_s42 já concluído.

### EXP2: Arquiteturas consagradas com transferência da ImageNet-1k
✔ exp2_resnet18_s42 já concluído.

======================================================================
▶ exp2_inception_v3_s42 | InceptionV3 | entrada 299 | pesos ImageNet-1k | LR 0.001
======================================================================
↻ Retomando da época 1 (melhor F1 val até agora: 0.0354)
época  2/2 | perda tr 3.8090 val 2.6364 | acc tr 0.2865 val 0.3018 | F1 val 0.0558 ★ | 104s+15s | 3.6 GB
✔ exp2_inception_v3_s42: melhor F1 val = 0.0558 na época 2

======================================================================
▶ exp2_vgg16_bn_s42 | VGG-16 (BN) | entrada 224 | pesos ImageNet-1k | LR 0.001
======================================================================
Downloading: "https://download.pytorch.org/models/vgg16_bn-6c64b313.pth" to C:\Users\Ofinesio/.cache\torch\hub\checkpoints\vgg16_bn-6c64b313.pth
100%|███████████████████████████████████████████████████████████████████████████████| 528M/528M [00:12<00:00, 44.0MB/s]
época  1/2 | perda tr 3.2623 val 2.4700 | acc tr 0.1904 val 0.3644 | F1 val 0.1093 ★ | 136s+87s | 6.2 GB
época  2/2 | perda tr 1.9704 val 1.6637 | acc tr 0.5389 val 0.6442 | F1 val 0.3853 ★ | 132s+20s | 5.9 GB
✔ exp2_vgg16_bn_s42: melhor F1 val = 0.3853 na época 2

### EXP3: Topologia própria treinada do zero

======================================================================
▶ exp3_folhanet_s42 | FolhaNet (própria) | entrada 224 | pesos aleatórios | LR 0.01
======================================================================
época  1/2 | perda tr 3.0884 val 2.5537 | acc tr 0.2066 val 0.3423 | F1 val 0.1179 ★ | 85s+9s | 0.8 GB
época  2/2 | perda tr 2.2547 val 2.0488 | acc tr 0.4206 val 0.4883 | F1 val 0.2330 ★ | 72s+9s | 0.8 GB
✔ exp3_folhanet_s42: melhor F1 val = 0.2330 na época 2

### EXP4: Topologia própria com pré-treino da equipe (Tiny ImageNet)
Baixando Tiny ImageNet: 248MB [01:23, 2.97MB/s]
Extraindo tiny-imagenet-200.zip ...
Tiny ImageNet: 10,000 imagens de treino e 1,000 de validação em 200 classes

======================================================================
▶ pretreino_tiny_folhanet_s42 | FolhaNet | entrada 64 | 200 classes | LR 0.05
======================================================================
época  1/1 | perda tr 5.1647 val 5.4953 | acc tr 0.0180 | top-1 val 0.0280 top-5 0.0810 ★ | 67s
✔ pretreino_tiny_folhanet_s42: melhor top-1 val = 0.0280 na época 1

======================================================================
▶ exp4_folhanet_s42 | FolhaNet (própria) | entrada 224 | pesos Tiny ImageNet (equipe) | LR 0.001
======================================================================
época  1/2 | perda tr 3.4719 val 3.1878 | acc tr 0.1290 val 0.1988 | F1 val 0.0195 ★ | 71s+9s | 0.8 GB
época  2/2 | perda tr 3.0564 val 2.9929 | acc tr 0.2129 val 0.2380 | F1 val 0.0292 ★ | 72s+9s | 0.8 GB
✔ exp4_folhanet_s42: melhor F1 val = 0.0292 na época 2
(venv) PS C:\Users\Ofinesio\CNN> python main.py analise --rapido
PyTorch 2.15.0+cu132 | torchvision 0.29.2+cu132
GPU: NVIDIA GeForce RTX 5070 Laptop GPU
Dispositivo: cuda | AMP: True | workers: 8 | modo rápido: True
Resultados serão salvos em: C:\Users\Ofinesio\CNN\resultados_modo_rapido
Base já disponível em C:\Users\Ofinesio\CNN\dados\PlantVillage-Dataset\raw\color
Imagens encontradas: 54,305 em 38 classes
Calculando hashes: 100%|██████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 54305/54305 [00:11<00:00, 4771.43it/s]
Duplicatas exatas removidas: 21 (incluindo 0 arquivos com rótulos conflitantes)
Total após a limpeza: 54,284 imagens
Culturas de classe única: ['Mirtilo', 'Laranja', 'Framboesa', 'Soja', 'Abóbora']
Partição existente carregada de C:\Users\Ofinesio\CNN\resultados_modo_rapido\particao.csv
           imagens  menor classe  maior classe
treino        3802            11           386
validação      815             2            83
teste          814             2            83
  → A perda de validação ainda caía na última época: sem sinal claro de sobreajuste.
  → A perda de validação ainda caía na última época: sem sinal claro de sobreajuste.
  → A perda de validação ainda caía na última época: sem sinal claro de sobreajuste.
  → A perda de validação ainda caía na última época: sem sinal claro de sobreajuste.
  → A perda de validação ainda caía na última época: sem sinal claro de sobreajuste.
  → A perda de validação ainda caía na última época: sem sinal claro de sobreajuste.
  → A perda de validação ainda caía na última época: sem sinal claro de sobreajuste.
  → A perda de validação ainda caía na última época: sem sinal claro de sobreajuste.
 experimento rede semente lr epocas_treinadas melhor_epoca parada melhor_f1_val tempo_medio_epoca_s tempo_total_min gpu
0 exp1 ResNet-18 42 0.010000 2 2 orçamento 0.3843 70 3 NVIDIA GeForce RTX 5070 Laptop GPU
1 exp1 InceptionV3 42 0.010000 2 2 orçamento 0.0248 106 4 NVIDIA GeForce RTX 5070 Laptop GPU
2 exp1 VGG-16 (BN) 42 0.010000 2 2 orçamento 0.2207 135 5 NVIDIA GeForce RTX 5070 Laptop GPU
3 exp2 ResNet-18 42 0.001000 2 2 orçamento 0.3887 196 7 NVIDIA GeForce RTX 5070 Laptop GPU
4 exp2 InceptionV3 42 0.001000 2 2 orçamento 0.0558 103 4 NVIDIA GeForce RTX 5070 Laptop GPU
5 exp2 VGG-16 (BN) 42 0.001000 2 2 orçamento 0.3853 134 6 NVIDIA GeForce RTX 5070 Laptop GPU
6 exp3 FolhaNet (própria) 42 0.010000 2 2 orçamento 0.2330 79 3 NVIDIA GeForce RTX 5070 Laptop GPU
7 exp4 FolhaNet (própria) 42 0.001000 2 2 orçamento 0.0292 71 3 NVIDIA GeForce RTX 5070 Laptop GPU

Tempo total de GPU: 0.6 h
Análises finais sobre: VAL  (teste ainda bloqueado)
Predições: 100%|████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 8/8 [01:30<00:00, 11.30s/it]
### Métricas de cada execução (★ = modelo final, escolhido pela F1 macro de validação)
 experimento rede semente conjunto acuracia precisao_macro sensibilidade_macro f1_macro auc_macro final
0 exp1 ResNet-18 42 val 0.6098 0.3988 0.4079 0.3843 0.9599
1 exp1 InceptionV3 42 val 0.1583 0.0086 0.0426 0.0143 0.5199
2 exp1 VGG-16 (BN) 42 val 0.4724 0.2243 0.2606 0.2207 0.9185
3 exp2 ResNet-18 42 val 0.6356 0.4564 0.4073 0.3887 0.9522 ★
4 exp2 InceptionV3 42 val 0.3018 0.1069 0.0862 0.0558 0.8796
5 exp2 VGG-16 (BN) 42 val 0.6442 0.4167 0.4129 0.3853 0.9588
6 exp3 FolhaNet (própria) 42 val 0.4883 0.2532 0.2706 0.2330 0.9210
7 exp4 FolhaNet (própria) 42 val 0.2380 0.0191 0.0642 0.0292 0.8482

### Tabela geral por rede: 🏆 melhor rede (maior F1 macro de validação, média das sementes): **ResNet-18** | ★ modelo final (melhor execução individual): **ResNet-18 s42**
 Exp. Rede sementes Acurácia (val) Precisão (val) Sensibilidade (val) F1 macro (val) AUC macro (val)
0 1 ResNet-18 1 0.6098 0.3988 0.4079 0.3843 0.9599
1 1 InceptionV3 1 0.1583 0.0086 0.0426 0.0143 0.5199
2 1 VGG-16 (BN) 1 0.4724 0.2243 0.2606 0.2207 0.9185
3 2 ResNet-18 1 0.6356 0.4564 0.4073 0.3887 0.9522
4 2 InceptionV3 1 0.3018 0.1069 0.0862 0.0558 0.8796
5 2 VGG-16 (BN) 1 0.6442 0.4167 0.4129 0.3853 0.9588
6 3 FolhaNet (própria) 1 0.4883 0.2532 0.2706 0.2330 0.9210
7 4 FolhaNet (própria) 1 0.2380 0.0191 0.0642 0.0292 0.8482


================================================================================
ResNet-18 (exp1, s42), conjunto: val
================================================================================
                                     precision    recall  f1-score   support

                   Maçã: Apple scab     0.0000    0.0000    0.0000        10
                    Maçã: Black rot     0.0000    0.0000    0.0000         9
             Maçã: Cedar apple rust     0.0000    0.0000    0.0000         4
                        Maçã: sadia     0.5789    0.4400    0.5000        25
                     Mirtilo: sadia     0.5000    0.8636    0.6333        22
             Cereja: Powdery mildew     0.7273    0.5000    0.5926        16
                      Cereja: sadia     0.4118    0.5385    0.4667        13
  Milho: Cercospora leaf spot Gray      0.0000    0.0000    0.0000         8
                Milho: Common rust      1.0000    0.8333    0.9091        18
        Milho: Northern Leaf Blight     0.5000    0.4000    0.4444        15
                       Milho: sadia     0.8500    1.0000    0.9189        17
                     Uva: Black rot     0.2500    0.2778    0.2632        18
          Uva: Esca (Black Measles)     0.5200    0.6190    0.5652        21
    Uva: Leaf blight (Isariopsis Le     0.7273    0.5000    0.5926        16
                         Uva: sadia     0.0000    0.0000    0.0000         6
Laranja: Haunglongbing (Citrus gree     0.8539    0.9157    0.8837        83
            Pêssego: Bacterial spot     0.6389    0.6765    0.6571        34
                     Pêssego: sadia     0.0000    0.0000    0.0000         5
           Pimentão: Bacterial spot     0.0000    0.0000    0.0000        15
                    Pimentão: sadia     0.8000    0.1818    0.2963        22
               Batata: Early blight     1.0000    0.3333    0.5000        15
                Batata: Late blight     0.0000    0.0000    0.0000        15
                      Batata: sadia     0.0000    0.0000    0.0000         2
                   Framboesa: sadia     0.0000    0.0000    0.0000         6
                        Soja: sadia     0.7449    0.9605    0.8391        76
            Abóbora: Powdery mildew     0.5652    0.9286    0.7027        28
               Morango: Leaf scorch     0.4103    0.9412    0.5714        17
                     Morango: sadia     0.0000    0.0000    0.0000         7
             Tomate: Bacterial spot     0.7500    0.6562    0.7000        32
               Tomate: Early blight     0.0000    0.0000    0.0000        15
                Tomate: Late blight     0.2727    0.3214    0.2951        28
                  Tomate: Leaf Mold     0.2727    0.2143    0.2400        14
         Tomate: Septoria leaf spot     0.3333    0.5185    0.4058        27
 Tomate: Spider mites Two-spotted s     0.5200    0.5200    0.5200        25
                Tomate: Target Spot     0.5185    0.6667    0.5833        21
 Tomate: Tomato Yellow Leaf Curl Vi     0.6154    0.9000    0.7310        80
        Tomate: Tomato mosaic virus     0.0000    0.0000    0.0000         6
                      Tomate: sadia     0.7917    0.7917    0.7917        24

                           accuracy                         0.6098       815
                          macro avg     0.3988    0.4079    0.3843       815
                       weighted avg     0.5530    0.6098    0.5611       815


================================================================================
InceptionV3 (exp1, s42), conjunto: val
================================================================================
                                     precision    recall  f1-score   support

                   Maçã: Apple scab     0.0000    0.0000    0.0000        10
                    Maçã: Black rot     0.0000    0.0000    0.0000         9
             Maçã: Cedar apple rust     0.0000    0.0000    0.0000         4
                        Maçã: sadia     0.0000    0.0000    0.0000        25
                     Mirtilo: sadia     0.0000    0.0000    0.0000        22
             Cereja: Powdery mildew     0.0000    0.0000    0.0000        16
                      Cereja: sadia     0.0000    0.0000    0.0000        13
  Milho: Cercospora leaf spot Gray      0.0000    0.0000    0.0000         8
                Milho: Common rust      0.0000    0.0000    0.0000        18
        Milho: Northern Leaf Blight     0.0000    0.0000    0.0000        15
                       Milho: sadia     0.0000    0.0000    0.0000        17
                     Uva: Black rot     0.0000    0.0000    0.0000        18
          Uva: Esca (Black Measles)     0.0000    0.0000    0.0000        21
    Uva: Leaf blight (Isariopsis Le     0.0000    0.0000    0.0000        16
                         Uva: sadia     0.0000    0.0000    0.0000         6
Laranja: Haunglongbing (Citrus gree     0.1667    0.8434    0.2783        83
            Pêssego: Bacterial spot     0.0000    0.0000    0.0000        34
                     Pêssego: sadia     0.0000    0.0000    0.0000         5
           Pimentão: Bacterial spot     0.0000    0.0000    0.0000        15
                    Pimentão: sadia     0.0000    0.0000    0.0000        22
               Batata: Early blight     0.0000    0.0000    0.0000        15
                Batata: Late blight     0.0000    0.0000    0.0000        15
                      Batata: sadia     0.0000    0.0000    0.0000         2
                   Framboesa: sadia     0.0000    0.0000    0.0000         6
                        Soja: sadia     0.1586    0.7763    0.2634        76
            Abóbora: Powdery mildew     0.0000    0.0000    0.0000        28
               Morango: Leaf scorch     0.0000    0.0000    0.0000        17
                     Morango: sadia     0.0000    0.0000    0.0000         7
             Tomate: Bacterial spot     0.0000    0.0000    0.0000        32
               Tomate: Early blight     0.0000    0.0000    0.0000        15
                Tomate: Late blight     0.0000    0.0000    0.0000        28
                  Tomate: Leaf Mold     0.0000    0.0000    0.0000        14
         Tomate: Septoria leaf spot     0.0000    0.0000    0.0000        27
 Tomate: Spider mites Two-spotted s     0.0000    0.0000    0.0000        25
                Tomate: Target Spot     0.0000    0.0000    0.0000        21
 Tomate: Tomato Yellow Leaf Curl Vi     0.0000    0.0000    0.0000        80
        Tomate: Tomato mosaic virus     0.0000    0.0000    0.0000         6
                      Tomate: sadia     0.0000    0.0000    0.0000        24

                           accuracy                         0.1583       815
                          macro avg     0.0086    0.0426    0.0143       815
                       weighted avg     0.0318    0.1583    0.0529       815


================================================================================
VGG-16 (BN) (exp1, s42), conjunto: val
================================================================================
                                     precision    recall  f1-score   support

                   Maçã: Apple scab     0.0000    0.0000    0.0000        10
                    Maçã: Black rot     0.0000    0.0000    0.0000         9
             Maçã: Cedar apple rust     0.0000    0.0000    0.0000         4
                        Maçã: sadia     0.2000    0.3200    0.2462        25
                     Mirtilo: sadia     0.5417    0.5909    0.5652        22
             Cereja: Powdery mildew     0.0000    0.0000    0.0000        16
                      Cereja: sadia     0.0000    0.0000    0.0000        13
  Milho: Cercospora leaf spot Gray      0.0000    0.0000    0.0000         8
                Milho: Common rust      0.8182    1.0000    0.9000        18
        Milho: Northern Leaf Blight     0.0000    0.0000    0.0000        15
                       Milho: sadia     0.6471    0.6471    0.6471        17
                     Uva: Black rot     0.0000    0.0000    0.0000        18
          Uva: Esca (Black Measles)     0.1852    0.2381    0.2083        21
    Uva: Leaf blight (Isariopsis Le     0.0000    0.0000    0.0000        16
                         Uva: sadia     0.0000    0.0000    0.0000         6
Laranja: Haunglongbing (Citrus gree     0.8298    0.9398    0.8814        83
            Pêssego: Bacterial spot     0.4737    0.5294    0.5000        34
                     Pêssego: sadia     0.0000    0.0000    0.0000         5
           Pimentão: Bacterial spot     0.0000    0.0000    0.0000        15
                    Pimentão: sadia     0.0000    0.0000    0.0000        22
               Batata: Early blight     1.0000    0.2000    0.3333        15
                Batata: Late blight     0.0000    0.0000    0.0000        15
                      Batata: sadia     0.0000    0.0000    0.0000         2
                   Framboesa: sadia     0.0000    0.0000    0.0000         6
                        Soja: sadia     0.5068    0.9868    0.6696        76
            Abóbora: Powdery mildew     0.2716    0.7857    0.4037        28
               Morango: Leaf scorch     0.4103    0.9412    0.5714        17
                     Morango: sadia     0.0000    0.0000    0.0000         7
             Tomate: Bacterial spot     0.4211    0.2500    0.3137        32
               Tomate: Early blight     0.0000    0.0000    0.0000        15
                Tomate: Late blight     0.2381    0.1786    0.2041        28
                  Tomate: Leaf Mold     0.0000    0.0000    0.0000        14
         Tomate: Septoria leaf spot     0.2000    0.0370    0.0625        27
 Tomate: Spider mites Two-spotted s     0.3226    0.4000    0.3571        25
                Tomate: Target Spot     0.3429    0.5714    0.4286        21
 Tomate: Tomato Yellow Leaf Curl Vi     0.4710    0.9125    0.6213        80
        Tomate: Tomato mosaic virus     0.0000    0.0000    0.0000         6
                      Tomate: sadia     0.6429    0.3750    0.4737        24

                           accuracy                         0.4724       815
                          macro avg     0.2243    0.2606    0.2207       815
                       weighted avg     0.3601    0.4724    0.3849       815


================================================================================
ResNet-18 (exp2, s42), conjunto: val
================================================================================
                                     precision    recall  f1-score   support

                   Maçã: Apple scab     0.0000    0.0000    0.0000        10
                    Maçã: Black rot     0.0000    0.0000    0.0000         9
             Maçã: Cedar apple rust     0.0000    0.0000    0.0000         4
                        Maçã: sadia     0.8947    0.6800    0.7727        25
                     Mirtilo: sadia     0.6207    0.8182    0.7059        22
             Cereja: Powdery mildew     0.0000    0.0000    0.0000        16
                      Cereja: sadia     1.0000    0.3846    0.5556        13
  Milho: Cercospora leaf spot Gray      0.0000    0.0000    0.0000         8
                Milho: Common rust      0.7727    0.9444    0.8500        18
        Milho: Northern Leaf Blight     0.7500    0.2000    0.3158        15
                       Milho: sadia     0.9444    1.0000    0.9714        17
                     Uva: Black rot     0.4074    0.6111    0.4889        18
          Uva: Esca (Black Measles)     0.7308    0.9048    0.8085        21
    Uva: Leaf blight (Isariopsis Le     1.0000    0.2500    0.4000        16
                         Uva: sadia     0.0000    0.0000    0.0000         6
Laranja: Haunglongbing (Citrus gree     0.9432    1.0000    0.9708        83
            Pêssego: Bacterial spot     0.5254    0.9118    0.6667        34
                     Pêssego: sadia     0.0000    0.0000    0.0000         5
           Pimentão: Bacterial spot     0.8333    0.3333    0.4762        15
                    Pimentão: sadia     0.5938    0.8636    0.7037        22
               Batata: Early blight     0.8571    0.4000    0.5455        15
                Batata: Late blight     0.3333    0.0667    0.1111        15
                      Batata: sadia     0.0000    0.0000    0.0000         2
                   Framboesa: sadia     0.0000    0.0000    0.0000         6
                        Soja: sadia     0.7835    1.0000    0.8786        76
            Abóbora: Powdery mildew     0.8000    0.8571    0.8276        28
               Morango: Leaf scorch     0.9167    0.6471    0.7586        17
                     Morango: sadia     0.0000    0.0000    0.0000         7
             Tomate: Bacterial spot     0.3929    0.6875    0.5000        32
               Tomate: Early blight     1.0000    0.0667    0.1250        15
                Tomate: Late blight     0.4167    0.5357    0.4688        28
                  Tomate: Leaf Mold     0.0000    0.0000    0.0000        14
         Tomate: Septoria leaf spot     0.3478    0.2963    0.3200        27
 Tomate: Spider mites Two-spotted s     0.3000    0.7200    0.4235        25
                Tomate: Target Spot     0.2500    0.0476    0.0800        21
 Tomate: Tomato Yellow Leaf Curl Vi     0.6299    1.0000    0.7729        80
        Tomate: Tomato mosaic virus     0.0000    0.0000    0.0000         6
                      Tomate: sadia     0.3000    0.2500    0.2727        24

                           accuracy                         0.6356       815
                          macro avg     0.4564    0.4073    0.3887       815
                       weighted avg     0.5951    0.6356    0.5763       815


================================================================================
InceptionV3 (exp2, s42), conjunto: val
================================================================================
                                     precision    recall  f1-score   support

                   Maçã: Apple scab     0.0000    0.0000    0.0000        10
                    Maçã: Black rot     0.0000    0.0000    0.0000         9
             Maçã: Cedar apple rust     0.0000    0.0000    0.0000         4
                        Maçã: sadia     0.0000    0.0000    0.0000        25
                     Mirtilo: sadia     0.0000    0.0000    0.0000        22
             Cereja: Powdery mildew     0.0000    0.0000    0.0000        16
                      Cereja: sadia     0.0000    0.0000    0.0000        13
  Milho: Cercospora leaf spot Gray      0.0000    0.0000    0.0000         8
                Milho: Common rust      0.0000    0.0000    0.0000        18
        Milho: Northern Leaf Blight     0.0000    0.0000    0.0000        15
                       Milho: sadia     1.0000    0.0588    0.1111        17
                     Uva: Black rot     0.0000    0.0000    0.0000        18
          Uva: Esca (Black Measles)     0.0000    0.0000    0.0000        21
    Uva: Leaf blight (Isariopsis Le     0.0000    0.0000    0.0000        16
                         Uva: sadia     0.0000    0.0000    0.0000         6
Laranja: Haunglongbing (Citrus gree     0.6613    0.9880    0.7923        83
            Pêssego: Bacterial spot     0.8750    0.2059    0.3333        34
                     Pêssego: sadia     0.0000    0.0000    0.0000         5
           Pimentão: Bacterial spot     0.0000    0.0000    0.0000        15
                    Pimentão: sadia     0.0000    0.0000    0.0000        22
               Batata: Early blight     0.0000    0.0000    0.0000        15
                Batata: Late blight     0.0000    0.0000    0.0000        15
                      Batata: sadia     0.0000    0.0000    0.0000         2
                   Framboesa: sadia     0.0000    0.0000    0.0000         6
                        Soja: sadia     0.3555    0.9868    0.5226        76
            Abóbora: Powdery mildew     1.0000    0.0357    0.0690        28
               Morango: Leaf scorch     0.0000    0.0000    0.0000        17
                     Morango: sadia     0.0000    0.0000    0.0000         7
             Tomate: Bacterial spot     0.0000    0.0000    0.0000        32
               Tomate: Early blight     0.0000    0.0000    0.0000        15
                Tomate: Late blight     0.0000    0.0000    0.0000        28
                  Tomate: Leaf Mold     0.0000    0.0000    0.0000        14
         Tomate: Septoria leaf spot     0.0000    0.0000    0.0000        27
 Tomate: Spider mites Two-spotted s     0.0000    0.0000    0.0000        25
                Tomate: Target Spot     0.0000    0.0000    0.0000        21
 Tomate: Tomato Yellow Leaf Curl Vi     0.1702    1.0000    0.2909        80
        Tomate: Tomato mosaic virus     0.0000    0.0000    0.0000         6
                      Tomate: sadia     0.0000    0.0000    0.0000        24

                           accuracy                         0.3018       815
                          macro avg     0.1069    0.0862    0.0558       815
                       weighted avg     0.2089    0.3018    0.1766       815


================================================================================
VGG-16 (BN) (exp2, s42), conjunto: val
================================================================================
                                     precision    recall  f1-score   support

                   Maçã: Apple scab     0.0000    0.0000    0.0000        10
                    Maçã: Black rot     0.0000    0.0000    0.0000         9
             Maçã: Cedar apple rust     0.0000    0.0000    0.0000         4
                        Maçã: sadia     0.7273    0.6400    0.6809        25
                     Mirtilo: sadia     0.6296    0.7727    0.6939        22
             Cereja: Powdery mildew     0.0000    0.0000    0.0000        16
                      Cereja: sadia     0.0000    0.0000    0.0000        13
  Milho: Cercospora leaf spot Gray      0.0000    0.0000    0.0000         8
                Milho: Common rust      0.6923    1.0000    0.8182        18
        Milho: Northern Leaf Blight     0.7500    0.4000    0.5217        15
                       Milho: sadia     0.8947    1.0000    0.9444        17
                     Uva: Black rot     0.7692    0.5556    0.6452        18
          Uva: Esca (Black Measles)     0.6129    0.9048    0.7308        21
    Uva: Leaf blight (Isariopsis Le     0.9286    0.8125    0.8667        16
                         Uva: sadia     0.0000    0.0000    0.0000         6
Laranja: Haunglongbing (Citrus gree     0.9022    1.0000    0.9486        83
            Pêssego: Bacterial spot     0.5789    0.9706    0.7253        34
                     Pêssego: sadia     0.0000    0.0000    0.0000         5
           Pimentão: Bacterial spot     1.0000    0.3333    0.5000        15
                    Pimentão: sadia     0.8077    0.9545    0.8750        22
               Batata: Early blight     1.0000    0.2667    0.4211        15
                Batata: Late blight     0.0000    0.0000    0.0000        15
                      Batata: sadia     0.0000    0.0000    0.0000         2
                   Framboesa: sadia     0.0000    0.0000    0.0000         6
                        Soja: sadia     0.7525    1.0000    0.8588        76
            Abóbora: Powdery mildew     0.9000    0.9643    0.9310        28
               Morango: Leaf scorch     0.8889    0.4706    0.6154        17
                     Morango: sadia     0.0000    0.0000    0.0000         7
             Tomate: Bacterial spot     0.4857    0.5312    0.5075        32
               Tomate: Early blight     0.0000    0.0000    0.0000        15
                Tomate: Late blight     0.4762    0.3571    0.4082        28
                  Tomate: Leaf Mold     0.0000    0.0000    0.0000        14
         Tomate: Septoria leaf spot     0.3462    0.6667    0.4557        27
 Tomate: Spider mites Two-spotted s     0.2895    0.8800    0.4356        25
                Tomate: Target Spot     0.0000    0.0000    0.0000        21
 Tomate: Tomato Yellow Leaf Curl Vi     0.5674    1.0000    0.7240        80
        Tomate: Tomato mosaic virus     0.0000    0.0000    0.0000         6
                      Tomate: sadia     0.8333    0.2083    0.3333        24

                           accuracy                         0.6442       815
                          macro avg     0.4167    0.4129    0.3853       815
                       weighted avg     0.5684    0.6442    0.5727       815


================================================================================
FolhaNet (própria) (exp3, s42), conjunto: val
================================================================================
                                     precision    recall  f1-score   support

                   Maçã: Apple scab     0.0000    0.0000    0.0000        10
                    Maçã: Black rot     0.0000    0.0000    0.0000         9
             Maçã: Cedar apple rust     0.0000    0.0000    0.0000         4
                        Maçã: sadia     0.3143    0.4400    0.3667        25
                     Mirtilo: sadia     0.3902    0.7273    0.5079        22
             Cereja: Powdery mildew     0.0000    0.0000    0.0000        16
                      Cereja: sadia     0.0000    0.0000    0.0000        13
  Milho: Cercospora leaf spot Gray      0.0000    0.0000    0.0000         8
                Milho: Common rust      1.0000    0.9444    0.9714        18
        Milho: Northern Leaf Blight     0.0000    0.0000    0.0000        15
                       Milho: sadia     0.7619    0.9412    0.8421        17
                     Uva: Black rot     0.0000    0.0000    0.0000        18
          Uva: Esca (Black Measles)     1.0000    0.0476    0.0909        21
    Uva: Leaf blight (Isariopsis Le     0.5556    0.3125    0.4000        16
                         Uva: sadia     0.0000    0.0000    0.0000         6
Laranja: Haunglongbing (Citrus gree     0.8523    0.9036    0.8772        83
            Pêssego: Bacterial spot     0.6957    0.4706    0.5614        34
                     Pêssego: sadia     0.0000    0.0000    0.0000         5
           Pimentão: Bacterial spot     0.0000    0.0000    0.0000        15
                    Pimentão: sadia     0.0000    0.0000    0.0000        22
               Batata: Early blight     0.0000    0.0000    0.0000        15
                Batata: Late blight     0.0000    0.0000    0.0000        15
                      Batata: sadia     0.0000    0.0000    0.0000         2
                   Framboesa: sadia     0.0000    0.0000    0.0000         6
                        Soja: sadia     0.5324    0.9737    0.6884        76
            Abóbora: Powdery mildew     0.3651    0.8214    0.5055        28
               Morango: Leaf scorch     0.7143    0.5882    0.6452        17
                     Morango: sadia     0.0000    0.0000    0.0000         7
             Tomate: Bacterial spot     0.5556    0.6250    0.5882        32
               Tomate: Early blight     0.0000    0.0000    0.0000        15
                Tomate: Late blight     0.5000    0.0357    0.0667        28
                  Tomate: Leaf Mold     0.0000    0.0000    0.0000        14
         Tomate: Septoria leaf spot     0.1538    0.2222    0.1818        27
 Tomate: Spider mites Two-spotted s     0.2051    0.3200    0.2500        25
                Tomate: Target Spot     0.0000    0.0000    0.0000        21
 Tomate: Tomato Yellow Leaf Curl Vi     0.3671    0.9500    0.5296        80
        Tomate: Tomato mosaic virus     0.0000    0.0000    0.0000         6
                      Tomate: sadia     0.6571    0.9583    0.7797        24

                           accuracy                         0.4883       815
                          macro avg     0.2532    0.2706    0.2330       815
                       weighted avg     0.3935    0.4883    0.3960       815


================================================================================
FolhaNet (própria) (exp4, s42), conjunto: val
================================================================================
                                     precision    recall  f1-score   support

                   Maçã: Apple scab     0.0000    0.0000    0.0000        10
                    Maçã: Black rot     0.0000    0.0000    0.0000         9
             Maçã: Cedar apple rust     0.0000    0.0000    0.0000         4
                        Maçã: sadia     0.0000    0.0000    0.0000        25
                     Mirtilo: sadia     0.0000    0.0000    0.0000        22
             Cereja: Powdery mildew     0.0000    0.0000    0.0000        16
                      Cereja: sadia     0.0000    0.0000    0.0000        13
  Milho: Cercospora leaf spot Gray      0.0000    0.0000    0.0000         8
                Milho: Common rust      0.0000    0.0000    0.0000        18
        Milho: Northern Leaf Blight     0.0000    0.0000    0.0000        15
                       Milho: sadia     0.0000    0.0000    0.0000        17
                     Uva: Black rot     0.0000    0.0000    0.0000        18
          Uva: Esca (Black Measles)     0.0000    0.0000    0.0000        21
    Uva: Leaf blight (Isariopsis Le     0.0000    0.0000    0.0000        16
                         Uva: sadia     0.0000    0.0000    0.0000         6
Laranja: Haunglongbing (Citrus gree     0.3522    0.9759    0.5176        83
            Pêssego: Bacterial spot     0.0000    0.0000    0.0000        34
                     Pêssego: sadia     0.0000    0.0000    0.0000         5
           Pimentão: Bacterial spot     0.0000    0.0000    0.0000        15
                    Pimentão: sadia     0.0000    0.0000    0.0000        22
               Batata: Early blight     0.0000    0.0000    0.0000        15
                Batata: Late blight     0.0000    0.0000    0.0000        15
                      Batata: sadia     0.0000    0.0000    0.0000         2
                   Framboesa: sadia     0.0000    0.0000    0.0000         6
                        Soja: sadia     0.2123    1.0000    0.3502        76
            Abóbora: Powdery mildew     0.0000    0.0000    0.0000        28
               Morango: Leaf scorch     0.0000    0.0000    0.0000        17
                     Morango: sadia     0.0000    0.0000    0.0000         7
             Tomate: Bacterial spot     0.0000    0.0000    0.0000        32
               Tomate: Early blight     0.0000    0.0000    0.0000        15
                Tomate: Late blight     0.0000    0.0000    0.0000        28
                  Tomate: Leaf Mold     0.0000    0.0000    0.0000        14
         Tomate: Septoria leaf spot     0.0000    0.0000    0.0000        27
 Tomate: Spider mites Two-spotted s     0.0000    0.0000    0.0000        25
                Tomate: Target Spot     0.0000    0.0000    0.0000        21
 Tomate: Tomato Yellow Leaf Curl Vi     0.1630    0.4625    0.2410        80
        Tomate: Tomato mosaic virus     0.0000    0.0000    0.0000         6
                      Tomate: sadia     0.0000    0.0000    0.0000        24

                           accuracy                         0.2380       815
                          macro avg     0.0191    0.0642    0.0292       815
                       weighted avg     0.0717    0.2380    0.1090       815

### A2: valor da transferência de aprendizado (pré-treinada − do zero)
 Rede comparação sementes F1 val (do zero) F1 val (pré-treinada) ganho F1 val redução do erro (1-F1) val F1 val época 1 (do zero) épocas até 99% da melhor F1 (do zero) melhor época (do zero) F1 val época 1 (pré-treinada) épocas até 99% da melhor F1 (pré-treinada) melhor época (pré-treinada)
0 ResNet-18 exp1 → exp2 1 × 1 0.3843 0.3887 +0.0044 0.7% 0.1437 2.0 2.0 0.1364 2.0 2.0
1 InceptionV3 exp1 → exp2 1 × 1 0.0143 0.0558 +0.0415 4.2% 0.0151 2.0 2.0 0.0354 2.0 2.0
2 VGG-16 (BN) exp1 → exp2 1 × 1 0.2207 0.3853 +0.1646 21.1% 0.0712 2.0 2.0 0.1093 2.0 2.0
3 FolhaNet (própria) exp3 → exp4 1 × 1 0.2330 0.0292 -0.2038 -26.6% 0.1179 2.0 2.0 0.0195 2.0 2.0

### A2: McNemar do zero × pré-treinada, semente 42, conjunto val ⚠ ainda na VALIDAÇÃO: o protocolo pede o TESTE (LIBERAR_TESTE = True)
 Rede conjunto A B A certo, B errado (b) A errado, B certo (c) estatística p-valor conclusão (α = 5%)
0 ResNet-18 val exp1_resnet18_s42 exp2_resnet18_s42 86 107 2.073 0.15 sem evidência de diferença
1 InceptionV3 val exp1_inception_v3_s42 exp2_inception_v3_s42 2 119 111.207 5.331e-26 diferença significativa
2 VGG-16 (BN) val exp1_vgg16_bn_s42 exp2_vgg16_bn_s42 42 182 86.254 1.582e-20 diferença significativa
3 FolhaNet (própria) val exp3_folhanet_s42 exp4_folhanet_s42 212 8 187.314 1.227e-42 diferença significativa

  ResNet-18            ganho F1 (val) = +0.0044 | melhor época: 2.0 → 2.0 | F1 val na época 1: 0.1437 → 0.1364
  InceptionV3          ganho F1 (val) = +0.0415 | melhor época: 2.0 → 2.0 | F1 val na época 1: 0.0151 → 0.0354
  VGG-16 (BN)          ganho F1 (val) = +0.1646 | melhor época: 2.0 → 2.0 | F1 val na época 1: 0.0712 → 0.1093
  FolhaNet (própria)   ganho F1 (val) = -0.2038 | melhor época: 2.0 → 2.0 | F1 val na época 1: 0.1179 → 0.0195
 Rede parâmetros (M) entrada tempo/época treino (s) memória GPU treino (GB) F1 macro (val) predição 1000 imgs GPU (s) predição 1000 imgs CPU (s, extrap.)
0 ResNet-18 11.196 224 133.287 0.885 0.386 0.186 45.779
1 InceptionV3 24.450 299 104.564 3.618 0.035 0.794 141.253
2 VGG-16 (BN) 134.425 224 134.178 6.173 0.303 1.334 289.155
3 FolhaNet (própria) 0.740 224 75.021 0.770 0.131 0.139 5.836

### EXP1: melhor execução = ResNet-18 (s42), conjunto val, ordenado pela F1 (piores primeiro)
 classe cultura suporte VP FP FN VN precisão sensibilidade F1 AUC
0 Maçã: Apple scab Maçã 10 0 0 10 805 0.0000 0.0000 0.0000 0.96273
1 Maçã: Black rot Maçã 9 0 0 9 806 0.0000 0.0000 0.0000 0.94665
2 Maçã: Cedar apple rust Maçã 4 0 0 4 811 0.0000 0.0000 0.0000 0.95037
7 Milho: Cercospora leaf spot Gray  Milho 8 0 0 8 807 0.0000 0.0000 0.0000 0.97677
14 Uva: sadia Uva 6 0 0 6 809 0.0000 0.0000 0.0000 0.98578
22 Batata: sadia Batata 2 0 0 2 813 0.0000 0.0000 0.0000 0.91144
18 Pimentão: Bacterial spot Pimentão 15 0 1 15 799 0.0000 0.0000 0.0000 0.88592
17 Pêssego: sadia Pêssego 5 0 0 5 810 0.0000 0.0000 0.0000 0.96222
21 Batata: Late blight Batata 15 0 1 15 799 0.0000 0.0000 0.0000 0.97192
29 Tomate: Early blight Tomate 15 0 0 15 800 0.0000 0.0000 0.0000 0.83517
27 Morango: sadia Morango 7 0 0 7 808 0.0000 0.0000 0.0000 0.98108
23 Framboesa: sadia Framboesa 6 0 0 6 809 0.0000 0.0000 0.0000 0.91162
36 Tomate: Tomato mosaic virus Tomate 6 0 0 6 809 0.0000 0.0000 0.0000 0.94211
31 Tomate: Leaf Mold Tomate 14 3 8 11 793 0.2727 0.2143 0.2400 0.92652
11 Uva: Black rot Uva 18 5 15 13 782 0.2500 0.2778 0.2632 0.93720
30 Tomate: Late blight Tomate 28 9 24 19 763 0.2727 0.3214 0.2951 0.88723
19 Pimentão: sadia Pimentão 22 4 1 18 792 0.8000 0.1818 0.2963 0.94486
32 Tomate: Septoria leaf spot Tomate 27 14 28 13 760 0.3333 0.5185 0.4058 0.92259
9 Milho: Northern Leaf Blight Milho 15 6 6 9 794 0.5000 0.4000 0.4444 0.97867
6 Cereja: sadia Cereja 13 7 10 6 792 0.4118 0.5385 0.4667 0.98274
20 Batata: Early blight Batata 15 5 0 10 800 1.0000 0.3333 0.5000 0.99125
3 Maçã: sadia Maçã 25 11 8 14 782 0.5789 0.4400 0.5000 0.94466
33 Tomate: Spider mites Two-spotted s Tomate 25 13 12 12 778 0.5200 0.5200 0.5200 0.97752
12 Uva: Esca (Black Measles) Uva 21 13 12 8 782 0.5200 0.6190 0.5652 0.95562
26 Morango: Leaf scorch Morango 17 16 23 1 775 0.4103 0.9412 0.5714 0.98946
34 Tomate: Target Spot Tomate 21 14 13 7 781 0.5185 0.6667 0.5833 0.96546
5 Cereja: Powdery mildew Cereja 16 8 3 8 796 0.7273 0.5000 0.5926 0.97763
13 Uva: Leaf blight (Isariopsis Le Uva 16 8 3 8 796 0.7273 0.5000 0.5926 0.99085
4 Mirtilo: sadia Mirtilo 22 19 19 3 774 0.5000 0.8636 0.6333 0.98487
16 Pêssego: Bacterial spot Pêssego 34 23 13 11 768 0.6389 0.6765 0.6571 0.96321
28 Tomate: Bacterial spot Tomate 32 21 7 11 776 0.7500 0.6562 0.7000 0.97422
25 Abóbora: Powdery mildew Abóbora 28 26 20 2 767 0.5652 0.9286 0.7027 0.99210
35 Tomate: Tomato Yellow Leaf Curl Vi Tomate 80 72 45 8 690 0.6154 0.9000 0.7310 0.97954
37 Tomate: sadia Tomate 24 19 5 5 786 0.7917 0.7917 0.7917 0.99889
24 Soja: sadia Soja 76 73 25 3 714 0.7449 0.9605 0.8391 0.99681
15 Laranja: Haunglongbing (Citrus gree Laranja 83 76 13 7 719 0.8539 0.9157 0.8837 0.99424
8 Milho: Common rust  Milho 18 15 0 3 797 1.0000 0.8333 0.9091 0.99658
10 Milho: sadia Milho 17 17 3 0 795 0.8500 1.0000 0.9189 0.99985

### EXP2: melhor execução = ResNet-18 (s42), conjunto val, ordenado pela F1 (piores primeiro)
 classe cultura suporte VP FP FN VN precisão sensibilidade F1 AUC
0 Maçã: Apple scab Maçã 10 0 0 10 805 0.0000 0.0000 0.0000 0.87180
1 Maçã: Black rot Maçã 9 0 0 9 806 0.0000 0.0000 0.0000 0.99228
2 Maçã: Cedar apple rust Maçã 4 0 0 4 811 0.0000 0.0000 0.0000 0.89642
5 Cereja: Powdery mildew Cereja 16 0 0 16 799 0.0000 0.0000 0.0000 0.97614
7 Milho: Cercospora leaf spot Gray  Milho 8 0 0 8 807 0.0000 0.0000 0.0000 0.97336
14 Uva: sadia Uva 6 0 0 6 809 0.0000 0.0000 0.0000 0.97569
23 Framboesa: sadia Framboesa 6 0 0 6 809 0.0000 0.0000 0.0000 0.97651
17 Pêssego: sadia Pêssego 5 0 0 5 810 0.0000 0.0000 0.0000 0.94000
27 Morango: sadia Morango 7 0 0 7 808 0.0000 0.0000 0.0000 0.97507
22 Batata: sadia Batata 2 0 0 2 813 0.0000 0.0000 0.0000 0.61009
31 Tomate: Leaf Mold Tomate 14 0 0 14 801 0.0000 0.0000 0.0000 0.85696
36 Tomate: Tomato mosaic virus Tomate 6 0 0 6 809 0.0000 0.0000 0.0000 0.80346
34 Tomate: Target Spot Tomate 21 1 3 20 791 0.2500 0.0476 0.0800 0.92689
21 Batata: Late blight Batata 15 1 2 14 798 0.3333 0.0667 0.1111 0.94175
29 Tomate: Early blight Tomate 15 1 0 14 800 1.0000 0.0667 0.1250 0.92317
37 Tomate: sadia Tomate 24 6 14 18 777 0.3000 0.2500 0.2727 0.96181
9 Milho: Northern Leaf Blight Milho 15 3 1 12 799 0.7500 0.2000 0.3158 0.99267
32 Tomate: Septoria leaf spot Tomate 27 8 15 19 773 0.3478 0.2963 0.3200 0.88259
13 Uva: Leaf blight (Isariopsis Le Uva 16 4 0 12 799 1.0000 0.2500 0.4000 0.98655
33 Tomate: Spider mites Two-spotted s Tomate 25 18 42 7 748 0.3000 0.7200 0.4235 0.97767
30 Tomate: Late blight Tomate 28 15 21 13 766 0.4167 0.5357 0.4688 0.89404
18 Pimentão: Bacterial spot Pimentão 15 5 1 10 799 0.8333 0.3333 0.4762 0.98108
11 Uva: Black rot Uva 18 11 16 7 781 0.4074 0.6111 0.4889 0.98285
28 Tomate: Bacterial spot Tomate 32 22 34 10 749 0.3929 0.6875 0.5000 0.96783
20 Batata: Early blight Batata 15 6 1 9 799 0.8571 0.4000 0.5455 0.98483
6 Cereja: sadia Cereja 13 5 0 8 802 1.0000 0.3846 0.5556 0.99741
16 Pêssego: Bacterial spot Pêssego 34 31 28 3 753 0.5254 0.9118 0.6667 0.98787
19 Pimentão: sadia Pimentão 22 19 13 3 780 0.5938 0.8636 0.7037 0.98963
4 Mirtilo: sadia Mirtilo 22 18 11 4 782 0.6207 0.8182 0.7059 0.99874
26 Morango: Leaf scorch Morango 17 11 1 6 797 0.9167 0.6471 0.7586 0.98821
3 Maçã: sadia Maçã 25 17 2 8 788 0.8947 0.6800 0.7727 0.98167
35 Tomate: Tomato Yellow Leaf Curl Vi Tomate 80 80 47 0 688 0.6299 1.0000 0.7729 0.99741
12 Uva: Esca (Black Measles) Uva 21 19 7 2 787 0.7308 0.9048 0.8085 0.99544
25 Abóbora: Powdery mildew Abóbora 28 24 6 4 781 0.8000 0.8571 0.8276 0.99687
8 Milho: Common rust  Milho 18 17 5 1 792 0.7727 0.9444 0.8500 0.99951
24 Soja: sadia Soja 76 76 21 0 718 0.7835 1.0000 0.8786 0.99955
15 Laranja: Haunglongbing (Citrus gree Laranja 83 83 5 0 727 0.9432 1.0000 0.9708 1.00000
10 Milho: sadia Milho 17 17 1 0 797 0.9444 1.0000 0.9714 1.00000

### EXP3: melhor execução = FolhaNet (própria) (s42), conjunto val, ordenado pela F1 (piores primeiro)
 classe cultura suporte VP FP FN VN precisão sensibilidade F1 AUC
0 Maçã: Apple scab Maçã 10 0 0 10 805 0.0000 0.0000 0.0000 0.88758
1 Maçã: Black rot Maçã 9 0 0 9 806 0.0000 0.0000 0.0000 0.82506
2 Maçã: Cedar apple rust Maçã 4 0 0 4 811 0.0000 0.0000 0.0000 0.89211
5 Cereja: Powdery mildew Cereja 16 0 0 16 799 0.0000 0.0000 0.0000 0.97825
7 Milho: Cercospora leaf spot Gray  Milho 8 0 0 8 807 0.0000 0.0000 0.0000 0.94037
6 Cereja: sadia Cereja 13 0 0 13 802 0.0000 0.0000 0.0000 0.97516
11 Uva: Black rot Uva 18 0 0 18 797 0.0000 0.0000 0.0000 0.83884
9 Milho: Northern Leaf Blight Milho 15 0 0 15 800 0.0000 0.0000 0.0000 0.93892
14 Uva: sadia Uva 6 0 0 6 809 0.0000 0.0000 0.0000 0.98929
23 Framboesa: sadia Framboesa 6 0 0 6 809 0.0000 0.0000 0.0000 0.96745
21 Batata: Late blight Batata 15 0 0 15 800 0.0000 0.0000 0.0000 0.83417
22 Batata: sadia Batata 2 0 0 2 813 0.0000 0.0000 0.0000 0.84010
20 Batata: Early blight Batata 15 0 0 15 800 0.0000 0.0000 0.0000 0.98008
19 Pimentão: sadia Pimentão 22 0 6 22 787 0.0000 0.0000 0.0000 0.87453
18 Pimentão: Bacterial spot Pimentão 15 0 0 15 800 0.0000 0.0000 0.0000 0.87483
17 Pêssego: sadia Pêssego 5 0 0 5 810 0.0000 0.0000 0.0000 0.93333
31 Tomate: Leaf Mold Tomate 14 0 0 14 801 0.0000 0.0000 0.0000 0.73908
29 Tomate: Early blight Tomate 15 0 0 15 800 0.0000 0.0000 0.0000 0.79642
27 Morango: sadia Morango 7 0 0 7 808 0.0000 0.0000 0.0000 0.95050
34 Tomate: Target Spot Tomate 21 0 0 21 794 0.0000 0.0000 0.0000 0.94728
36 Tomate: Tomato mosaic virus Tomate 6 0 0 6 809 0.0000 0.0000 0.0000 0.86424
30 Tomate: Late blight Tomate 28 1 1 27 786 0.5000 0.0357 0.0667 0.82343
12 Uva: Esca (Black Measles) Uva 21 1 0 20 794 1.0000 0.0476 0.0909 0.92024
32 Tomate: Septoria leaf spot Tomate 27 6 33 21 755 0.1538 0.2222 0.1818 0.82092
33 Tomate: Spider mites Two-spotted s Tomate 25 8 31 17 759 0.2051 0.3200 0.2500 0.96400
3 Maçã: sadia Maçã 25 11 24 14 766 0.3143 0.4400 0.3667 0.89529
13 Uva: Leaf blight (Isariopsis Le Uva 16 5 4 11 795 0.5556 0.3125 0.4000 0.98318
25 Abóbora: Powdery mildew Abóbora 28 23 40 5 747 0.3651 0.8214 0.5055 0.97636
4 Mirtilo: sadia Mirtilo 22 16 25 6 768 0.3902 0.7273 0.5079 0.96481
35 Tomate: Tomato Yellow Leaf Curl Vi Tomate 80 76 131 4 604 0.3671 0.9500 0.5296 0.95286
16 Pêssego: Bacterial spot Pêssego 34 16 7 18 774 0.6957 0.4706 0.5614 0.92811
28 Tomate: Bacterial spot Tomate 32 20 16 12 767 0.5556 0.6250 0.5882 0.94369
26 Morango: Leaf scorch Morango 17 10 4 7 794 0.7143 0.5882 0.6452 0.98850
24 Soja: sadia Soja 76 74 65 2 674 0.5324 0.9737 0.6884 0.98565
37 Tomate: sadia Tomate 24 23 12 1 779 0.6571 0.9583 0.7797 0.99352
10 Milho: sadia Milho 17 16 5 1 793 0.7619 0.9412 0.8421 0.99749
15 Laranja: Haunglongbing (Citrus gree Laranja 83 75 13 8 719 0.8523 0.9036 0.8772 0.99240
8 Milho: Common rust  Milho 18 17 0 1 797 1.0000 0.9444 0.9714 1.00000

### EXP4: melhor execução = FolhaNet (própria) (s42), conjunto val, ordenado pela F1 (piores primeiro)
 classe cultura suporte VP FP FN VN precisão sensibilidade F1 AUC
0 Maçã: Apple scab Maçã 10 0 0 10 805 0.0000 0.0000 0.0000 0.85540
1 Maçã: Black rot Maçã 9 0 0 9 806 0.0000 0.0000 0.0000 0.80783
2 Maçã: Cedar apple rust Maçã 4 0 0 4 811 0.0000 0.0000 0.0000 0.64673
3 Maçã: sadia Maçã 25 0 0 25 790 0.0000 0.0000 0.0000 0.82957
4 Mirtilo: sadia Mirtilo 22 0 0 22 793 0.0000 0.0000 0.0000 0.94365
5 Cereja: Powdery mildew Cereja 16 0 0 16 799 0.0000 0.0000 0.0000 0.92772
6 Cereja: sadia Cereja 13 0 0 13 802 0.0000 0.0000 0.0000 0.75715
7 Milho: Cercospora leaf spot Gray  Milho 8 0 0 8 807 0.0000 0.0000 0.0000 0.91558
8 Milho: Common rust  Milho 18 0 0 18 797 0.0000 0.0000 0.0000 0.98529
9 Milho: Northern Leaf Blight Milho 15 0 0 15 800 0.0000 0.0000 0.0000 0.68733
10 Milho: sadia Milho 17 0 0 17 798 0.0000 0.0000 0.0000 0.98629
11 Uva: Black rot Uva 18 0 0 18 797 0.0000 0.0000 0.0000 0.84156
12 Uva: Esca (Black Measles) Uva 21 0 0 21 794 0.0000 0.0000 0.0000 0.86800
13 Uva: Leaf blight (Isariopsis Le Uva 16 0 0 16 799 0.0000 0.0000 0.0000 0.89620
14 Uva: sadia Uva 6 0 0 6 809 0.0000 0.0000 0.0000 0.69098
16 Pêssego: Bacterial spot Pêssego 34 0 0 34 781 0.0000 0.0000 0.0000 0.86153
25 Abóbora: Powdery mildew Abóbora 28 0 0 28 787 0.0000 0.0000 0.0000 0.95262
17 Pêssego: sadia Pêssego 5 0 0 5 810 0.0000 0.0000 0.0000 0.90198
18 Pimentão: Bacterial spot Pimentão 15 0 0 15 800 0.0000 0.0000 0.0000 0.85258
19 Pimentão: sadia Pimentão 22 0 0 22 793 0.0000 0.0000 0.0000 0.76740
20 Batata: Early blight Batata 15 0 0 15 800 0.0000 0.0000 0.0000 0.97767
21 Batata: Late blight Batata 15 0 0 15 800 0.0000 0.0000 0.0000 0.77650
22 Batata: sadia Batata 2 0 0 2 813 0.0000 0.0000 0.0000 0.83825
23 Framboesa: sadia Framboesa 6 0 0 6 809 0.0000 0.0000 0.0000 0.57829
30 Tomate: Late blight Tomate 28 0 0 28 787 0.0000 0.0000 0.0000 0.73652
26 Morango: Leaf scorch Morango 17 0 0 17 798 0.0000 0.0000 0.0000 0.92599
27 Morango: sadia Morango 7 0 0 7 808 0.0000 0.0000 0.0000 0.84583
28 Tomate: Bacterial spot Tomate 32 0 0 32 783 0.0000 0.0000 0.0000 0.90765
31 Tomate: Leaf Mold Tomate 14 0 0 14 801 0.0000 0.0000 0.0000 0.84189
29 Tomate: Early blight Tomate 15 0 0 15 800 0.0000 0.0000 0.0000 0.67717
33 Tomate: Spider mites Two-spotted s Tomate 25 0 0 25 790 0.0000 0.0000 0.0000 0.91322
32 Tomate: Septoria leaf spot Tomate 27 0 0 27 788 0.0000 0.0000 0.0000 0.77585
37 Tomate: sadia Tomate 24 0 0 24 791 0.0000 0.0000 0.0000 0.97972
36 Tomate: Tomato mosaic virus Tomate 6 0 0 6 809 0.0000 0.0000 0.0000 0.81479
34 Tomate: Target Spot Tomate 21 0 0 21 794 0.0000 0.0000 0.0000 0.92083
35 Tomate: Tomato Yellow Leaf Curl Vi Tomate 80 37 190 43 545 0.1630 0.4625 0.2410 0.83524
24 Soja: sadia Soja 76 76 282 0 457 0.2123 1.0000 0.3502 0.94874
15 Laranja: Haunglongbing (Citrus gree Laranja 83 81 149 2 583 0.3522 0.9759 0.5176 0.96116

## 🏆 Modelo final: **ResNet-18** (exp2, semente 42), F1 macro de validação = 0.3887
### 10 pares mais confundidos (modelo final)
 real predita n_erros % da classe real tipo
0 Tomate: sadia Tomate: Spider mites Two-spotted s 15 62.50% mesma cultura: doença × sadia
1 Tomate: Target Spot Tomate: Spider mites Two-spotted s 10 47.62% mesma cultura: doença × doença
2 Tomate: Early blight Tomate: Tomato Yellow Leaf Curl Vi 8 53.33% mesma cultura: doença × doença
3 Batata: Late blight Tomate: Late blight 7 46.67% entre culturas
4 Tomate: Septoria leaf spot Pêssego: Bacterial spot 6 22.22% entre culturas
5 Maçã: sadia Soja: sadia 5 20.00% entre culturas
6 Milho: Northern Leaf Blight Tomate: Bacterial spot 5 33.33% entre culturas
7 Cereja: Powdery mildew Mirtilo: sadia 5 31.25% entre culturas
8 Cereja: sadia Soja: sadia 5 38.46% entre culturas
9 Tomate: Spider mites Two-spotted s Tomate: Tomato Yellow Leaf Curl Vi 5 20.00% mesma cultura: doença × doença

**Total de erros: 297 em 815 imagens**
### F1 por grupo de culturas
 experimento rede grupo nº classes F1 média F1 mínima sensibilidade média
0 exp1 ResNet-18 classe única (espécie basta) 5 0.6118 0.0000 0.7337
1 exp1 ResNet-18 várias condições (sintoma) 33 0.3498 0.0000 0.3585
2 exp2 ResNet-18 classe única (espécie basta) 5 0.6766 0.0000 0.7351
3 exp2 ResNet-18 várias condições (sintoma) 33 0.3451 0.0000 0.3576
4 exp3 FolhaNet (própria) classe única (espécie basta) 5 0.5158 0.0000 0.6852
5 exp3 FolhaNet (própria) várias condições (sintoma) 33 0.1901 0.0000 0.2078
6 exp4 FolhaNet (própria) classe única (espécie basta) 5 0.1736 0.0000 0.3952
7 exp4 FolhaNet (própria) várias condições (sintoma) 33 0.0073 0.0000 0.0140

### Culturas com várias condições: erro de cultura × erro de sintoma
 experimento rede imagens (várias condições) erros erros de CULTURA erros de SINTOMA (cultura certa) acurácia da cultura acurácia da condição
0 exp1 ResNet-18 600 297 229 68 0.6183 0.5050
1 exp2 ResNet-18 600 283 151 132 0.7483 0.5283
2 exp3 FolhaNet (própria) 600 390 308 82 0.4867 0.3500
3 exp4 FolhaNet (própria) 600 563 497 66 0.1717 0.0617

 A B A certo, B errado (b) A errado, B certo (c) estatística p-valor conclusão (α = 5%)
0 exp1_resnet18_s42 exp3_folhanet_s42 124 25 64.456 9.869e-16 diferença significativa
1 exp1_inception_v3_s42 exp3_folhanet_s42 7 276 253.795 3.865e-57 diferença significativa
2 exp1_vgg16_bn_s42 exp3_folhanet_s42 52 65 1.231 0.2673 sem evidência de diferença


## 🏆 Modelo final: ResNet-18 (EXP2, semente 42)

| | Validação | Val |
|---|---|---|
| Acurácia | 0.6356 | 0.6356 |
| Precisão macro | 0.4564 | 0.4564 |
| **Sensibilidade macro** | 0.4073 | 0.4073 |
| **F1 macro** | **0.3887** | **0.3887** |
| AUC macro | 0.95221 | 0.95221 |

* Escolhido pela **F1 macro de validação** entre 8 execuções; melhor época = 2 de 2 treinadas.
* Tamanho: 11.20 M parâmetros; entrada 224×224.
* Classe mais difícil: **Maçã: Apple scab** (F1 = 0.0000).
* Erros: 297 no total, sendo 165 entre culturas.

Todos os artefatos (tabelas .csv, figuras .png, históricos e partição) estão em: C:\Users\Ofinesio\CNN\resultados_modo_rapido
(venv) PS C:\Users\Ofinesio\CNN> python main.py treino
PyTorch 2.15.0+cu132 | torchvision 0.29.2+cu132
GPU: NVIDIA GeForce RTX 5070 Laptop GPU
Dispositivo: cuda | AMP: True | workers: 8 | modo rápido: False
Resultados serão salvos em: C:\Users\Ofinesio\CNN\resultados
Base já disponível em C:\Users\Ofinesio\CNN\dados\PlantVillage-Dataset\raw\color
Imagens encontradas: 54,305 em 38 classes
Calculando hashes: 100%|█████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 54305/54305 [00:03<00:00, 14641.45it/s]
Duplicatas exatas removidas: 21 (incluindo 0 arquivos com rótulos conflitantes)
Total após a limpeza: 54,284 imagens
Culturas de classe única: ['Mirtilo', 'Laranja', 'Framboesa', 'Soja', 'Abóbora']
Partição existente carregada de C:\Users\Ofinesio\CNN\resultados\particao.csv
           imagens  menor classe  maior classe
treino       37998           106          3855
validação     8143            23           826
teste         8143            23           826

======================================================================
▶ buscaLR0.003_resnet18_s42 | ResNet-18 | entrada 224 | pesos aleatórios | LR 0.003
======================================================================
época  1/5 | perda tr 2.5453 val 1.4408 | acc tr 0.3413 val 0.6083 | F1 val 0.3752 ★ | 173s+64s | 1.3 GB
época  2/5 | perda tr 1.1222 val 1.4554 | acc tr 0.6718 val 0.6003 | F1 val 0.5331 ★ | 172s+66s | 0.9 GB
época  3/5 | perda tr 0.5824 val 0.5692 | acc tr 0.8206 val 0.8138 | F1 val 0.7572 ★ | 172s+63s | 0.9 GB
época  4/5 | perda tr 0.3581 val 0.2323 | acc tr 0.8892 val 0.9294 | F1 val 0.9035 ★ | 171s+63s | 0.9 GB
época  5/5 | perda tr 0.2590 val 0.1810 | acc tr 0.9239 val 0.9484 | F1 val 0.9238 ★ | 172s+65s | 0.9 GB
✔ buscaLR0.003_resnet18_s42: melhor F1 val = 0.9238 na época 5

======================================================================
▶ buscaLR0.01_resnet18_s42 | ResNet-18 | entrada 224 | pesos aleatórios | LR 0.01
======================================================================
época  1/5 | perda tr 1.9837 val 1.1484 | acc tr 0.4656 val 0.6507 | F1 val 0.4961 ★ | 172s+63s | 0.9 GB
época  2/5 | perda tr 0.7087 val 0.8123 | acc tr 0.7790 val 0.7487 | F1 val 0.6970 ★ | 171s+67s | 0.9 GB
época  3/5 | perda tr 0.3854 val 0.4166 | acc tr 0.8761 val 0.8599 | F1 val 0.8106 ★ | 173s+65s | 0.9 GB
época  4/5 | perda tr 0.1964 val 0.1072 | acc tr 0.9351 val 0.9651 | F1 val 0.9510 ★ | 171s+63s | 0.9 GB
época  5/5 | perda tr 0.1109 val 0.0737 | acc tr 0.9654 val 0.9792 | F1 val 0.9682 ★ | 171s+65s | 0.9 GB
✔ buscaLR0.01_resnet18_s42: melhor F1 val = 0.9682 na época 5

======================================================================
▶ buscaLR0.03_resnet18_s42 | ResNet-18 | entrada 224 | pesos aleatórios | LR 0.03
======================================================================
época  1/5 | perda tr 1.5889 val 1.1167 | acc tr 0.5554 val 0.6775 | F1 val 0.5282 ★ | 172s+65s | 0.9 GB
época  2/5 | perda tr 0.6352 val 1.8858 | acc tr 0.8032 val 0.5519 | F1 val 0.5477 ★ | 171s+62s | 0.9 GB
época  3/5 | perda tr 0.3418 val 0.2221 | acc tr 0.8898 val 0.9289 | F1 val 0.9019 ★ | 171s+66s | 0.9 GB
época  4/5 | perda tr 0.1520 val 0.0884 | acc tr 0.9501 val 0.9718 | F1 val 0.9586 ★ | 171s+65s | 0.9 GB
época  5/5 | perda tr 0.0766 val 0.0532 | acc tr 0.9758 val 0.9851 | F1 val 0.9765 ★ | 171s+64s | 0.9 GB
✔ buscaLR0.03_resnet18_s42: melhor F1 val = 0.9765 na época 5
      lr  melhor_f1_val
0  0.003       0.923815
1  0.010       0.968205
2  0.030       0.976455
LR (treino do zero) escolhida: 0.03

======================================================================
▶ buscaLR_ajuste0.0003_resnet18_s42 | ResNet-18 | entrada 224 | pesos ImageNet-1k | LR 0.0003
======================================================================
época  1/5 | perda tr 3.0208 val 2.0114 | acc tr 0.2495 val 0.5347 | F1 val 0.2844 ★ | 172s+63s | 0.9 GB
época  2/5 | perda tr 1.2962 val 0.6512 | acc tr 0.7353 val 0.8666 | F1 val 0.7329 ★ | 172s+67s | 0.9 GB
época  3/5 | perda tr 0.4942 val 0.3083 | acc tr 0.9048 val 0.9359 | F1 val 0.8756 ★ | 172s+66s | 0.9 GB
época  4/5 | perda tr 0.3115 val 0.2399 | acc tr 0.9373 val 0.9479 | F1 val 0.9049 ★ | 173s+67s | 0.9 GB
época  5/5 | perda tr 0.2720 val 0.2316 | acc tr 0.9441 val 0.9499 | F1 val 0.9072 ★ | 173s+62s | 0.9 GB
✔ buscaLR_ajuste0.0003_resnet18_s42: melhor F1 val = 0.9072 na época 5

======================================================================
▶ buscaLR_ajuste0.001_resnet18_s42 | ResNet-18 | entrada 224 | pesos ImageNet-1k | LR 0.001
======================================================================
época  1/5 | perda tr 2.2963 val 0.7964 | acc tr 0.4569 val 0.8307 | F1 val 0.6489 ★ | 172s+64s | 0.9 GB
época  2/5 | perda tr 0.4261 val 0.1759 | acc tr 0.9142 val 0.9579 | F1 val 0.9329 ★ | 173s+64s | 0.9 GB
época  3/5 | perda tr 0.1519 val 0.0932 | acc tr 0.9638 val 0.9773 | F1 val 0.9668 ★ | 172s+65s | 0.9 GB
época  4/5 | perda tr 0.1002 val 0.0754 | acc tr 0.9764 val 0.9799 | F1 val 0.9716 ★ | 171s+66s | 0.9 GB
época  5/5 | perda tr 0.0873 val 0.0740 | acc tr 0.9795 val 0.9808 | F1 val 0.9743 ★ | 172s+63s | 0.9 GB
✔ buscaLR_ajuste0.001_resnet18_s42: melhor F1 val = 0.9743 na época 5

======================================================================
▶ buscaLR_ajuste0.003_resnet18_s42 | ResNet-18 | entrada 224 | pesos ImageNet-1k | LR 0.003
======================================================================
época  1/5 | perda tr 1.5442 val 0.2349 | acc tr 0.6409 val 0.9482 | F1 val 0.9047 ★ | 171s+63s | 0.9 GB
época  2/5 | perda tr 0.1537 val 0.0846 | acc tr 0.9642 val 0.9749 | F1 val 0.9656 ★ | 171s+64s | 0.9 GB
época  3/5 | perda tr 0.0694 val 0.0464 | acc tr 0.9810 val 0.9871 | F1 val 0.9807 ★ | 171s+67s | 0.9 GB
época  4/5 | perda tr 0.0424 val 0.0317 | acc tr 0.9892 val 0.9915 | F1 val 0.9865 ★ | 172s+66s | 0.9 GB
época  5/5 | perda tr 0.0345 val 0.0307 | acc tr 0.9915 val 0.9916 | F1 val 0.9871 ★ | 199s+64s | 0.9 GB
✔ buscaLR_ajuste0.003_resnet18_s42: melhor F1 val = 0.9871 na época 5
       lr  melhor_f1_val
0  0.0003       0.907158
1  0.0010       0.974267
2  0.0030       0.987067
LR (ajuste fino) escolhida: 0.003

======================================================================
▶ varTopo_base_folhanet_s42 | FolhaNet (própria) | entrada 224 | pesos aleatórios | LR 0.03
======================================================================
época  1/5 | perda tr 1.9235 val 1.1296 | acc tr 0.4938 val 0.6617 | F1 val 0.5025 ★ | 237s+78s | 1.1 GB
época  2/5 | perda tr 0.7958 val 1.2018 | acc tr 0.7606 val 0.6445 | F1 val 0.5489 ★ | 233s+67s | 1.1 GB
época  3/5 | perda tr 0.4447 val 0.4193 | acc tr 0.8619 val 0.8631 | F1 val 0.8135 ★ | 233s+66s | 1.1 GB
época  4/5 | perda tr 0.2514 val 0.1407 | acc tr 0.9229 val 0.9639 | F1 val 0.9466 ★ | 229s+64s | 1.1 GB
época  5/5 | perda tr 0.1611 val 0.1045 | acc tr 0.9545 val 0.9754 | F1 val 0.9629 ★ | 230s+63s | 1.1 GB
✔ varTopo_base_folhanet_s42: melhor F1 val = 0.9629 na época 5

======================================================================
▶ varTopo_rasa_folhanet_s42 | FolhaNet (própria) | entrada 224 | pesos aleatórios | LR 0.03
======================================================================
época  1/5 | perda tr 1.9820 val 0.9860 | acc tr 0.4782 val 0.7056 | F1 val 0.5292 ★ | 175s+63s | 0.8 GB
época  2/5 | perda tr 0.7977 val 0.8843 | acc tr 0.7617 val 0.7204 | F1 val 0.6433 ★ | 176s+63s | 0.8 GB
época  3/5 | perda tr 0.4758 val 0.4345 | acc tr 0.8543 val 0.8653 | F1 val 0.8078 ★ | 173s+65s | 0.8 GB
época  4/5 | perda tr 0.3041 val 0.1647 | acc tr 0.9084 val 0.9557 | F1 val 0.9337 ★ | 173s+63s | 0.8 GB
época  5/5 | perda tr 0.2061 val 0.1370 | acc tr 0.9413 val 0.9665 | F1 val 0.9482 ★ | 173s+65s | 0.8 GB
✔ varTopo_rasa_folhanet_s42: melhor F1 val = 0.9482 na época 5

======================================================================
▶ varTopo_larga_folhanet_s42 | FolhaNet (própria) | entrada 224 | pesos aleatórios | LR 0.03
======================================================================
época  1/5 | perda tr 1.8057 val 0.8462 | acc tr 0.5152 val 0.7544 | F1 val 0.6404 ★ | 334s+67s | 1.5 GB
época  2/5 | perda tr 0.7290 val 0.8065 | acc tr 0.7779 val 0.7530 | F1 val 0.7070 ★ | 328s+63s | 1.5 GB
época  3/5 | perda tr 0.4006 val 0.6730 | acc tr 0.8763 val 0.7842 | F1 val 0.7218 ★ | 328s+63s | 1.5 GB
época  4/5 | perda tr 0.2223 val 0.1474 | acc tr 0.9314 val 0.9596 | F1 val 0.9395 ★ | 328s+62s | 1.5 GB
época  5/5 | perda tr 0.1428 val 0.0958 | acc tr 0.9599 val 0.9764 | F1 val 0.9641 ★ | 328s+63s | 1.5 GB
✔ varTopo_larga_folhanet_s42: melhor F1 val = 0.9641 na época 5

======================================================================
▶ varTopo_kernel5_folhanet_s42 | FolhaNet (própria) | entrada 224 | pesos aleatórios | LR 0.03
======================================================================
época  1/5 | perda tr 1.9894 val 1.0420 | acc tr 0.4743 val 0.7004 | F1 val 0.5688 ★ | 235s+67s | 1.1 GB
época  2/5 | perda tr 0.7851 val 0.9967 | acc tr 0.7634 val 0.6910 | F1 val 0.5920 ★ | 230s+65s | 1.1 GB
época  3/5 | perda tr 0.3867 val 0.3664 | acc tr 0.8817 val 0.8810 | F1 val 0.8468 ★ | 231s+65s | 1.1 GB
época  4/5 | perda tr 0.1999 val 0.1235 | acc tr 0.9397 val 0.9651 | F1 val 0.9498 ★ | 232s+66s | 1.1 GB
época  5/5 | perda tr 0.1191 val 0.0716 | acc tr 0.9665 val 0.9823 | F1 val 0.9720 ★ | 232s+63s | 1.1 GB
✔ varTopo_kernel5_folhanet_s42: melhor F1 val = 0.9720 na época 5
  variacao                  estagios (canais, blocos, kernel)  parametros  melhor_f1_val  melhor_epoca  tempo_medio_epoca_s
0     base  [(64, 2, 3), (128, 2, 3), (256, 2, 3), (512, 2...     1461062       0.962892             5           232.277697
1     rasa  [(64, 1, 3), (128, 1, 3), (256, 1, 3), (512, 1...      739782       0.948219             5           174.134603
2    larga  [(96, 2, 3), (192, 2, 3), (384, 2, 3), (768, 2...     3231622       0.964115             5           329.323462
3  kernel5  [(64, 2, 5), (128, 2, 5), (256, 2, 5), (512, 2...     1514822       0.971960             5           231.927116
Topologia escolhida: "kernel5" (1,514,822 parâmetros)
====================================================================================================
Layer (type:depth-idx)                             Output Shape              Param #
====================================================================================================
FolhaNet                                           [1, 38]                   --
├─Sequential: 1-1                                  [1, 32, 112, 112]         --
│    └─ConvBNReLU: 2-1                             [1, 32, 112, 112]         --
│    │    └─Conv2d: 3-1                            [1, 32, 112, 112]         864
│    │    └─BatchNorm2d: 3-2                       [1, 32, 112, 112]         64
│    │    └─ReLU: 3-3                              [1, 32, 112, 112]         --
│    └─ConvBNReLU: 2-2                             [1, 32, 112, 112]         --
│    │    └─Conv2d: 3-4                            [1, 32, 112, 112]         288
│    │    └─BatchNorm2d: 3-5                       [1, 32, 112, 112]         64
│    │    └─ReLU: 3-6                              [1, 32, 112, 112]         --
│    └─ConvBNReLU: 2-3                             [1, 32, 112, 112]         --
│    │    └─Conv2d: 3-7                            [1, 32, 112, 112]         1,024
│    │    └─BatchNorm2d: 3-8                       [1, 32, 112, 112]         64
│    │    └─ReLU: 3-9                              [1, 32, 112, 112]         --
├─Sequential: 1-2                                  [1, 512, 7, 7]            --
│    └─Sequential: 2-4                             [1, 64, 56, 56]           --
│    │    └─BlocoResidualSeparavel: 3-10           [1, 64, 56, 56]           11,168
│    │    └─BlocoResidualSeparavel: 3-11           [1, 64, 56, 56]           11,904
│    └─Sequential: 2-5                             [1, 128, 28, 28]          --
│    │    └─BlocoResidualSeparavel: 3-12           [1, 128, 28, 28]          38,720
│    │    └─BlocoResidualSeparavel: 3-13           [1, 128, 28, 28]          40,192
│    └─Sequential: 2-6                             [1, 256, 14, 14]          --
│    │    └─BlocoResidualSeparavel: 3-14           [1, 256, 14, 14]          142,976
│    │    └─BlocoResidualSeparavel: 3-15           [1, 256, 14, 14]          145,920
│    └─Sequential: 2-7                             [1, 512, 7, 7]            --
│    │    └─BlocoResidualSeparavel: 3-16           [1, 512, 7, 7]            548,096
│    │    └─BlocoResidualSeparavel: 3-17           [1, 512, 7, 7]            553,984
├─AdaptiveAvgPool2d: 1-3                           [1, 512, 1, 1]            --
├─Dropout: 1-4                                     [1, 512]                  --
├─Linear: 1-5                                      [1, 38]                   19,494
====================================================================================================
Total params: 1,514,822
Trainable params: 1,514,822
Non-trainable params: 0
Total mult-adds (Units.MEGABYTES): 265.78
====================================================================================================
Input size (MB): 0.60
Forward/backward pass size (MB): 70.45
Params size (MB): 6.06
Estimated Total Size (MB): 77.11
====================================================================================================
                           camada saída (C×H×W)  parâmetros
0    tronco.0 (conv 3×3, passo 2)    32×112×112         928
1        tronco.1 (depthwise 3×3)    32×112×112         352
2        tronco.2 (pointwise 1×1)    32×112×112        1088
3   estágio 1, bloco 1 (sep. 5×5)      64×56×56       11168
4   estágio 1, bloco 2 (sep. 5×5)      64×56×56       11904
5   estágio 2, bloco 1 (sep. 5×5)     128×28×28       38720
6   estágio 2, bloco 2 (sep. 5×5)     128×28×28       40192
7   estágio 3, bloco 1 (sep. 5×5)     256×14×14      142976
8   estágio 3, bloco 2 (sep. 5×5)     256×14×14      145920
9   estágio 4, bloco 1 (sep. 5×5)       512×7×7      548096
10  estágio 4, bloco 2 (sep. 5×5)       512×7×7      553984
11         pooling global (média)       512×1×1           0
12                densa + softmax            38       19494
FolhaNet: 1,514,822 parâmetros (14% da ResNet-18)
Campo receptivo teórico final: 847×847 pixels (salto acumulado = 32); cobre toda a imagem de 224×224.
Resoluções diferentes também funcionam: [(1, 38), (1, 38), (1, 38)]

### EXP1: Arquiteturas consagradas treinadas do zero

======================================================================
▶ exp1_resnet18_s42 | ResNet-18 | entrada 224 | pesos aleatórios | LR 0.03
======================================================================
época  1/30 | perda tr 1.5889 val 1.1167 | acc tr 0.5554 val 0.6775 | F1 val 0.5282 ★ | 173s+72s | 0.9 GB
época  2/30 | perda tr 0.6352 val 1.8858 | acc tr 0.8032 val 0.5519 | F1 val 0.5477 ★ | 175s+66s | 0.9 GB
época  3/30 | perda tr 0.3626 val 0.3797 | acc tr 0.8827 val 0.8734 | F1 val 0.8202 ★ | 172s+62s | 0.9 GB
época  4/30 | perda tr 0.2321 val 0.6234 | acc tr 0.9236 val 0.8233 | F1 val 0.7514 | 171s+62s | 0.9 GB
época  5/30 | perda tr 0.1766 val 0.2547 | acc tr 0.9412 val 0.9198 | F1 val 0.8686 ★ | 171s+64s | 0.9 GB
época  6/30 | perda tr 0.1389 val 0.5281 | acc tr 0.9542 val 0.8615 | F1 val 0.7990 | 172s+64s | 0.9 GB
época  7/30 | perda tr 0.1261 val 0.1148 | acc tr 0.9592 val 0.9630 | F1 val 0.9521 ★ | 172s+67s | 0.9 GB
época  8/30 | perda tr 0.1024 val 0.0826 | acc tr 0.9671 val 0.9737 | F1 val 0.9607 ★ | 172s+67s | 0.9 GB
época  9/30 | perda tr 0.0945 val 0.1073 | acc tr 0.9691 val 0.9648 | F1 val 0.9512 | 175s+65s | 0.9 GB
época 10/30 | perda tr 0.0805 val 0.1084 | acc tr 0.9742 val 0.9635 | F1 val 0.9471 | 173s+62s | 0.9 GB
época 11/30 | perda tr 0.0735 val 0.0807 | acc tr 0.9768 val 0.9745 | F1 val 0.9651 ★ | 172s+66s | 0.9 GB
época 12/30 | perda tr 0.0711 val 0.0507 | acc tr 0.9782 val 0.9860 | F1 val 0.9797 ★ | 172s+65s | 0.9 GB
época 13/30 | perda tr 0.0581 val 0.0542 | acc tr 0.9825 val 0.9851 | F1 val 0.9786 | 174s+64s | 0.9 GB
época 14/30 | perda tr 0.0573 val 0.1246 | acc tr 0.9824 val 0.9632 | F1 val 0.9490 | 173s+66s | 0.9 GB
época 15/30 | perda tr 0.0487 val 0.0686 | acc tr 0.9854 val 0.9789 | F1 val 0.9703 | 175s+67s | 0.9 GB
época 16/30 | perda tr 0.0414 val 0.0401 | acc tr 0.9875 val 0.9880 | F1 val 0.9804 ★ | 175s+67s | 0.9 GB
época 17/30 | perda tr 0.0393 val 0.0333 | acc tr 0.9886 val 0.9899 | F1 val 0.9857 ★ | 176s+67s | 0.9 GB
época 18/30 | perda tr 0.0322 val 0.0252 | acc tr 0.9914 val 0.9926 | F1 val 0.9891 ★ | 174s+66s | 0.9 GB
época 19/30 | perda tr 0.0289 val 0.0373 | acc tr 0.9915 val 0.9893 | F1 val 0.9862 | 172s+66s | 0.9 GB
época 20/30 | perda tr 0.0246 val 0.0202 | acc tr 0.9940 val 0.9947 | F1 val 0.9908 ★ | 172s+68s | 0.9 GB
época 21/30 | perda tr 0.0209 val 0.0210 | acc tr 0.9948 val 0.9941 | F1 val 0.9904 | 175s+67s | 0.9 GB
época 22/30 | perda tr 0.0181 val 0.0171 | acc tr 0.9960 val 0.9957 | F1 val 0.9911 ★ | 175s+63s | 0.9 GB
época 23/30 | perda tr 0.0142 val 0.0153 | acc tr 0.9972 val 0.9962 | F1 val 0.9936 ★ | 174s+64s | 0.9 GB
época 24/30 | perda tr 0.0134 val 0.0135 | acc tr 0.9976 val 0.9962 | F1 val 0.9941 ★ | 172s+66s | 0.9 GB
época 25/30 | perda tr 0.0116 val 0.0129 | acc tr 0.9980 val 0.9964 | F1 val 0.9948 ★ | 172s+64s | 0.9 GB
época 26/30 | perda tr 0.0107 val 0.0114 | acc tr 0.9980 val 0.9972 | F1 val 0.9948 | 174s+65s | 0.9 GB
época 27/30 | perda tr 0.0104 val 0.0113 | acc tr 0.9984 val 0.9975 | F1 val 0.9965 ★ | 176s+63s | 0.9 GB
época 28/30 | perda tr 0.0094 val 0.0109 | acc tr 0.9987 val 0.9975 | F1 val 0.9951 | 172s+63s | 0.9 GB
época 29/30 | perda tr 0.0096 val 0.0113 | acc tr 0.9988 val 0.9973 | F1 val 0.9948 | 172s+67s | 0.9 GB
época 30/30 | perda tr 0.0095 val 0.0111 | acc tr 0.9987 val 0.9978 | F1 val 0.9962 | 176s+63s | 0.9 GB
✔ exp1_resnet18_s42: melhor F1 val = 0.9965 na época 27

======================================================================
▶ exp1_resnet18_s43 | ResNet-18 | entrada 224 | pesos aleatórios | LR 0.03
======================================================================
época  1/30 | perda tr 1.6219 val 1.3397 | acc tr 0.5501 val 0.6203 | F1 val 0.4906 ★ | 173s+66s | 0.9 GB
época  2/30 | perda tr 0.6724 val 0.7367 | acc tr 0.7887 val 0.7748 | F1 val 0.7033 ★ | 173s+66s | 0.9 GB
época  3/30 | perda tr 0.3882 val 0.4989 | acc tr 0.8746 val 0.8460 | F1 val 0.7865 ★ | 173s+65s | 0.9 GB
época  4/30 | perda tr 0.2507 val 0.2439 | acc tr 0.9182 val 0.9186 | F1 val 0.8768 ★ | 173s+68s | 0.9 GB
época  5/30 | perda tr 0.1927 val 0.1906 | acc tr 0.9363 val 0.9401 | F1 val 0.9095 ★ | 173s+68s | 0.9 GB
época  6/30 | perda tr 0.1568 val 0.2875 | acc tr 0.9476 val 0.9115 | F1 val 0.8893 | 172s+64s | 0.9 GB
época  7/30 | perda tr 0.1278 val 0.0919 | acc tr 0.9578 val 0.9716 | F1 val 0.9606 ★ | 174s+66s | 0.9 GB
época  8/30 | perda tr 0.1142 val 0.1336 | acc tr 0.9623 val 0.9575 | F1 val 0.9393 | 174s+68s | 0.9 GB
época  9/30 | perda tr 0.0969 val 0.0952 | acc tr 0.9695 val 0.9710 | F1 val 0.9605 | 173s+68s | 0.9 GB
época 10/30 | perda tr 0.0880 val 0.1784 | acc tr 0.9724 val 0.9436 | F1 val 0.9315 | 174s+64s | 0.9 GB
época 11/30 | perda tr 0.0806 val 0.0878 | acc tr 0.9744 val 0.9720 | F1 val 0.9637 ★ | 173s+66s | 0.9 GB
época 12/30 | perda tr 0.0700 val 0.1282 | acc tr 0.9780 val 0.9568 | F1 val 0.9492 | 173s+64s | 0.9 GB
época 13/30 | perda tr 0.0590 val 0.2164 | acc tr 0.9818 val 0.9314 | F1 val 0.9006 | 174s+63s | 0.9 GB
época 14/30 | perda tr 0.0566 val 0.0476 | acc tr 0.9823 val 0.9871 | F1 val 0.9811 ★ | 168s+65s | 0.9 GB
época 15/30 | perda tr 0.0506 val 0.0339 | acc tr 0.9847 val 0.9919 | F1 val 0.9877 ★ | 174s+64s | 0.9 GB
época 16/30 | perda tr 0.0443 val 0.0512 | acc tr 0.9870 val 0.9848 | F1 val 0.9786 | 173s+66s | 0.9 GB
época 17/30 | perda tr 0.0368 val 0.0338 | acc tr 0.9900 val 0.9902 | F1 val 0.9850 | 173s+66s | 0.9 GB
época 18/30 | perda tr 0.0360 val 0.0465 | acc tr 0.9900 val 0.9870 | F1 val 0.9822 | 173s+68s | 0.9 GB
época 19/30 | perda tr 0.0288 val 0.0267 | acc tr 0.9924 val 0.9926 | F1 val 0.9899 ★ | 174s+68s | 0.9 GB
época 20/30 | perda tr 0.0239 val 0.0191 | acc tr 0.9940 val 0.9950 | F1 val 0.9926 ★ | 174s+68s | 0.9 GB
época 21/30 | perda tr 0.0220 val 0.0232 | acc tr 0.9946 val 0.9939 | F1 val 0.9907 | 173s+63s | 0.9 GB
época 22/30 | perda tr 0.0170 val 0.0154 | acc tr 0.9962 val 0.9961 | F1 val 0.9935 ★ | 172s+67s | 0.9 GB
época 23/30 | perda tr 0.0158 val 0.0155 | acc tr 0.9967 val 0.9966 | F1 val 0.9938 ★ | 176s+64s | 0.9 GB
época 24/30 | perda tr 0.0133 val 0.0140 | acc tr 0.9973 val 0.9971 | F1 val 0.9950 ★ | 173s+64s | 0.9 GB
época 25/30 | perda tr 0.0119 val 0.0122 | acc tr 0.9976 val 0.9974 | F1 val 0.9953 ★ | 174s+67s | 0.9 GB
época 26/30 | perda tr 0.0109 val 0.0126 | acc tr 0.9983 val 0.9971 | F1 val 0.9948 | 172s+67s | 0.9 GB
época 27/30 | perda tr 0.0099 val 0.0117 | acc tr 0.9985 val 0.9971 | F1 val 0.9948 | 172s+65s | 0.9 GB
época 28/30 | perda tr 0.0094 val 0.0115 | acc tr 0.9988 val 0.9973 | F1 val 0.9948 | 172s+64s | 0.9 GB
época 29/30 | perda tr 0.0098 val 0.0112 | acc tr 0.9986 val 0.9975 | F1 val 0.9953 | 172s+68s | 0.9 GB
época 30/30 | perda tr 0.0094 val 0.0113 | acc tr 0.9987 val 0.9974 | F1 val 0.9951 | 172s+65s | 0.9 GB
✔ exp1_resnet18_s43: melhor F1 val = 0.9953 na época 25

======================================================================
▶ exp1_resnet18_s44 | ResNet-18 | entrada 224 | pesos aleatórios | LR 0.03
======================================================================
época  1/30 | perda tr 1.6185 val 1.2279 | acc tr 0.5500 val 0.6445 | F1 val 0.5004 ★ | 176s+72s | 0.9 GB
  treino:   0%|                                                                                                                                           | 0/593 [00:00<?, ?it/s]
