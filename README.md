# 🌿 Classificação de Doenças em Folhas com CNN

Projeto de Machine Learning que classifica doenças em folhas de plantas com redes neurais convolucionais, usando a base **PlantVillage** colorida (38 classes).

## 🧪 Experimentos

| Experimento | Redes | Pesos iniciais | Situação do código |
|---|---|---|---|
| 1 | ResNet-18, VGG-16 (BN), InceptionV3 | aleatórios | implementado |
| 2 | ResNet-18, VGG-16 (BN), InceptionV3 | ImageNet-1k | implementado |
| 3 | FolhaNet (própria) | aleatórios | treino implementado; variações pendentes |
| 4 | FolhaNet (própria) | pré-treino da equipe (Tiny ImageNet, 64×64) | implementado |

**Sementes:** a partição usa a semente 42. ResNet-18 e FolhaNet são treinadas com 42, 43 e 44; VGG-16 e InceptionV3, com 42.

## 📁 Estrutura

```text
.
├── main.py
├── src/
│   ├── config.py            # configurações
│   ├── utils.py             # sementes e exibição de tabelas
│   ├── dados.py             # base, partição, transformações e DataLoaders
│   ├── topologia.py         # FolhaNet
│   ├── modelos.py           # criação e documentação dos modelos
│   ├── treino.py            # treino, checkpoints e busca da taxa de aprendizado
│   ├── pretreino.py         # download do Tiny ImageNet e pré-treino da FolhaNet (Exp. 4)
│   ├── verificar.py         # teste de GPU e memória
│   ├── metricas.py          # métricas, ROC, bootstrap, McNemar e tempo
│   ├── graficos.py          # figuras
│   ├── analise.py           # análises A1 a A6
│   └── experimentos/
│       ├── __init__.py
│       ├── exp1.py
│       ├── exp2.py
│       └── exp3.py
├── requirements.txt
└── README.md
```

## 🚀 Instalação

É preciso ter Python e Git instalados. Rode tudo a partir da raiz do projeto.

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

Em um PC com GPU NVIDIA, instale **primeiro** o PyTorch e o torchvision com suporte a CUDA, usando o comando indicado em https://pytorch.org/get-started/locally/

Depois instale as demais dependências:

```powershell
pip install -r requirements.txt
```

## ▶️ Uso

```powershell
python main.py verificar                  # testa GPU e memória
python main.py dados                      # base, partição e análise exploratória
python main.py treino --exp exp1 exp2     # treina os experimentos escolhidos
```

Para um teste curto, acrescente `--rapido` às etapas `dados` ou `treino`. Esses resultados não valem para a entrega.

O treino retoma do último checkpoint salvo se for interrompido.

### Buscas feitas antes do treino (rodam sozinhas, uma única vez)

| Busca | Quando roda | Arquivo gerado |
|---|---|---|
| LR do treino do zero (ResNet-18, 3 valores × 5 épocas) | `exp1`, `exp3` ou `exp4` | `lr_escolhida.json` |
| LR do ajuste fino (ResNet-18 ImageNet, 3 valores × 5 épocas) | `exp2` ou `exp4` | `lr_escolhida_ajuste.json` |
| Variações da FolhaNet (4 variações × 5 épocas) | `exp3` ou `exp4` | `topologia_escolhida.json` |

Se o arquivo já existe, a busca não roda de novo. **Treinando em contas diferentes**, copie esses arquivos (e o `particao.csv`) para a pasta de resultados das outras contas, para que todos usem as mesmas escolhas.

> A etapa `analise` ainda precisa de ajustes para os quatro experimentos (A3 separando os experimentos).

## 📦 Saídas

Ficam em `resultados/`: `particao.csv`, históricos, tabelas, figuras, predições e checkpoints. Os pesos (`.pt`) não são versionados.

**Download dos checkpoints:** link a incluir após os treinos.

## 📚 Base de dados

A base é baixada automaticamente, usando o Git, de [PlantVillage Dataset](https://github.com/spMohanty/PlantVillage-Dataset), pasta `raw/color`.

Para guardá-la em outro local:

```powershell
$env:PP02_DADOS = "D:\datasets"
```