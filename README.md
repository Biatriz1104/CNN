# 🌿 Classificação de Doenças em Folhas com CNN

Projeto de Machine Learning que classifica doenças em folhas de plantas usando redes neurais convolucionais, com a base **PlantVillage** (38 classes, imagens RGB 256×256).

São comparadas a **ResNet-18** e uma **topologia própria**, treinadas com 3 sementes (42, 43, 44).

## 📁 Estrutura

```text
.
├── main.py                  # único ponto de entrada: python main.py <etapa>
├── src/
│   ├── config.py            # todos os "botões" (épocas, LR, sementes, pastas)
│   ├── utils.py             # sementes e exibição de tabelas
│   ├── dados.py             # download, limpeza, partição, transformações e DataLoaders
│   ├── topologia.py         # topologia própria (FolhaNet)
│   ├── modelos.py           # fábrica de modelos (consagradas + FolhaNet) e documentação
│   ├── treino.py            # laço de treino, avaliação, checkpoints e busca da LR
│   ├── metricas.py          # métricas, ROC, bootstrap, McNemar, tempo de predição
│   ├── graficos.py          # todas as figuras
│   ├── analise.py           # tabelas A1–A6 e escolha do modelo final
│   └── experimentos/
│       ├── exp1.py          # consagradas, do zero
│       └── exp3.py          # FolhaNet, do zero
├── resultados/              # particao.csv, checkpoints, históricos, tabelas e figuras (gerados)
├── requirements.txt
└── README.md
```

## 🚀 Como usar

### 1. Criar e ativar o ambiente virtual

```bash
python -m venv .venv
```

```powershell
# Windows (PowerShell)
.venv\Scripts\Activate.ps1
```

```bash
# Linux / macOS
source .venv/bin/activate
```

### 2. Instalar as dependências

```bash
pip install -r requirements.txt
```

### 3. Rodar o pipeline

Sempre a partir da **raiz do projeto**:

```bash
python main.py dados      # baixa a base, partição, análise exploratória e documentação da FolhaNet
python main.py treino     # Experimentos 1 e 3 (retoma do último checkpoint se a sessão cair)
python main.py analise    # tabelas e figuras A1 a A6, McNemar e modelo final
python main.py tudo       # as três etapas em sequência
```

> O download requer o `git` instalado. Para testar rápido se nada quebra, use `MODO_RAPIDO = True` em `src/config.py`.

## 📦 O que o pipeline gera

- `dados/PlantVillage-Dataset/` — base baixada (apenas `raw/color`)
- `resultados/particao.csv` — partição estratificada: **70% treino / 15% validação / 15% teste**
- `resultados/checkpoints/` — pesos da melhor e da última época de cada execução (não versionar)
- `resultados/historicos/` — histórico de treino por época (.csv)
- `resultados/tabelas/` — tabelas A1 a A6 (.csv)
- `resultados/figuras/` — todas as figuras (.png)
- `resultados/predicoes/` — probabilidades de validação e teste (.npz)

## ⚙️ Configuração

Para guardar a base em outro local, defina a variável de ambiente `PP02_DADOS`:

```powershell
$env:PP02_DADOS = "D:\datasets"
```

## 📚 Base de dados

[PlantVillage Dataset](https://github.com/spMohanty/PlantVillage-Dataset)
