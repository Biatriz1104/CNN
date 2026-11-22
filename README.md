# 🌿 Classificação de Doenças em Folhas com CNN

Projeto de Machine Learning que classifica doenças em folhas de plantas usando redes neurais convolucionais, com a base **PlantVillage** (38 classes, imagens RGB 256×256).

São comparadas a **ResNet-18** e uma **topologia própria**, treinadas com 3 sementes (42, 43, 44).

## 📁 Estrutura

```text
.
├── src/
│   ├── config.py            # caminhos, sementes e constantes
│   └── tratamento_base.py   # download, verificação e partição da base
├── resultados/              # tabelas e figuras geradas
├── particao.csv             # partição treino/validação/teste (gerada)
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

### 3. Baixar e tratar a base

```bash
python -m src.tratamento_base
```

> ⚠️ Rode sempre a partir da **raiz do projeto** e com `-m`, pois o código usa imports relativos.
> O download requer o `git` instalado.

**Opções:**

| Flag                | O que faz                                                        |
| ------------------- | ---------------------------------------------------------------- |
| `--forcar`          | Gera a partição novamente, mesmo que o `particao.csv` já exista  |
| `--sem-verificacao` | Pula a checagem de que as imagens são RGB 256×256                |

## 📦 O que o script gera

- `dados/PlantVillage-Dataset/` — base baixada (apenas `raw/color`)
- `particao.csv` — partição estratificada: **70% treino / 15% validação / 15% teste**, com uma subamostra de 50% do treino (`sub50`) para treino em GPU
- `resultados/contagem_classes.csv` — contagem de imagens por classe e conjunto
- `resultados/verificacao_imagens.csv` — imagens fora do padrão RGB 256×256
- `resultados/figuras/contagem_classes.png` — gráfico de desbalanceamento das classes
- `resultados/figuras/mosaico_classes.png` — uma imagem de exemplo por classe

## ⚙️ Configuração

Para guardar a base em outro local, defina a variável de ambiente `PP02_DADOS`:

```powershell
$env:PP02_DADOS = "D:\datasets"
```

## 📚 Base de dados

[PlantVillage Dataset](https://github.com/spMohanty/PlantVillage-Dataset)
