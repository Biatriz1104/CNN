# 🌿 Diagnóstico de Doenças Foliares com CNN (PP02)

Classificação de 38 classes (cultura + condição) da base **PlantVillage** (versão colorida), comparando três arquiteturas consagradas e uma topologia própria (**FolhaNet**), cada uma treinada do zero e com transferência de aprendizado.

| Exp. | Modelos | Pesos iniciais | Sementes | Script |
| --- | --- | --- | --- | --- |
| 1 | ResNet-18, VGG-16 (BN), InceptionV3 | aleatórios | ResNet-18: 42, 43, 44 · demais: 42 | `src/experimentos/1.py` |
| 2 | ResNet-18, VGG-16 (BN), InceptionV3 | ImageNet-1k (oficiais) | idem | `src/experimentos/2.py` |
| 3 | FolhaNet (própria, ≤ 5 M parâmetros) | aleatórios | 42, 43, 44 | `src/experimentos/3.py` |
| 4 | FolhaNet | pré-treino da equipe na Tiny ImageNet | 42, 43, 44 | `src/experimentos/4.py` |

Ao todo são **16 execuções** (8 modelos, com 3 sementes para a ResNet-18 e a FolhaNet).

## 🏋️ O que é treino e o que não é

| Tipo | Arquivos | Precisa de GPU? |
| --- | --- | --- |
| **Treinos oficiais** (os 16 do relatório) | `src/experimentos/1.py` … `4.py` (ou `todos.py`) | ✅ sim |
| Treinos curtos de escolha (busca) | `src/busca.py` | ✅ sim |
| Pré-treino do Exp. 4 | `src/pretreino.py` (o `4.py` já chama sozinho) | ✅ sim |
| Preparação da base | `src/tratamento_base.py` | ❌ não |
| Documentação da FolhaNet | `src/topologia_propria.py` | ❌ não |
| Análises do relatório | `src/avaliacao.py` | recomendável |
| Demonstração | `src/prever.py` | ❌ não |

Os demais arquivos de `src/` (`config`, `dados`, `modelos`, `treino`, `execucao`) são peças usadas pelos scripts acima e não são rodados diretamente.

## 📋 Ordem de execução

| # | Comando | Onde | Para quê |
| --- | --- | --- | --- |
| 1 | `python -m src.tratamento_base` | Colab (toda sessão) | baixa a base. A partição **não** é refeita: vem do `particao.csv` |
| 2 | `python src/experimentos/todos.py --teste-rapido` | Colab | confere se os 4 experimentos rodam (minutos, não salva nada) |
| 3 | `python -m src.busca --lr` | Colab | testa 6 LRs na ResNet-18 |
| 4 | ✏️ editar `LR` e `LR_AJUSTE_FINO` em `src/config.py` | PC → push → `git pull` | valores sugeridos pela busca |
| 5 | `python -m src.busca --variantes` | Colab | testa as 4 variantes da FolhaNet (usa o `LR` do passo 4) |
| 6 | ✏️ editar `VARIANTE_FOLHANET` em `src/config.py` | PC → push → `git pull` | **depois disso, a FolhaNet não muda mais** |
| 7 | `python -m src.topologia_propria` | PC ou Colab | tabela camada a camada e campo receptivo da versão final |
| 8 | `python src/experimentos/1.py` | Colab | Exp. 1 |
| 9 | `python src/experimentos/2.py` | Colab | Exp. 2 |
| 10 | `python src/experimentos/3.py` | Colab | Exp. 3 |
| 11 | `python src/experimentos/4.py` | Colab | pré-treino (se faltar) + Exp. 4 |
| 12 | `python -m src.avaliacao` | Colab | análises A1–A6 **só na validação** (pode repetir) |
| 13 | `python -m src.avaliacao --teste` | Colab | análises finais no teste: **uma única vez**, com tudo congelado |
| 14 | `python -m src.prever foto.jpg --figura demo.png` | PC | demonstração para a apresentação |

> ⚠️ Os passos 4 e 6 vêm **antes** dos treinos. Treinar com os valores errados no config obriga a refazer as 16 execuções.

Os passos 8 a 11 podem rodar em qualquer ordem. Comece pela ResNet-18 e pela FolhaNet e deixe a VGG-16, a mais cara, por último.

Tudo também pode rodar com **um único comando** (exigência do enunciado): `python -m src.pipeline` (ou `--teste` para liberar o teste). Na primeira vez, prefira as etapas separadas, porque o pipeline não para entre a busca e os treinos para você editar o config.

## ☁️ Rodando no Google Colab

Em **Ambiente de execução → Alterar tipo de ambiente de execução → GPU (T4)**:

```python
# 1. Google Drive: o projeto fica lá para os resultados sobreviverem se a sessão cair
from google.colab import drive
drive.mount('/content/drive')
```

```python
# 2. Código: clona na 1ª vez; nas próximas sessões, só atualiza
import os
os.chdir('/content/drive/MyDrive')
if not os.path.exists('CNN'):
    !git clone https://github.com/Biatriz1104/CNN.git
os.chdir('/content/drive/MyDrive/CNN')
!git pull
```

```python
# 3. Base de imagens no disco LOCAL do Colab (ler 54 mil fotos do Drive é muito lento).
#    Baixada de novo a cada sessão (~1 GB, alguns minutos).
os.environ['PP02_DADOS'] = '/content/dados'
!python -m src.tratamento_base
```

```python
# 4. Treinos (um por célula, na ordem da tabela acima)
!python src/experimentos/1.py
```

**Se a sessão cair:** rode de novo as células 1 a 3 e o mesmo comando de treino. Execuções concluídas são puladas e a interrompida **continua da última época**, porque `checkpoints/` e `resultados/` são salvos no Drive a cada época.

**Para dividir o trabalho** entre sessões ou entre contas da equipe (todas usando a mesma pasta compartilhada do Drive), rode uma execução por vez:

```bash
python src/experimentos/1.py --modelo resnet18 --semente 42
```

## ⚙️ Opções dos scripts de experimentos

Os scripts de `src/experimentos/` rodam da raiz do projeto ou pelo botão **Run Python File** do VS Code.

| Opção | Para quê |
| --- | --- |
| `--modelo resnet18` | só uma rede do experimento (não vale no `todos.py`) |
| `--semente 42` | só uma semente (não vale no `todos.py`) |
| `--so 1 3` | só alguns experimentos (só no `todos.py`) |
| `--teste-rapido` | poucas imagens, 2 épocas, não salva nada: só para ver se roda |
| `--sub50` | subamostra fixa de 50% do treino (se faltar GPU; usar em **todos** e declarar) |
| `--epocas`, `--paciencia`, `--lr`, `--lote`, `--workers` | mudam o protocolo (declarar no relatório) |

Os módulos de `src/` (todos menos os de `experimentos/`) rodam com `python -m src.<nome>`, a partir da raiz do projeto.

## 📁 Estrutura

```text
.
├── src/
│   ├── experimentos/          # OS TREINOS: um script por experimento
│   │   ├── 1.py               # Exp. 1: consagradas do zero
│   │   ├── 2.py               # Exp. 2: consagradas com pesos ImageNet
│   │   ├── 3.py               # Exp. 3: FolhaNet do zero
│   │   ├── 4.py               # Exp. 4: pré-treino na Tiny ImageNet + ajuste fino da FolhaNet
│   │   └── todos.py           # os 4 em sequência
│   ├── config.py              # TODOS os parâmetros: caminhos, protocolo, plano, busca, pré-treino
│   ├── tratamento_base.py     # download, remoção de duplicatas, partição e análise exploratória
│   ├── dados.py               # transformações, aumento de dados e DataLoaders
│   ├── topologia_propria.py   # FolhaNet, suas variantes, tabela camada a camada e campo receptivo
│   ├── modelos.py             # criação das 4 redes com saída de 38 classes
│   ├── treino.py              # laço de treinamento explícito, parada antecipada, checkpoints
│   ├── execucao.py            # como UMA execução roda (dados + modelo + otimizador + treino)
│   ├── busca.py               # busca de LR e de variantes da FolhaNet (orçamento declarado)
│   ├── pretreino.py           # pré-treino da FolhaNet na Tiny ImageNet (Exp. 4)
│   ├── avaliacao.py           # análises A1 a A6 do enunciado
│   ├── prever.py              # demonstração: classifica uma imagem nova
│   └── pipeline.py            # tudo com um único comando
├── resultados/                # o que vai para o relatório (versionado)
│   ├── tabelas/               # .csv (base, busca, A1..A6, custo, McNemar) e resumo_modelo_final.md
│   ├── figuras/               # gráficos numerados + curvas/ + exemplos/
│   ├── busca/<id>/            # historico.csv e resumo.json de cada configuração da busca
│   ├── pretreino/             # historico.csv e resumo.json do pré-treino
│   └── treinos/<run_id>/      # historico.csv e resumo.json de cada execução oficial
├── checkpoints/               # pesos .pt e predições .npz (NÃO versionado)
├── dados/                     # PlantVillage e Tiny ImageNet (NÃO versionado)
├── particao.csv               # partição 70/15/15 (arquivo, classe, conjunto)
└── requirements.txt
```

`run_id` = `exp{N}_{rede}_s{semente}`, por exemplo `exp1_resnet18_s42`.

## 🔬 Protocolo

- **Partição:** estratificada 70/15/15, semente 42, sem as 21 duplicatas exatas (MD5): 37.998 / 8.143 / 8.143 imagens. Gerada uma única vez e salva em `particao.csv`.
- **Papel dos conjuntos:** o treino ajusta os pesos; a validação escolhe épocas, hiperparâmetros, a variante da FolhaNet e o modelo final; o teste é usado uma única vez, no fim.
- **Métrica de decisão:** F1 macro na validação (a base é desbalanceada).
- **Entrada:** 224×224 (InceptionV3: 299×299, um fator de confusão), normalização ImageNet em todos os experimentos.
- **Aumento (só no treino):** recorte leve, espelhamentos, rotações de 90°, brilho/contraste ±15%, sem alterar matiz.
- **Treino:** SGD Nesterov (momento 0,9, wd 5e-4), lote 64, recorte do gradiente em 5, aquecimento de 2 épocas + cosseno, até 30 épocas, paciência 6 sobre a F1 macro de validação, precisão mista na GPU.
- **LR:** 0,01 (Exp. 1 e 3) e 0,001 (Exp. 2 e 4, ajuste fino), a confirmar pela busca. É a única diferença admitida entre os experimentos.
- **Busca (orçamento declarado):** 3 LRs do zero + 3 de ajuste fino na ResNet-18 e 4 variantes da FolhaNet; cada configuração com 1 semente, 50% do treino e 8 épocas; escolha pela F1 macro de validação.
- **Pré-treino (Exp. 4):** FolhaNet na Tiny ImageNet (200 classes de objetos gerais, 64×64); depois só a camada de saída é trocada (200 → 38) e a rede inteira é ajustada.

Todos os valores ficam em [src/config.py](src/config.py).

## 🔧 Instalação local

```bash
python -m venv venv
venv\Scripts\Activate.ps1        # Windows (PowerShell)
source venv/bin/activate         # Linux / macOS
pip install -r requirements.txt
```

No Colab não é preciso instalar nada: PyTorch e as demais bibliotecas já vêm instalados.

| Variável de ambiente | Para quê |
| --- | --- |
| `PP02_DADOS` | pasta da base (padrão: `dados/`; no Colab, `/content/dados`) |
| `PP02_CHECKPOINTS` | pasta dos pesos (padrão: `checkpoints/`) |

## 📚 Base de dados

[PlantVillage Dataset](https://github.com/spMohanty/PlantVillage-Dataset), pasta `raw/color`, baixada automaticamente pelo `tratamento_base`. A Tiny ImageNet é baixada automaticamente pelo `pretreino`. Nenhuma das duas é versionada.

## 💾 Checkpoints

Os pesos treinados (`checkpoints/`) estão em: **LINK_DO_DRIVE (preencher)**.

Baixe a pasta para `checkpoints/` (ou aponte `PP02_CHECKPOINTS` para ela). Com as predições `.npz` já salvas lá, `python -m src.avaliacao --teste` refaz todas as tabelas e figuras sem treinar nada.
