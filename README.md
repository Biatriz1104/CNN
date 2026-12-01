# 🌿 Classificação de Doenças em Folhas com CNN

Projeto de Machine Learning (RUS0310, PP02) que classifica doenças em folhas de plantas com redes neurais convolucionais, usando a base **PlantVillage** colorida (38 classes).

- **Repositório público:** https://github.com/Biatriz1104/CNN
- **Relatório técnico:** [`relatorio/relatorio.tex`](relatorio/relatorio.tex) (figuras em `relatorio/figuras/`; `relatorio/relatorio_overleaf.zip` sobe direto no Overleaf em *New Project → Upload Project*)

```powershell
git clone https://github.com/Biatriz1104/CNN.git
cd CNN
```

## 📌 Estado da entrega

- **Treinos:** as 16 execuções dos 4 experimentos terminaram, e também as buscas de LR e de topologia e o pré-treino no Tiny ImageNet. Os históricos de todas estão em `resultados/historicos/`.
- **Análise (A1 a A6):** calculada na **validação**. O conjunto de teste não chegou a ser avaliado (`LIBERAR_TESTE = False` em `src/config.py`).
- **Predições salvas** (`resultados/predicoes/*.npz`): 7 das 16 execuções (VGG-16 do Exp. 2 e as seis FolhaNet dos Exp. 3 e 4). As métricas que dependem delas (precisão, sensibilidade, AUC, por classe, matriz de confusão, McNemar) cobrem só essas execuções; acurácia e F1 das 16 vêm dos históricos.
- Essas limitações estão declaradas no relatório (Seção "Escopo da análise" e "Limitações").

## 🧪 Experimentos

| Experimento | Redes | Pesos iniciais | Treino na PlantVillage |
| --- | --- | --- | --- |
| 1 | ResNet-18, VGG-16 (BN), InceptionV3 | aleatórios | rede inteira, do zero |
| 2 | ResNet-18, VGG-16 (BN), InceptionV3 | ImageNet-1k (pesos oficiais) | rede inteira, ajuste fino |
| 3 | FolhaNet (própria) | aleatórios | rede inteira, do zero |
| 4 | FolhaNet (própria) | pré-treino da equipe no Tiny ImageNet (64×64) | rede inteira, ajuste fino |

**Sementes:** a partição usa a semente 42. ResNet-18 e FolhaNet são treinadas com 42, 43 e 44; VGG-16 e InceptionV3, com 42.

**Protocolo (igual em todas as redes):** partição 70/15/15 estratificada, normalização da ImageNet, lote 64, SGD com Nesterov, até 30 épocas, parada antecipada com paciência 6 pela **F1 macro de validação** e checkpoint da melhor época. No ajuste fino, só a taxa de aprendizado muda. Todos os valores ficam em `src/config.py`.

## 📁 Estrutura

```text
.
├── main.py                  # ponto de entrada (um comando por etapa)
├── src/
│   ├── config.py            # configurações (protocolo, buscas, sementes, pastas)
│   ├── utils.py             # sementes e exibição de tabelas
│   ├── dados.py             # base, partição, transformações e DataLoaders
│   ├── topologia.py         # FolhaNet
│   ├── modelos.py           # criação e documentação dos modelos
│   ├── treino.py            # laço de treino, checkpoints, busca de LR e de topologia
│   ├── pretreino.py         # download do Tiny ImageNet e pré-treino da FolhaNet (Exp. 4)
│   ├── verificar.py         # teste de GPU e memória
│   ├── metricas.py          # métricas, ROC, bootstrap, McNemar e tempo
│   ├── graficos.py          # figuras
│   ├── analise.py           # análises A1 a A6
│   └── experimentos/
│       ├── __init__.py
│       ├── exp1.py
│       ├── exp2.py
│       ├── exp3.py
│       └── exp4.py
├── resultados/              # artefatos: partição, históricos, predições, tabelas e figuras
├── relatorio/               # relatório em LaTeX e as figuras que ele usa
├── requirements.txt
└── README.md
```

## ▶️ Comandos

```powershell
python main.py verificar               # testa a GPU e a memória (não precisa da base)
python main.py dados                   # baixa a base, gera a partição e a análise exploratória
python main.py treino                  # buscas + todos os experimentos (retoma do último checkpoint)
python main.py treino --exp exp1 exp2  # só os experimentos escolhidos
python main.py analise                 # tabelas e figuras A1 a A6
python main.py tudo                    # dados, treino e análise em sequência
```

Acrescente `--rapido` para um teste com ~10% dos dados e 2 épocas. Esses resultados vão para `resultados_modo_rapido/` e não valem para a entrega.

## 🚀 Guia de treino (PC Windows com GPU NVIDIA, pelo VS Code)

O VS Code só fornece o terminal: o treino usa a GPU da máquina. **Sem placa NVIDIA o treino não é viável** (em CPU levaria semanas).

### 1. Pré-requisitos
- Placa NVIDIA com driver atualizado (`nvidia-smi` no terminal precisa mostrar a placa).
- Python 3.12, Git e VS Code com a extensão Python.
- ~10 GB livres em disco (base + Tiny ImageNet ≈ 2 GB; checkpoints ≈ 5,5 GB).

### 2. Projeto fora do OneDrive
Copie ou clone o projeto para uma pasta fora do OneDrive (ex.: `C:\pp02`). O OneDrive tenta sincronizar os checkpoints, que são regravados a cada época, e pode travá-los na hora de salvar. No VS Code: *File → Open Folder* e abra o terminal com ``Ctrl+` ``.

### 3. Ambiente
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```
Se o PowerShell bloquear o script: `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`. No VS Code, escolha o interpretador do `venv` (*Ctrl+Shift+P → Python: Select Interpreter*).

Instale **primeiro** o PyTorch com CUDA, usando o comando de https://pytorch.org/get-started/locally/ (Windows → Pip → CUDA), por exemplo:
```powershell
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
```
Depois, as demais dependências:
```powershell
pip install -r requirements.txt
```

### 4. Conferir a GPU
```powershell
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
python main.py verificar
```
O primeiro comando precisa mostrar `True` (se a versão terminar em `+cpu`, refaça a instalação do PyTorch). O `verificar` testa as 4 redes com lote 64; se alguma der **"FALTOU MEMÓRIA"**, o lote só pode ser reduzido para **todas** as redes, com declaração no relatório.

### 5. Base de dados e partição
```powershell
python main.py dados
```
A base é baixada com o Git de [PlantVillage Dataset](https://github.com/spMohanty/PlantVillage-Dataset) (pasta `raw/color`). Para guardá-la em outro lugar, antes do comando: `$env:PP02_DADOS = "D:\datasets"`.

Confira a linha **"Imagens encontradas"**: deve dar ~54.300 em 38 classes. Se der menos, o download foi interrompido: apague a pasta `dados/` e rode de novo. A partição é gerada uma única vez em `resultados/particao.csv`.

### 6. Teste rápido
```powershell
python main.py treino --rapido
python main.py analise --rapido
```
Na primeira vez, baixa os pesos da ImageNet (~680 MB) e o Tiny ImageNet (~250 MB). Se terminar sem erro, está pronto para o treino oficial.

### 7. Treino oficial
Desative a suspensão do PC (*Configurações → Energia → Suspender: Nunca*) e deixe-o na tomada.

```powershell
python main.py treino
```
Ou por partes, nesta ordem:
```powershell
python main.py treino --exp exp3 exp4   # buscas de LR e de topologia, pré-treino e FolhaNet
python main.py treino --exp exp1
python main.py treino --exp exp2
```
- **Se o treino cair** (PC desligou, VS Code fechou, Ctrl+C), rode **o mesmo comando**: ele retoma da última época salva e pula as execuções já concluídas.
- Cada época imprime perda, acurácia e F1 de validação; ★ marca a melhor época. Em outro terminal, `nvidia-smi -l 5` mostra o uso da GPU.
- Tempo estimado: ~15 a 20 h de GPU no total. O `verificar` mostra os segundos por lote; multiplicando por ~590 lotes, tem-se o tempo mínimo de uma época.

### Buscas feitas antes do treino (rodam sozinhas, uma única vez)

| Busca | Quando roda | Arquivo gerado |
| --- | --- | --- |
| LR do treino do zero (ResNet-18, 3 valores × 5 épocas) | `exp1`, `exp3` ou `exp4` | `lr_escolhida.json` |
| LR do ajuste fino (ResNet-18 ImageNet, 3 valores × 5 épocas) | `exp2` ou `exp4` | `lr_escolhida_ajuste.json` |
| Variações da FolhaNet (4 variações × 5 épocas) | `exp3` ou `exp4` | `topologia_escolhida.json` |

Se o arquivo já existe, a busca não roda de novo.

### 8. Treinando em mais de um PC ou conta
1. **Um** PC roda primeiro as buscas (ex.: `--exp exp3 exp4`).
2. Assim que surgirem `particao.csv` e os 3 `.json` em `resultados/`, copie-os para o `resultados/` dos outros **antes** de eles começarem; senão cada um faz a própria busca e a comparação deixa de ser controlada.
3. Cada um roda o seu `--exp`.
4. No fim, junte tudo num único `resultados/`: `checkpoints/` (o `ultimo.pt` pode ficar de fora), `historicos/`, os `.json` e o `particao.csv`.

Se possível, use o mesmo modelo de GPU para todas as redes; senão o tempo por época (A3) não é comparável.

### 9. No Google Colab
Monte o Drive numa célula **antes** de rodar `!python main.py ...` e confira a linha "Resultados serão salvos em:": deve ser `/content/drive/MyDrive/PP02`. Se aparecer um caminho local, os resultados se perdem quando a sessão cair.

### 10. Análise final
O conjunto de **teste** só é usado uma vez, com os 8 modelos prontos. Depois que todos terminarem:
1. Em `src/config.py`, mude para `LIBERAR_TESTE = True` (depois disso nenhuma decisão pode ser revista).
2. Rode `python main.py analise`.

A análise usa, para cada execução, o `melhor.pt` (para calcular as predições) **ou** as predições já salvas em `resultados/predicoes/`. Para liberar o teste, é preciso ter o `melhor.pt` das execuções (as predições de teste ainda não existem).

## 📦 Saídas

Ficam em `resultados/`:

| Pasta | Conteúdo |
| --- | --- |
| `particao.csv` | partição fixa (arquivo, classe, conjunto) |
| `historicos/` | perda, acurácia e F1 de validação por época de cada execução |
| `checkpoints/` | pesos (`melhor.pt`, `ultimo.pt`) e resumo (`concluido.json`) de cada execução |
| `predicoes/` | probabilidades softmax de validação e teste (permitem refazer a análise sem os pesos) |
| `tabelas/` | tabelas `.csv` (análise exploratória, buscas, A1 a A6) |
| `figuras/` | figuras `.png` para o relatório e os slides |

As figuras da análise exploratória (contagem por classe, mosaico, aumento de dados) saem na etapa `dados`; as demais, na etapa `analise`.

## 🔁 Reproduzir as tabelas e figuras sem retreinar

A base e os pesos (`.pt`) não são versionados. Os pesos ficaram nas máquinas em que cada rede foi treinada e **não foram publicados**; no lugar deles, o repositório traz tudo o que a análise precisa:

| O que | Onde | Serve para |
| --- | --- | --- |
| Históricos de treino das 16 execuções | `resultados/historicos/` | curvas de aprendizado, resumo do treino, acurácia e F1 de validação de todas as redes (A1 e A2 do relatório) |
| Resumos de cada execução | `resultados/checkpoints/*/concluido.json` | lista de execuções concluídas, épocas, tempo e memória de GPU |
| Predições de validação (softmax) | `resultados/predicoes/*.npz` | A1 a A6 das 7 execuções com predições, sem precisar dos pesos |
| Partição e escolhas das buscas | `resultados/particao.csv`, `resultados/*.json` | mesma partição, mesma LR e mesma topologia |

Passos:
```powershell
python main.py dados     # baixa a base (as galerias de exemplos precisam das imagens)
python main.py analise   # refaz tabelas e figuras a partir dos históricos e das predições salvas
```
O treino não roda de novo: as execuções com `concluido.json` são puladas. Os tempos de predição (A3) dependem da máquina em que a análise roda.
