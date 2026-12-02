# 🌿 Diagnóstico de Doenças Foliares com Redes Convolucionais e Transferência de Aprendizado

Projeto Prático 02 (PP02) da disciplina **RUS0310 – Aprendizado de Máquina** (UFC, Campus de Russas, 2026.2).

**Equipe:** Beatriz Gomes de Menezes, Iara Pricila dos Santos da Silva, William Sousa Lavor e Carol Lima Fonseca.

- **Repositório público:** <https://github.com/Biatriz1104/CNN>
- **Relatório técnico:** fonte em LaTeX em [`relatorio/relatorio.tex`](relatorio/relatorio.tex) (figuras em `relatorio/figuras/`; `relatorio/relatorio_overleaf.zip` sobe direto no Overleaf em *New Project → Upload Project*). O PDF final foi entregue à parte.

```powershell
git clone https://github.com/Biatriz1104/CNN.git
cd CNN
```

## 🎯 O que o projeto faz

Doenças foliares causam perdas importantes na agricultura, e o diagnóstico costuma depender de um especialista em campo. A ideia é um aplicativo que reconheça a doença a partir de uma foto da folha tirada com o celular.

O projeto constrói classificadores que recebem a imagem de uma folha e predizem **uma entre 38 classes**, cada uma formada por uma **cultura + condição** (uma doença específica ou folha sadia). São comparadas **três arquiteturas consagradas** (ResNet-18, VGG-16 e InceptionV3) e **uma topologia projetada pela equipe** (a FolhaNet), cada uma treinada **do zero** e com **transferência de aprendizado**: 4 experimentos, 8 modelos e 16 execuções (com as sementes).

O objetivo não é maximizar a acurácia, que já passa de 99% em trabalhos publicados nesta base, e sim responder com evidência experimental a três perguntas do enunciado:

1. **Quanto vale a transferência de aprendizado**, e se o ganho é o mesmo para todas as arquiteturas.
2. Se uma **rede menor, projetada pela equipe**, compete com as consagradas quando o **custo de execução** também entra na conta.
3. O que as **métricas por classe** revelam sobre o que os modelos de fato aprenderam (espécie ou sintoma).

Tudo é feito em Python 3 com PyTorch e torchvision, por um pipeline completo que vai da imagem bruta à recomendação final e roda por script, com um único comando.

## 🌱 Base de dados: PlantVillage (versão colorida)

| Item | Valor |
| --- | --- |
| Fonte | [PlantVillage Dataset](https://github.com/spMohanty/PlantVillage-Dataset), pasta `raw/color` (Hughes e Salathé, 2015; Mohanty et al., 2016) |
| Aquisição | folhas destacadas da planta, fotografadas em laboratório sobre fundo uniforme |
| Imagens | 54.305 na pasta; **54.284** após remover 21 duplicatas exatas (RGB, 256×256) |
| Classes | **38** (26 doenças + 12 sadias) de **14 culturas**; alvo = nome da pasta, ex.: `Tomato___Late_blight` |
| Desbalanceamento | de **152** imagens (batata sadia) a **5.507** (laranja com *greening*), cerca de 36× |
| Culturas de classe única | mirtilo, framboesa e soja (só sadia), laranja e abóbora (só uma doença): reconhecer a espécie basta para acertar |
| Partição | estratificada 70/15/15, semente 42, gerada **uma única vez** em `resultados/particao.csv`: **37.998** treino, **8.143** validação, **8.143** teste |

**Riscos de vazamento (discutidos como limitação):** a base tem várias fotos da mesma folha e a partição é por imagem, então a mesma folha pode cair no treino e no teste. Cópias com aumento de dados *offline* (como a *New Plant Diseases Dataset*) **não** foram usadas.

## 🧪 Os quatro experimentos

| Exp. | Modelos | Pesos iniciais | Treino na PlantVillage |
| --- | --- | --- | --- |
| 1 | ResNet-18, VGG-16 (BN), InceptionV3 | aleatórios | rede inteira, do zero |
| 2 | ResNet-18, VGG-16 (BN), InceptionV3 | ImageNet-1k (pesos oficiais do torchvision) | rede inteira, ajuste fino |
| 3 | FolhaNet (própria) | aleatórios | rede inteira, do zero |
| 4 | FolhaNet (própria) | pré-treino da equipe no Tiny ImageNet (64×64) | rede inteira, ajuste fino |

Em todos, a saída é uma camada densa de 38 neurônios com *softmax*. **Sementes:** ResNet-18 e FolhaNet com 42, 43 e 44 (média ± desvio); VGG-16 e InceptionV3 com 42.

**Como ler a grade** (é assim que a análise é organizada):

| Comparação | O que isola |
| --- | --- |
| Exp. 1 × Exp. 2 | valor da transferência nas arquiteturas consagradas |
| Exp. 3 × Exp. 4 | valor da transferência na topologia própria |
| Exp. 1 × Exp. 3 | arquiteturas sem pré-treino |
| Exp. 2 × Exp. 4 | muda **dois fatores** ao mesmo tempo (arquitetura e base de origem: ImageNet-1k com ~1,28 M imagens × Tiny ImageNet com 100 mil) |

## 📐 Protocolo experimental: o que foi pedido e como foi feito

**Comparação controlada:** entre os Exp. 1 e 2 (e entre 3 e 4) tudo é idêntico (partição, resolução, aumento de dados, normalização, lote, otimizador, orçamento e critério de parada). A única diferença é a taxa de aprendizado, declarada e justificada.

| Exigência do enunciado | Como foi atendida |
| --- | --- |
| Partição estratificada 70/15/15, semente fixa, gerada uma vez | semente 42, `resultados/particao.csv` usado por todos os experimentos |
| Papel de cada conjunto | treino ajusta os pesos; validação escolhe épocas, LR, topologia e modelo final; **teste usado uma única vez**, com os 16 modelos congelados |
| Métrica de decisão: F1 macro de validação | escolhe época, hiperparâmetros, versão da FolhaNet e modelo final; a acurácia seria enganosa com 152 a 5.507 imagens por classe |
| Laço de treino explícito | *forward*, entropia cruzada, retropropagação e atualização escritos à mão em `src/treino.py` (sem `fit()` ou `Trainer`) |
| Parada antecipada, orçamento e paciência declarados, checkpoint da melhor época | até 30 épocas, paciência de 6 épocas sem melhora da F1 macro de validação, `melhor.pt` = melhor época |
| Curvas de perda/acurácia (treino e validação) e F1 por época, indicando o sobreajuste | `resultados/figuras/curvas_*.png` (melhor época em verde, menor perda de validação em vermelho) |
| Aumento de dados *online*, só no treino, com justificativa agronômica | recorte aleatório (75–100%), espelhamentos, rotações de 90°, brilho e contraste ±15%; **sem** mudar matiz ou saturação, porque clorose e necrose são mudanças de cor |
| Normalização com estatísticas da ImageNet em todos os experimentos | aplicada em treino, validação e teste |
| Exp. 2: trocar a saída de 1.000 classes por 38 (na InceptionV3, também a auxiliar) | feito nas três redes |
| InceptionV3: perda auxiliar e resolução 299×299 | perda = principal + 0,4 × auxiliar; 299×299 contra 224×224 das demais, declarado como fator de confusão |
| VGG-16 com normalização em lote | `vgg16_bn`, declarada |
| Busca de hiperparâmetros com orçamento declarado | LR: 3 valores × 5 épocas na ResNet-18, para cada cenário → **0,03** (do zero) e **0,003** (ajuste fino), transferidas para as demais |
| Três sementes para ResNet-18 e topologia própria | 42, 43 e 44, com média ± desvio |
| Precisão mista e checkpoint a cada época | `torch.autocast` (float16), `ultimo.pt` por época |
| Pipeline por script, um único comando, que retoma do último checkpoint | `python main.py tudo`; rodar de novo retoma da última época e pula execuções concluídas |

Demais escolhas do protocolo: lote 64, SGD com momento de Nesterov (0,9), *weight decay* 5×10⁻⁴, aquecimento linear de 2 épocas + decaimento cosseno, limite da norma do gradiente em 5,0, treino completo (sem subamostra). Os valores ficam em `src/config.py`.

## 🍃 Topologia própria: FolhaNet

CNN leve pensada para rodar num celular: **blocos residuais** (para treinar do zero com estabilidade) com **convoluções separáveis em profundidade** (poucos parâmetros e operações), implementada do zero em `src/topologia.py`.

| Exigência do enunciado | FolhaNet |
| --- | --- |
| `nn.Module` próprio, sem importar camadas ou pesos de outra rede | ✔ |
| No máximo 5 milhões de parâmetros | **1.514.822** (13,5% da ResNet-18, 1,1% da VGG-16); 0,27 GMAC por imagem 224×224 |
| Pooling global + densa + *softmax*, aceitando resoluções diferentes | ✔ (funciona em 64, 224 e 299) |
| Diagrama, tabela camada a camada, campo receptivo e justificativa de cada escolha | no relatório (Seção 6); tabela em `resultados/tabelas/folhanet_camada_a_camada.csv`; campo receptivo teórico de **847×847 px** |
| Variações testadas com orçamento declarado, escolha pela validação do Exp. 3 | 4 variações × 5 épocas (base, rasa, larga, kernel 5×5) → **kernel 5×5** (`busca_topologia.csv`) |
| Mesma versão nos Exp. 3 e 4, só a camada de saída muda | ✔ |

**Pré-treino do Exp. 4:** Tiny ImageNet (200 classes, 100.000 imagens, sem plantas doentes), na resolução nativa 64×64, 20 épocas, 15,6 min de GPU numa Tesla T4; acurácia de validação **top-1 de 50,96%** e **top-5 de 76,34%** (`pretreino_tiny_imagenet.csv`). Depois, a saída de 200 classes é trocada por uma de 38 e a rede inteira é ajustada na PlantVillage.

## 🚫 Restrições do enunciado respeitadas

- **Modelos:** só ResNet-18, VGG-16 e InceptionV3 (Exp. 1 e 2) e a topologia própria (Exp. 3 e 4). Nenhuma outra arquitetura, classificador ou *ensemble*, nem como comparação (MobileNet e EfficientNet aparecem só em trabalhos futuros).
- **Pesos de terceiros:** só os oficiais da ImageNet-1k, e só no Exp. 2. Nenhum peso treinado na PlantVillage ou em outra base de doenças de plantas.
- **Base:** só a versão colorida original; nenhuma cópia com aumento de dados já aplicado.
- **Bibliotecas:** torchvision para leitura de imagens, transformações, as três arquiteturas e os pesos ImageNet; scikit-learn para as métricas. Laço de treino e topologia são de implementação própria.
- **Ferramentas de IA:** uso declarado no relatório (Seção 1.2), indicando o que foi gerado e como foi revisado.
- **Não versionados:** a base de dados e os pesos treinados (`.pt`); ver [Pesos](#pesos).

## 📊 Análises pedidas (A1 a A6)

Os números de teste foram calculados uma única vez, com os 16 modelos congelados. Arquivos em `resultados/tabelas/` e `resultados/figuras/`.

| Item | O que o enunciado pede | Onde está |
| --- | --- | --- |
| **A1** Tabela geral | 8 modelos, validação e teste: acurácia, precisão, sensibilidade, F1 macro e AUC macro; IC 95% da F1 de teste por *bootstrap* (1.000 reamostragens) | `A1_tabela_geral_por_rede.csv`, `A1_metricas_por_execucao.csv`, `05_metricas_por_rede.png` |
| **A2** Valor da transferência | ganho de F1 do Exp. 1→2 e 3→4, McNemar no teste (semente principal), épocas até a melhor validação | `A2_valor_transferencia.csv`, `A2_mcnemar_transferencia.csv`, `05b_transferencia_curvas.png` |
| **A3** Desempenho × custo | parâmetros, tempo por época, memória de GPU, tempo de predição de 1.000 imagens (GPU e CPU), gráfico F1 × tempo | `A3_desempenho_custo.csv`, `06_f1_vs_tempo_predicao.png` |
| **A4** Métricas por classe e ROC | F1 e AUC por classe do melhor modelo de cada experimento; ROC micro/macro e das 5 classes de menor AUC | `A4_por_classe_*.csv`, `07_roc_*.png` |
| **A5** Modelo final | matriz de confusão normalizada no teste, 10 pares mais confundidos, separando confusões dentro da cultura e entre culturas | `A5_*.csv`, `09_matriz_confusao_modelo_final.png`, `10_tipos_de_erro.png`, `12_exemplos_*.png` |
| **A6** Espécie ou sintoma | culturas de classe única × culturas com várias condições | `A6_*.csv`, `13_especie_vs_sintoma.png` |
| Exp. 1 × Exp. 3 | McNemar entre as consagradas do zero e a FolhaNet do zero | `mcnemar_exp1_vs_exp3.csv`, `08_matrizes_confusao_por_rede.png` |

**Discussão crítica (Seção 8 do relatório):** custo de cada tipo de erro num aplicativo de diagnóstico e onde ele aparece na matriz de confusão; modelo recomendado e uso no campo; ausência de culturas do Ceará (caju, feijão-caupi, mandioca, banana, melão) e o que seria preciso coletar.

## ✅ Principais resultados

| Exp. | ResNet-18 | VGG-16 (BN) | InceptionV3 | FolhaNet |
| --- | --- | --- | --- | --- |
| 1 (do zero) | 0,9961 ± 0,0005 | 0,9948 | 0,9970 | — |
| 2 (ImageNet) | 0,9954 ± 0,0016 | 0,9955 | 0,9935 | — |
| 3 (do zero) | — | — | — | **0,9964 ± 0,0004** |
| 4 (Tiny ImageNet) | — | — | — | 0,9946 ± 0,0012 |

*F1 macro no teste (média ± desvio entre sementes onde há 3).*

1. **Transferência:** os pesos da ImageNet aceleram muito a convergência (99% da melhor F1 em 4–5 épocas, contra 12–18 do zero), mas não melhoraram o desempenho final de forma significativa em nenhuma consagrada (McNemar com correção de Holm). Na FolhaNet, o pré-treino no Tiny ImageNet **piorou** o resultado (p = 0,032 com Holm).
2. **Topologia própria × consagradas:** a FolhaNet do zero empata estatisticamente com as consagradas no teste, com 1,1% dos parâmetros da VGG-16 e prevendo cerca de 8× mais rápido que ela em CPU (6,5 ms por imagem).
3. **Por classe:** a dificuldade está em distinguir doenças **dentro da mesma cultura** (sobretudo cercosporiose × helmintosporiose do milho); a espécie é reconhecida com acurácia acima de 99,96%.

**Modelo final** (escolhido pela F1 macro de validação): FolhaNet do Exp. 3, semente 42 (`exp3_folhanet_s42`). No teste: F1 macro 0,9962 (IC 95% de 0,9942 a 0,9980), 19 erros em 8.143 imagens e nenhuma folha doente predita como sadia.

## 📌 Estado da entrega

| Entregável | Situação |
| --- | --- |
| Código-fonte (repositório público, README, `requirements.txt`, sementes, `particao.csv`, artefatos) | este repositório |
| Relatório técnico (PDF) | entregue à parte; fonte em `relatorio/` |
| Slides e demonstração ao vivo | demonstração: `python main.py prever demo/tomate.jpg` (seção Comandos, abaixo) |

- **Treinos:** as 16 execuções dos 4 experimentos terminaram, e também as buscas de LR e de topologia e o pré-treino no Tiny ImageNet (35,7 h de GPU no total). Os históricos de todas estão em `resultados/historicos/`. A ResNet-18 e a InceptionV3 do Exp. 2 foram refeitas numa Tesla T4 para salvar pesos e predições; as execuções anteriores foram descartadas.
- **Predições salvas** (`resultados/predicoes/*.npz`): validação e teste das **16 execuções**. Todas as análises usam essas predições.
- **Teste:** no repositório, `LIBERAR_TESTE` está `False` em `src/config.py`; para refazer as tabelas e figuras de teste, mude para `True` (ver [Reproduzir](#-reproduzir-as-tabelas-e-figuras-sem-retreinar)).
- **Divergência conhecida:** na InceptionV3 do Exp. 1, a F1 de validação recalculada a partir do checkpoint (0,9980) não bate com a registrada no histórico de treino (0,9870). Nos Exp. 2 a 4, histórico e predições coincidem. A divergência está declarada no relatório (Seção 7.1 e Limitações).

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
│   ├── prever.py            # demonstração: classifica imagens novas com o modelo final
│   └── experimentos/
│       ├── __init__.py
│       ├── exp1.py
│       ├── exp2.py
│       ├── exp3.py
│       └── exp4.py
├── demo/                    # imagem usada na demonstração (tomate.jpg)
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
python main.py prever demo/tomate.jpg  # demonstração: o modelo final classifica uma imagem nova
```

Na demonstração, `--modelo exp2_vgg16_bn_s42` escolhe outra execução, `--top 3` muda quantas classes aparecem e `--mostrar` abre a figura numa janela; a figura é salva em `resultados/figuras/demo/`. A etapa `prever` não precisa da base, só do `particao.csv` e do `melhor.pt` da execução (ver [Pesos](#pesos)).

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
- Tempo: o projeto completo usou 35,7 h de GPU (21 h só no Exp. 1, numa RTX 5070 Laptop). O `verificar` mostra os segundos por lote; multiplicando por ~590 lotes, tem-se o tempo mínimo de uma época.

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


### 10. Análise final
O conjunto de **teste** só é usado uma vez, com as 16 execuções prontas. Depois que todas terminarem:
1. Em `src/config.py`, mude para `LIBERAR_TESTE = True` (depois disso nenhuma decisão pode ser revista).
2. Rode `python main.py analise`.

A análise usa, para cada execução, as predições já salvas em `resultados/predicoes/` ou, se elas não existirem, o `melhor.pt` (para calculá-las). Neste projeto, as predições de validação e de teste das 16 execuções já estão salvas.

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

A base e os pesos (`.pt`) não são versionados. No lugar dos pesos, o repositório traz tudo o que a análise precisa:

| O que | Onde | Serve para |
| --- | --- | --- |
| Históricos de treino das 16 execuções | `resultados/historicos/` | curvas de aprendizado, resumo do treino, F1 na época 1 e épocas até 99% da melhor F1 (A2) |
| Resumos de cada execução | `resultados/checkpoints/*/concluido.json` | lista de execuções concluídas, épocas, tempo e memória de GPU |
| Predições de validação e teste (softmax) das 16 execuções | `resultados/predicoes/*.npz` | A1 a A6, McNemar e IC por *bootstrap*, sem precisar dos pesos |
| Partição e escolhas das buscas | `resultados/particao.csv`, `resultados/*.json` | mesma partição, mesma LR e mesma topologia |

Passos:
```powershell
python main.py dados     # baixa a base (as galerias de exemplos precisam das imagens)
# em src/config.py: LIBERAR_TESTE = True  (sem isso, a análise sai só na validação)
python main.py analise   # refaz tabelas e figuras a partir dos históricos e das predições salvas
```
O treino não roda de novo: as execuções com `concluido.json` são puladas. Os tempos de predição (A3) são medidos com a arquitetura de cada rede, sem precisar dos pesos, e dependem da máquina em que a análise roda.

### Pesos

Os `melhor.pt` ficaram nas máquinas em que cada rede foi treinada e não estão no repositório. Eles só são necessários para a demonstração (`python main.py prever`) e para recalcular as predições do zero. Para a demonstração, coloque o `melhor.pt` do modelo final em `resultados/checkpoints/exp3_folhanet_s42/` (a pasta já tem o `concluido.json`).
