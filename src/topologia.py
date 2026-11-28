'''Topologia própria da equipe (Experimentos 3 e 4): FolhaNet.

Decisões (justificadas no relatório):
  D1 Tronco: conv 3×3 comum com passo 2 (224 -> 112) + conv separável 3×3 (barata em 112×112).
     A 2ª redução (112 -> 56) é feita pela depthwise com passo 2 do 1º bloco, uma redução
     APRENDIDA, no lugar do max-pooling da ResNet-18 (fixo, sem pesos). Resoluções dos
     estágios iguais às da ResNet-18: 56, 28, 14, 7.
  D2 Bloco residual com 2 convoluções separáveis em profundidade: poucos parâmetros (celular)
     e atalho que estabiliza o treino do zero.
  D3 Larguras 64 -> 128 -> 256 -> 512 (1,46 M parâmetros e 0,245 GMACs, ~13% da ResNet-18;
     limite: 5 M).
  D4 Kernel 3×3 em todas as convoluções depthwise.
  D5 Profundidade 2, 2, 2, 2 blocos por estágio.
  D6 Atalho com redução: média 2×2 + conv 1×1 (não descarta pixels).
  D7 Dropout 0,2 antes da camada densa.
  D8 Inicialização Kaiming + gamma = 0 na última BN de cada ramo (bloco começa como identidade).
'''
import torch.nn as nn


# ------------------------------------------------------------------
# Peça 1: Conv -> BatchNorm -> ReLU
# ------------------------------------------------------------------
class ConvBNReLU(nn.Sequential):
    '''Convolução + normalização em lote + ReLU (opcional).

    c_in, c_out : canais de entrada e de saída
    k           : tamanho do filtro (k×k)
    passo       : 1 mantém a resolução; 2 reduz pela metade
    grupos      : 1 = convolução comum; grupos = c_in = convolução DEPTHWISE (um filtro por canal)
    ativacao    : False para não aplicar a ReLU (usado no fim do ramo residual)
    '''
    def __init__(self, c_in, c_out, k=3, passo=1, grupos=1, ativacao=True):
        camadas = [
            # padding = k // 2 mantém o tamanho quando passo = 1 (ex.: k=3 -> 1 pixel de borda)
            # bias=False: a BN logo depois já tem um deslocamento (beta), o viés seria redundante
            nn.Conv2d(c_in, c_out, k, passo, padding=k // 2, groups=grupos, bias=False),
            nn.BatchNorm2d(c_out),
        ]
        if ativacao:
            camadas.append(nn.ReLU(inplace=True))
        super().__init__(*camadas)


# ------------------------------------------------------------------
# Peça 2: bloco residual com 2 convoluções separáveis
# ------------------------------------------------------------------
class BlocoResidualSeparavel(nn.Module):
    '''y = ReLU( F(x) + atalho(x) )

    Ramo F (duas convoluções separáveis = depthwise + pointwise, duas vezes):
        DW 3×3 (passo s) -> PW 1×1 -> DW 3×3 -> PW 1×1 (sem ReLU)
    Atalho:
        identidade, se o formato não muda;
        média 2×2 + conv 1×1 + BN, se muda a resolução e/ou o nº de canais.
    '''
    def __init__(self, c_in, c_out, k=3, passo=1):
        super().__init__()
        self.ramo = nn.Sequential(
            ConvBNReLU(c_in, c_in, k, passo, grupos=c_in),     # depthwise: filtra cada canal no espaço
            ConvBNReLU(c_in, c_out, 1),                        # pointwise: mistura os canais
            ConvBNReLU(c_out, c_out, k, 1, grupos=c_out),      # depthwise
            ConvBNReLU(c_out, c_out, 1, ativacao=False),       # pointwise, SEM ReLU (vem depois da soma)
        )
        if passo != 1 or c_in != c_out:
            self.atalho = nn.Sequential(
                # reduz usando TODOS os pixels; ceil_mode=True arredonda para cima, como a conv
                # com passo 2 faz em tamanhos ímpares (ex.: 75 -> 38), senão a soma falha
                nn.AvgPool2d(passo, ceil_mode=True) if passo > 1 else nn.Identity(),
                nn.Conv2d(c_in, c_out, 1, bias=False),                  # ajusta o nº de canais
                nn.BatchNorm2d(c_out),
            )
        else:
            self.atalho = nn.Identity()                                 # x passa sem alteração
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.relu(self.ramo(x) + self.atalho(x))


# ------------------------------------------------------------------
# A rede completa
# ------------------------------------------------------------------
class FolhaNet(nn.Module):
    '''CNN leve para diagnóstico de doenças foliares em celular.

    Formato com entrada 224×224:
        tronco      3×224×224 -> 32×112×112
        estágio 1          -> 64×56×56
        estágio 2          -> 128×28×28
        estágio 3          -> 256×14×14
        estágio 4          -> 512×7×7
        pooling global     -> 512
        dropout + densa    -> 38 (o softmax é aplicado na perda e na avaliação)
    '''
    # Configuração de cada estágio: (canais de saída, nº de blocos, kernel depthwise)
    ESTAGIOS = [(64, 2, 3), (128, 2, 3), (256, 2, 3), (512, 2, 3)]

    def __init__(self, n_classes=38, estagios=None, canais_tronco=32, p_dropout=0.2):
        super().__init__()
        # Permite passar outra configuração (útil para as variações da busca de topologia)
        self.config_estagios = estagios or self.ESTAGIOS

        # Tronco: a 1ª conv é COMUM (com 3 canais de entrada a separável não economiza nada;
        # é ela que mistura R, G e B) e reduz 224 -> 112. A 2ª é separável (depthwise +
        # pointwise), como na MobileNetV1: como conv comum ela custava 34% das operações da rede (D1).
        self.tronco = nn.Sequential(
            ConvBNReLU(3, canais_tronco, 3, passo=2),
            ConvBNReLU(canais_tronco, canais_tronco, 3, grupos=canais_tronco),   # depthwise
            ConvBNReLU(canais_tronco, canais_tronco, 1),                         # pointwise
        )

        # Estágios: o 1º bloco de cada estágio usa passo 2 (reduz a resolução e muda os canais);
        # os demais mantêm o formato e usam o atalho identidade.
        estagios, c_in = [], canais_tronco
        for c_out, n_blocos, k in self.config_estagios:
            blocos = []
            for i in range(n_blocos):
                if i == 0:
                    blocos.append(BlocoResidualSeparavel(c_in, c_out, k, passo=2))
                else:
                    blocos.append(BlocoResidualSeparavel(c_out, c_out, k, passo=1))
            estagios.append(nn.Sequential(*blocos))
            c_in = c_out
        self.estagios = nn.Sequential(*estagios)

        # Cabeça: pooling global -> dropout -> densa.
        # O pooling global tira a média de cada canal, seja qual for a altura × largura:
        # por isso a rede aceita 64×64, 224×224 ou 299×299 sem mudar nada.
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(p_dropout)
        self.classificador = nn.Linear(c_in, n_classes)

        self._inicializar_pesos()

    def _inicializar_pesos(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                # Kaiming (He): mantém a variância das ativações estável com ReLU
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)     # gamma = 1
                nn.init.zeros_(m.bias)      # beta  = 0
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.zeros_(m.bias)
        # gamma = 0 na ÚLTIMA BN de cada ramo: no início F(x) = 0, então y = ReLU(x)
        # e cada bloco começa como (quase) identidade; a rede "aprende a usar" os blocos aos poucos.
        for m in self.modules():
            if isinstance(m, BlocoResidualSeparavel):
                ultima_bn = m.ramo[-1][1]           # ramo[-1] = último ConvBNReLU; [1] = sua BN
                nn.init.zeros_(ultima_bn.weight)

    def forward(self, x):
        x = self.tronco(x)                  # (N, 3, 224, 224) -> (N, 32, 112, 112)
        x = self.estagios(x)                # -> (N, 512, 7, 7)
        x = self.pool(x).flatten(1)         # -> (N, 512)
        x = self.dropout(x)
        return self.classificador(x)        # -> (N, 38)  logits (o softmax fica na perda)


# ------------------------------------------------------------------
# Campo receptivo teórico (documentação, requisito 3)
# ------------------------------------------------------------------
def campo_receptivo(modelo):
    '''Percorre as convoluções do caminho principal, em ordem, aplicando:
        r <- r + (k - 1) · j      (r = campo receptivo, começa em 1 pixel)
        j <- j · passo            (j = "salto" acumulado em pixels da entrada)
    Os atalhos são ignorados: só têm convoluções 1×1, que não ampliam o campo.'''
    r, j = 1, 1
    for nome, m in modelo.named_modules():
        if 'atalho' in nome:
            continue
        if isinstance(m, nn.Conv2d):
            k = m.kernel_size[0]
            s = m.stride[0]
            r += (k - 1) * j
            j *= s
    return r, j
