'''Topologia própria da equipe (Experimentos 3 e 4): FolhaNet.'''
import torch.nn as nn


# ------------------------------------------------------------------
# 4.2 Topologia própria: FolhaNet
# ------------------------------------------------------------------
class ConvBNReLU(nn.Sequential):
    '''Convolução + normalização em lote + (opcional) ReLU.
    grupos=c_in transforma a convolução em "depthwise" (um filtro por canal).'''
    def __init__(self, c_in, c_out, k=3, passo=1, grupos=1, ativacao=True):
        camadas = [nn.Conv2d(c_in, c_out, k, passo, padding=k // 2, groups=grupos, bias=False),
                   nn.BatchNorm2d(c_out)]   # bias=False: a BN já tem o deslocamento (beta)
        if ativacao:
            camadas.append(nn.ReLU(inplace=True))
        super().__init__(*camadas)

class BlocoResidualSeparavel(nn.Module):
    '''Bloco residual com duas convoluções separáveis em profundidade.
    ramo:   DW kxk (passo s) -> PW 1x1 -> DW kxk -> PW 1x1 (sem ReLU)
    atalho: identidade, ou AvgPool + Conv 1x1 quando muda a resolução/nº de canais'''
    def __init__(self, c_in, c_out, k, passo):
        super().__init__()
        self.ramo = nn.Sequential(
            ConvBNReLU(c_in, c_in, k, passo, grupos=c_in),          # depthwise: filtra cada canal no espaço
            ConvBNReLU(c_in, c_out, 1),                             # pointwise: mistura os canais
            ConvBNReLU(c_out, c_out, k, 1, grupos=c_out),           # depthwise
            ConvBNReLU(c_out, c_out, 1, ativacao=False),            # pointwise (ReLU só depois da soma)
        )
        if passo != 1 or c_in != c_out:
            self.atalho = nn.Sequential(
                nn.AvgPool2d(passo, ceil_mode=True) if passo > 1 else nn.Identity(),
                nn.Conv2d(c_in, c_out, 1, bias=False),
                nn.BatchNorm2d(c_out))
        else:
            self.atalho = nn.Identity()
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.relu(self.ramo(x) + self.atalho(x))   # soma residual: y = F(x) + x

class FolhaNet(nn.Module):
    '''CNN leve (≈1,8 M parâmetros) para diagnóstico de doenças foliares em celular.'''
    # (canais de saída, nº de blocos, tamanho do kernel depthwise) de cada estágio
    ESTAGIOS = [(64, 2, 3), (128, 3, 3), (256, 4, 5), (512, 2, 5)]

    def __init__(self, n_classes=38, canais_tronco=32, p_dropout=0.2):
        super().__init__()
        # Tronco: 224 -> 112
        self.tronco = nn.Sequential(ConvBNReLU(3, canais_tronco, 3, passo=2),
                                    ConvBNReLU(canais_tronco, canais_tronco, 3))
        # Estágios: 112 -> 56 -> 28 -> 14 -> 7 (o 1º bloco de cada estágio reduz a resolução)
        estagios, c_in = [], canais_tronco
        for c_out, n_blocos, k in self.ESTAGIOS:
            blocos = [BlocoResidualSeparavel(c_in if i == 0 else c_out, c_out, k, 2 if i == 0 else 1)
                      for i in range(n_blocos)]
            estagios.append(nn.Sequential(*blocos))
            c_in = c_out
        self.estagios = nn.Sequential(*estagios)
        # Cabeça: pooling global -> dropout -> densa (o softmax fica na perda/avaliação)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(p_dropout)
        self.classificador = nn.Linear(c_in, n_classes)
        self._inicializar_pesos()

    def _inicializar_pesos(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')  # He: adequada à ReLU
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight); nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01); nn.init.zeros_(m.bias)
        # gamma = 0 na última BN de cada ramo residual: o bloco começa como identidade
        for m in self.modules():
            if isinstance(m, BlocoResidualSeparavel):
                nn.init.zeros_(m.ramo[-1][1].weight)

    def forward(self, x):
        x = self.tronco(x)
        x = self.estagios(x)
        x = self.pool(x).flatten(1)        # (N, 512, 7, 7) -> (N, 512)
        return self.classificador(self.dropout(x))


# ------------------------------------------------------------------
# 4.3 Campo receptivo (usado na documentação da FolhaNet, em modelos.py)
# ------------------------------------------------------------------
def campo_receptivo(modelo):
    '''Campo receptivo teórico do caminho principal: r <- r + (k-1)·d·j ; j <- j·s
    (j = "salto" acumulado em pixels de entrada). Ignora os atalhos (1×1, não ampliam o campo).'''
    r, j = 1, 1
    for nome, m in modelo.named_modules():
        if 'atalho' in nome:
            continue
        if isinstance(m, (nn.Conv2d, nn.MaxPool2d, nn.AvgPool2d)):
            k = m.kernel_size if isinstance(m.kernel_size, int) else m.kernel_size[0]
            s = m.stride if isinstance(m.stride, int) else m.stride[0]
            d = m.dilation if isinstance(getattr(m, 'dilation', 1), int) else m.dilation[0]
            r += (k - 1) * d * j
            j *= s
    return r, j
