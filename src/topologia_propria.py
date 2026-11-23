"""Topologia própria: FolhaNet (Experimentos 3 e 4).

Requisitos do enunciado: nn.Module próprio, <= 5 M parâmetros, pooling global +
densa no fim (aceita qualquer resolução) e pensada para rodar num celular.

| Componente            | Escolha                                         | Por quê |
|-----------------------|-------------------------------------------------|---------|
| Tronco                | 2 conv 3×3 (1ª com passo 2), 32 canais          | reduz a resolução cedo (224->112), onde a computação é mais cara |
| Bloco básico          | residual separável: DW k×k -> PW 1×1 -> DW k×k -> PW 1×1 | separável custa ~1/C_out + 1/k² de uma conv comum (~8-9× menos p/ k=3); atalho facilita o treino do zero |
| Atalho c/ mudança     | AvgPool (passo 2) + conv 1×1                    | ajusta resolução/canais sem descartar 3/4 dos pixels |
| 4 estágios            | 64->128->256->512 canais, [2, 3, 4, 2] blocos   | pirâmide clássica; o estágio 14×14 é o mais profundo (lesões viram padrões) |
| Kernel 5×5 (est. 3-4) | depthwise 5×5                                   | amplia o campo receptivo quase de graça |
| γ = 0 na última BN    | cada bloco começa como identidade               | estabiliza o início do treino do zero |
| Cabeça                | GAP -> Dropout(0,2) -> Linear(512, 38)          | aceita qualquer resolução (Exp. 4); dropout regulariza |

Documentação para o relatório (tabela camada a camada + campo receptivo):
    python -m src.topologia_propria
"""
import pandas as pd
import torch
import torch.nn as nn


class ConvBNReLU(nn.Sequential):
    """Convolução + normalização em lote + (opcional) ReLU.
    grupos=c_in transforma a convolução em "depthwise" (um filtro por canal)."""
    def __init__(self, c_in, c_out, k=3, passo=1, grupos=1, ativacao=True):
        camadas = [nn.Conv2d(c_in, c_out, k, passo, padding=k // 2, groups=grupos, bias=False),
                   nn.BatchNorm2d(c_out)]   # bias=False: a BN já tem o deslocamento (beta)
        if ativacao:
            camadas.append(nn.ReLU(inplace=True))
        super().__init__(*camadas)


class BlocoResidualSeparavel(nn.Module):
    """Bloco residual com duas convoluções separáveis em profundidade.
    ramo:   DW kxk (passo s) -> PW 1x1 -> DW kxk -> PW 1x1 (sem ReLU)
    atalho: identidade, ou AvgPool + Conv 1x1 quando muda a resolução/nº de canais"""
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


# ---------------------------------------------------------------------------
# Variantes testadas até a versão final (enunciado 4.1, item 4)
# Cada uma muda UMA coisa em relação à "base", para isolar o efeito daquela escolha.
# Estágio = (canais de saída, nº de blocos, kernel depthwise).
# A escolhida pela F1 de validação do Exp. 3 vai em config.VARIANTE_FOLHANET.
# ---------------------------------------------------------------------------
VARIANTES = {
    "base":     {"estagios": [(64, 2, 3), (128, 3, 3), (256, 4, 5), (512, 2, 5)]},
    "k3":       {"estagios": [(64, 2, 3), (128, 3, 3), (256, 4, 3), (512, 2, 3)]},   # sem 5×5
    "estreita": {"estagios": [(32, 2, 3), (64, 3, 3), (128, 4, 5), (256, 2, 5)]},   # metade dos canais
    "rasa":     {"estagios": [(64, 1, 3), (128, 2, 3), (256, 2, 5), (512, 1, 5)]},  # menos blocos
}


class FolhaNet(nn.Module):
    """CNN leve (≈1,8 M parâmetros na variante "base") para diagnóstico de doenças foliares em celular."""
    # (canais de saída, nº de blocos, tamanho do kernel depthwise) de cada estágio
    ESTAGIOS = VARIANTES["base"]["estagios"]

    def __init__(self, n_classes=38, canais_tronco=32, p_dropout=0.2, estagios=None):
        super().__init__()
        self.cfg_estagios = list(estagios or self.ESTAGIOS)
        # Tronco: 224 -> 112
        self.tronco = nn.Sequential(ConvBNReLU(3, canais_tronco, 3, passo=2),
                                    ConvBNReLU(canais_tronco, canais_tronco, 3))
        # Estágios: 112 -> 56 -> 28 -> 14 -> 7 (o 1º bloco de cada estágio reduz a resolução)
        estagios, c_in = [], canais_tronco
        for c_out, n_blocos, k in self.cfg_estagios:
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
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")  # He: adequada à ReLU
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.zeros_(m.bias)
        # gamma = 0 na última BN de cada ramo residual: o bloco começa como identidade
        for m in self.modules():
            if isinstance(m, BlocoResidualSeparavel):
                nn.init.zeros_(m.ramo[-1][1].weight)

    def forward(self, x):
        x = self.tronco(x)
        x = self.estagios(x)
        x = self.pool(x).flatten(1)        # (N, 512, 7, 7) -> (N, 512)
        return self.classificador(self.dropout(x))


# ---------------------------------------------------------------------------
# Documentação para o relatório
# ---------------------------------------------------------------------------
def contar_parametros(modelo):
    return sum(p.numel() for p in modelo.parameters() if p.requires_grad)


def tabela_camadas(modelo, tam=224):
    """Saída (C×H×W) e nº de parâmetros bloco a bloco, via ganchos de forward."""
    linhas, ganchos = [], []

    def registrar(nome):
        def gancho(modulo, entrada, saida):
            linhas.append({"camada": nome, "saída (C×H×W)": "×".join(map(str, saida.shape[1:])),
                          "parâmetros": contar_parametros(modulo)})
        return gancho

    for i, m in enumerate(modelo.tronco):
        ganchos.append(m.register_forward_hook(registrar(f"tronco.{i} (conv 3×3)")))
    for e, estagio in enumerate(modelo.estagios):
        k = modelo.cfg_estagios[e][2]
        for b, bloco in enumerate(estagio):
            ganchos.append(bloco.register_forward_hook(
                registrar(f"estágio {e + 1}, bloco {b + 1} (sep. {k}×{k})")))
    ganchos.append(modelo.pool.register_forward_hook(registrar("pooling global (média)")))
    ganchos.append(modelo.classificador.register_forward_hook(registrar("densa + softmax")))
    modelo.eval()
    with torch.no_grad():
        modelo(torch.zeros(1, 3, tam, tam))
    for g in ganchos:
        g.remove()
    return pd.DataFrame(linhas)


def campo_receptivo(modelo):
    """Campo receptivo teórico do caminho principal: r <- r + (k-1)·d·j ; j <- j·s
    (j = salto acumulado em pixels de entrada). Ignora os atalhos (1×1)."""
    r, j = 1, 1
    for nome, m in modelo.named_modules():
        if "atalho" in nome:
            continue
        if isinstance(m, (nn.Conv2d, nn.MaxPool2d, nn.AvgPool2d)):
            k = m.kernel_size if isinstance(m.kernel_size, int) else m.kernel_size[0]
            s = m.stride if isinstance(m.stride, int) else m.stride[0]
            d = getattr(m, "dilation", 1)
            d = d if isinstance(d, int) else d[0]
            r += (k - 1) * d * j
            j *= s
    return r, j


def criar_folhanet(n_classes=38, variante="base"):
    """FolhaNet na variante pedida (nome de VARIANTES)."""
    if variante not in VARIANTES:
        raise ValueError(f"variante desconhecida: {variante}. Opções: {list(VARIANTES)}")
    return FolhaNet(n_classes, **VARIANTES[variante])


def tabela_variantes(n_classes=38):
    """Tamanho de cada variante (parâmetros e campo receptivo): não executa a rede."""
    linhas = []
    for nome, cfg in VARIANTES.items():
        rede = FolhaNet(n_classes, **cfg)
        rf, _ = campo_receptivo(rede)
        linhas.append({"variante": nome,
                       "estagios (canais, blocos, kernel)": " | ".join(map(str, cfg["estagios"])),
                       "parametros": contar_parametros(rede), "campo_receptivo_px": rf})
    return pd.DataFrame(linhas)


if __name__ == "__main__":
    from . import config as C

    print("Variantes candidatas (enunciado 4.1, item 4):")
    tab_var = tabela_variantes(C.NUM_CLASSES)
    print(tab_var.to_string(index=False))
    assert tab_var.parametros.max() <= 5_000_000, "Alguma variante excede 5 M parâmetros!"

    print(f"\nVersão final (config.VARIANTE_FOLHANET = '{C.VARIANTE_FOLHANET}'):")
    rede = criar_folhanet(C.NUM_CLASSES, C.VARIANTE_FOLHANET)
    n = contar_parametros(rede)
    tab = tabela_camadas(rede)
    C.DIR_TABELAS.mkdir(parents=True, exist_ok=True)
    tab.to_csv(C.DIR_TABELAS / "folhanet_camada_a_camada.csv", index=False)
    print(tab.to_string(index=False))
    rf, salto = campo_receptivo(rede)
    print(f"\nFolhaNet ({C.VARIANTE_FOLHANET}): {n:,} parâmetros".replace(",", "."))
    print(f"Campo receptivo teórico final: {rf}×{rf} pixels (salto acumulado = {salto})")
    print("Tabela salva em", C.DIR_TABELAS / "folhanet_camada_a_camada.csv")
