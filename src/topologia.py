
import torch.nn as nn


class ConvBNReLU(nn.Sequential):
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


# 
class BlocoResidualSeparavel(nn.Module):
    
    def __init__(self, c_in, c_out, k=3, passo=1):
        super().__init__()
        self.ramo = nn.Sequential(
            ConvBNReLU(c_in, c_in, k, passo, grupos=c_in),     
            ConvBNReLU(c_in, c_out, 1),                        
            ConvBNReLU(c_out, c_out, k, 1, grupos=c_out),      
            ConvBNReLU(c_out, c_out, 1, ativacao=False),     
        )
        if passo != 1 or c_in != c_out:
            self.atalho = nn.Sequential(
               
                nn.AvgPool2d(passo, ceil_mode=True) if passo > 1 else nn.Identity(),
                nn.Conv2d(c_in, c_out, 1, bias=False),                 
                nn.BatchNorm2d(c_out),
            )
        else:
            self.atalho = nn.Identity()                               
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.relu(self.ramo(x) + self.atalho(x))


class FolhaNet(nn.Module):
    ESTAGIOS = [(64, 2, 3), (128, 2, 3), (256, 2, 3), (512, 2, 3)]

    def __init__(self, n_classes=38, estagios=None, canais_tronco=32, p_dropout=0.2):
        super().__init__()
        self.config_estagios = estagios or self.ESTAGIOS

        self.tronco = nn.Sequential(
            ConvBNReLU(3, canais_tronco, 3, passo=2),
            ConvBNReLU(canais_tronco, canais_tronco, 3, grupos=canais_tronco),   
            ConvBNReLU(canais_tronco, canais_tronco, 1),                        
        )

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
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(p_dropout)
        self.classificador = nn.Linear(c_in, n_classes)

        self._inicializar_pesos()

    def _inicializar_pesos(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)    
                nn.init.zeros_(m.bias)      
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.zeros_(m.bias)
        for m in self.modules():
            if isinstance(m, BlocoResidualSeparavel):
                ultima_bn = m.ramo[-1][1]           
                nn.init.zeros_(ultima_bn.weight)

    def forward(self, x):
        x = self.tronco(x)                 
        x = self.estagios(x)                
        x = self.pool(x).flatten(1)        
        x = self.dropout(x)
        return self.classificador(x)        


def campo_receptivo(modelo):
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
