'''Teste da máquina antes dos treinos oficiais: GPU, memória por rede e tempo por lote.
Não usa a base de dados (entradas aleatórias) nem baixa pesos.'''
import time

import torch
import torch.nn as nn

from .config import *
from .modelos import criar_modelo
from .treino import calcular_perda

N_CLASSES = 38


def rodar():
    if DEVICE.type != 'cuda':
        print('NENHUMA GPU CUDA encontrada pelo PyTorch. Não inicie os treinos oficiais.')
        return False
    total = torch.cuda.get_device_properties(0).total_memory / 2**30
    print(f'GPU: {torch.cuda.get_device_name(0)} | memória: {total:.1f} GB | lote testado: {TAM_LOTE}')
    tudo_ok = True
    for rede in ['resnet18', 'folhanet', 'inception_v3', 'vgg16_bn']:
        try:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            modelo = criar_modelo(rede, N_CLASSES).to(DEVICE, memory_format=torch.channels_last).train()
            otimizador = torch.optim.SGD(modelo.parameters(), lr=0.001, momentum=MOMENTO, nesterov=True)
            scaler = torch.amp.GradScaler('cuda')
            tam = TAMANHO_ENTRADA[rede]
            x = torch.randn(TAM_LOTE, 3, tam, tam, device=DEVICE).contiguous(memory_format=torch.channels_last)
            y = torch.randint(0, N_CLASSES, (TAM_LOTE,), device=DEVICE)
            for passo in range(8):
                if passo == 3:                      # os 3 primeiros passos são aquecimento
                    torch.cuda.synchronize(); t0 = time.perf_counter()
                otimizador.zero_grad(set_to_none=True)
                with torch.autocast('cuda', dtype=torch.float16):
                    perda, _ = calcular_perda(modelo(x), y, nn.CrossEntropyLoss())
                scaler.scale(perda).backward()
                scaler.step(otimizador)
                scaler.update()
            torch.cuda.synchronize()
            por_lote = (time.perf_counter() - t0) / 5
            pico = torch.cuda.max_memory_reserved() / 2**30
            aviso = '  <- no limite: risco de falta de memória ou lentidão' if pico > 0.9 * total else ''
            tudo_ok &= not aviso
            print(f'  {rede:13s} OK | pico {pico:5.2f} GB | {por_lote:.3f} s por lote{aviso}')
        except torch.cuda.OutOfMemoryError:
            tudo_ok = False
            print(f'  {rede:13s} FALTOU MEMÓRIA com lote {TAM_LOTE}')
        modelo = otimizador = x = y = perda = None
    print('Resultado:', 'todas as redes couberam com folga.' if tudo_ok else
          'há problema de memória; envie esta saída antes de treinar.')
    return tudo_ok