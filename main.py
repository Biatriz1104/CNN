'''Pipeline completo do PP02 num único comando.

Uso (a partir da raiz do projeto):
    python main.py dados      # baixa/limpa a base, partição, análise exploratória e documentação da FolhaNet
    python main.py treino     # busca da LR (opcional) + Experimentos 1 e 3 (retoma do último checkpoint)
    python main.py analise    # tabelas e figuras A1 a A6, McNemar e modelo final
    python main.py tudo       # as três etapas em sequência
'''
import argparse
import sys

import matplotlib
matplotlib.use('Agg')                      # no terminal não há janela: as figuras só são salvas
import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser(description='PP02: doenças foliares com CNNs')
    parser.add_argument('etapa', choices=['dados', 'treino', 'analise', 'tudo'])
    etapa = parser.parse_args().etapa

    # Imports aqui dentro: no Windows, os processos do DataLoader reimportam este arquivo
    import torch
    import torchvision
    from src import analise, dados, graficos, modelos, treino
    from src.config import DEVICE, USAR_AMP, N_WORKERS, MODO_RAPIDO, DIR_SAIDA
    from src.experimentos import TODOS as EXPERIMENTOS

    # No notebook, plt.show() exibe a figura; aqui ela já foi salva, então só liberamos a memória
    plt.show = lambda *a, **k: plt.close('all')

    print(f'PyTorch {torch.__version__} | torchvision {torchvision.__version__}')
    print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NENHUMA (o treino será lentíssimo)')
    print(f'Dispositivo: {DEVICE} | AMP: {USAR_AMP} | workers: {N_WORKERS} | modo rápido: {MODO_RAPIDO}')
    print('Resultados serão salvos em:', DIR_SAIDA)

    # Seções 1 e 2: sempre necessárias (definem as classes e a partição)
    df = dados.carregar_base()
    df_treino, df_val, df_teste = dados.carregar_particao(df)

    if etapa in ('dados', 'tudo'):
        graficos.contagem_por_classe(df)        # 1.4.1
        graficos.mosaico_classes(df)            # 1.4.2
        dados.conferir_dimensoes(df)            # 1.4.3
        graficos.aumento_de_dados(df_treino)    # 3.3
        modelos.documentar_folhanet()           # 4.3
        modelos.tabela_parametros()             # 4.4

    if etapa in ('treino', 'tudo'):
        treino.buscar_lr()                      # 6.1
        for exp in EXPERIMENTOS:                # 7.1 e 8.1
            print(f'\n### {exp.NOME.upper()}: {exp.DESCRICAO}')
            exp.rodar()

    if etapa in ('analise', 'tudo'):
        analise.rodar_analise()                 # 9 a 17


if __name__ == '__main__':
    # Os prints usam acentos e símbolos (✔ ★ 🏆); garante UTF-8 também no terminal do Windows
    sys.stdout.reconfigure(encoding='utf-8')
    main()
