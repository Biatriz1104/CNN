'''Pipeline do PP02.

Uso (a partir da raiz do projeto):
    python main.py verificar             # testa a GPU e a memória (não precisa da base)
    python main.py dados                 # baixa/limpa a base, partição, análise exploratória e FolhaNet
    python main.py treino                # buscas de LR + experimentos (retoma do último checkpoint)
    python main.py treino --exp exp1 exp2   # só os experimentos escolhidos
    python main.py analise               # tabelas e figuras A1 a A6, McNemar e modelo final
    python main.py tudo                  # dados, treino e análise em sequência
    python main.py prever foto.jpg       # demo: o modelo final classifica uma imagem nova
    python main.py prever foto.jpg --modelo exp3_folhanet_s42 --mostrar
Acrescente --rapido para um teste com ~10% dos dados e 2 épocas (resultados em pasta separada).
'''
import argparse
import os
import sys

import matplotlib
matplotlib.use('Agg')                      # no terminal não há janela: as figuras só são salvas
import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser(description='PP02: doenças foliares com CNNs')
    parser.add_argument('etapa', choices=['verificar', 'dados', 'treino', 'analise', 'tudo', 'prever'])
    parser.add_argument('imagens', nargs='*', help='(prever) imagens ou pastas a classificar')
    parser.add_argument('--exp', nargs='+', help='experimentos a treinar, ex.: --exp exp1 exp2')
    parser.add_argument('--rapido', action='store_true', help='teste curto, não vale como resultado')
    parser.add_argument('--modelo', help='(prever) execução a usar, ex.: exp3_folhanet_s42; padrão: modelo final')
    parser.add_argument('--top', type=int, default=5, help='(prever) quantas classes mostrar (padrão: 5)')
    parser.add_argument('--mostrar', action='store_true', help='(prever) abre a figura numa janela')
    args = parser.parse_args()
    if args.imagens and args.etapa != 'prever':
        parser.error('imagens só são aceitas na etapa "prever"')
    etapa = args.etapa
    # Precisa vir antes de importar o config. Os processos do DataLoader herdam a variável.
    if args.rapido:
        os.environ['PP02_RAPIDO'] = '1'

    # Imports aqui dentro: no Windows, os processos do DataLoader reimportam este arquivo
    import torch
    import torchvision
    print(f'PyTorch {torch.__version__} | torchvision {torchvision.__version__}')

    if etapa == 'verificar':
        from src import verificar
        verificar.rodar()
        return

    if etapa == 'prever':                   # não precisa da base: só do particao.csv e do melhor.pt
        from src import prever
        prever.rodar(args.imagens, run_id=args.modelo, top_k=args.top, mostrar=args.mostrar)
        return

    from src import analise, dados, graficos, modelos, treino
    from src.config import DEVICE, USAR_AMP, N_WORKERS, MODO_RAPIDO, DIR_SAIDA
    from src.experimentos import TODOS as EXPERIMENTOS

    nomes = [e.NOME for e in EXPERIMENTOS]
    escolhidos = args.exp or nomes
    if set(escolhidos) - set(nomes):
        parser.error(f'experimento desconhecido; opções: {nomes}')
    selecionados = [e for e in EXPERIMENTOS if e.NOME in escolhidos]

    # No notebook, plt.show() exibe a figura; aqui ela já foi salva, então só liberamos a memória
    plt.show = lambda *a, **k: plt.close('all')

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
        # O Exp. 4 também precisa da LR do zero: ela é usada na busca da topologia
        if {'exp1', 'exp3', 'exp4'} & set(escolhidos):
            treino.buscar_lr()                  # 6.1: treino do zero
        if {'exp2', 'exp4'} & set(escolhidos):
            treino.buscar_lr(pretreinado=True)  # 6.1: ajuste fino (a mesma LR vale para o Exp. 4)
        if {'exp3', 'exp4'} & set(escolhidos):
            treino.buscar_topologia()           # 6.2: variações da FolhaNet (item 4.1.4)
            modelos.documentar_folhanet()       # 4.3: tabela camada a camada da versão escolhida
        for exp in selecionados:
            print(f'\n### {exp.NOME.upper()}: {exp.DESCRICAO}')
            exp.rodar()

    if etapa in ('analise', 'tudo'):
        analise.rodar_analise()                 # 9 a 17


if __name__ == '__main__':
    # Os prints usam acentos e símbolos (✔ ★ 🏆); garante UTF-8 também no terminal do Windows
    sys.stdout.reconfigure(encoding='utf-8')
    main()