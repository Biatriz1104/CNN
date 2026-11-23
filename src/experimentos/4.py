"""EXPERIMENTO 4: topologia própria (FolhaNet) com PRÉ-TREINO DA EQUIPE.

    Etapa 1, pré-treino: FolhaNet (mesma variante do Exp. 3) na Tiny ImageNet
                         (200 classes de objetos gerais, 64×64). Feito uma vez só;
                         se os pesos já existem, é pulado.
    Etapa 2, ajuste fino: troca SÓ a camada de saída (200 -> 38) e treina a rede inteira
                          na PlantVillage, sementes 42, 43, 44, com config.LR_AJUSTE_FINO
    Compara com:    Exp. 3 (quanto vale o pré-treino na FolhaNet) e
                    Exp. 2 (muda DOIS fatores: arquitetura e base de origem)

Como rodar (da raiz do projeto, ou pelo "Run Python File" do VS Code):
    python src/experimentos/4.py                  # pré-treino (se faltar) + ajuste fino
    python src/experimentos/4.py --semente 42
    python src/experimentos/4.py --teste-rapido   # sem pré-treino: só para ver se roda
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))     # raiz do projeto

from src.execucao import criar_parser, rodar_experimento

if __name__ == "__main__":
    args = criar_parser(__doc__.splitlines()[0]).parse_args()

    # Etapa 1: pré-treino na Tiny ImageNet (retomável; pulado se já concluído)
    if not args.teste_rapido:
        from src.pretreino import pretreinar
        pretreinar(workers=args.workers)

    # Etapa 2: ajuste fino na PlantVillage
    rodar_experimento("exp4", args)
