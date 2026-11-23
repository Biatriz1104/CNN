"""EXPERIMENTO 3: topologia própria (FolhaNet) treinada DO ZERO.

    Rede:           FolhaNet na variante final (config.VARIANTE_FOLHANET), sementes 42, 43, 44
    Pesos iniciais: aleatórios
    LR:             config.LR (a mesma do Exp. 1)
    Compara com:    Exp. 1 (arquiteturas sem pré-treino) e Exp. 4 (valor do pré-treino)

Antes: escolha a variante com `python -m src.busca --variantes` e edite
config.VARIANTE_FOLHANET. Depois disso a FolhaNet NÃO muda mais (Exp. 3 = Exp. 4).

Como rodar (da raiz do projeto, ou pelo "Run Python File" do VS Code):
    python src/experimentos/3.py
    python src/experimentos/3.py --semente 42
    python src/experimentos/3.py --teste-rapido
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))     # raiz do projeto

from src import config as C
from src.execucao import criar_parser, rodar_experimento

if __name__ == "__main__":
    args = criar_parser(__doc__.splitlines()[0]).parse_args()
    print(f"FolhaNet, variante '{C.VARIANTE_FOLHANET}' (definida em config.py)")
    rodar_experimento("exp3", args)
