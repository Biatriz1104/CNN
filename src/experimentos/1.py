"""EXPERIMENTO 1: arquiteturas consagradas treinadas DO ZERO.

    Redes:          ResNet-18 (sementes 42, 43, 44), InceptionV3 (42), VGG-16 BN (42)
    Pesos iniciais: aleatórios
    LR:             config.LR (do zero)
    Compara com:    Exp. 2 (valor da transferência) e Exp. 3 (consagradas × FolhaNet)

Como rodar (da raiz do projeto, ou pelo "Run Python File" do VS Code):
    python src/experimentos/1.py                               # o experimento inteiro
    python src/experimentos/1.py --modelo resnet18 --semente 42
    python src/experimentos/1.py --teste-rapido                # só para ver se roda
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))     # raiz do projeto

from src.execucao import criar_parser, rodar_experimento

if __name__ == "__main__":
    args = criar_parser(__doc__.splitlines()[0]).parse_args()
    rodar_experimento("exp1", args)
