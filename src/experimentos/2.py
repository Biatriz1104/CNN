"""EXPERIMENTO 2: arquiteturas consagradas com TRANSFERÊNCIA (pesos oficiais da ImageNet-1k).

    Redes:          ResNet-18 (sementes 42, 43, 44), InceptionV3 (42), VGG-16 BN (42)
    Pesos iniciais: ImageNet-1k; só a camada de saída é trocada (1000 -> 38),
                    na InceptionV3 também a do classificador auxiliar
    Treino:         rede inteira, ajuste fino
    LR:             config.LR_AJUSTE_FINO (única diferença admitida em relação ao Exp. 1)
    Compara com:    Exp. 1 (quanto vale a transferência em cada arquitetura)

Como rodar (da raiz do projeto, ou pelo "Run Python File" do VS Code):
    python src/experimentos/2.py
    python src/experimentos/2.py --modelo resnet18 --semente 42
    python src/experimentos/2.py --teste-rapido
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))   

from src.execucao import criar_parser, rodar_experimento

if __name__ == "__main__":
    args = criar_parser(__doc__.splitlines()[0]).parse_args()
    rodar_experimento("exp2", args)
