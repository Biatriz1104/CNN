"""Roda os 4 experimentos em sequência (1 -> 2 -> 3 -> 4), as 16 execuções do plano.

    python src/experimentos/todos.py                 # tudo (retomável: pula o que já terminou)
    python src/experimentos/todos.py --teste-rapido  # testa os 4 rapidinho, sem salvar nada
    python src/experimentos/todos.py --so 1 3        # só alguns experimentos

As opções (--epocas, --sub50, --workers...) valem para todos.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))     # raiz do projeto

from src.execucao import criar_parser, rodar_experimento

if __name__ == "__main__":
    ap = criar_parser(__doc__.splitlines()[0], com_filtros=False)
    ap.add_argument("--so", type=int, nargs="+", choices=[1, 2, 3, 4], default=[1, 2, 3, 4],
                    help="quais experimentos rodar")
    args = ap.parse_args()

    for n in args.so:
        if n == 4 and not args.teste_rapido:
            from src.pretreino import pretreinar
            pretreinar(workers=args.workers)        # pulado se já concluído
        rodar_experimento(f"exp{n}", args)

    print("\n✔ Experimentos concluídos. Próximo passo: python -m src.avaliacao")
