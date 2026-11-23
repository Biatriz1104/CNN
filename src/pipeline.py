"""Pipeline completo com um único comando (exigência do enunciado):

    python -m src.pipeline            # tudo, avaliando só na validação
    python -m src.pipeline --teste    # idem, liberando o TESTE na avaliação final

Ordem (cada etapa depende das decisões da anterior):
    1. base e partição               src.tratamento_base
    2. documentação da FolhaNet      src.topologia_propria
    3. busca de LR (ResNet-18)       src.busca --lr          -> decide LR e LR_AJUSTE_FINO
    4. busca de variantes            src.busca --variantes   -> decide VARIANTE_FOLHANET
    5. os 4 experimentos             src/experimentos/todos.py (o 4 inclui o pré-treino)
    6. análises A1..A6               src.avaliacao [--teste]

Tudo é retomável e pula o que já terminou. As decisões das etapas 3 e 4 ficam no
config.py (editado pela equipe); rodar de novo depois de editar só refaz o que falta.
"""
import subprocess
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]


def rodar(*comando):
    print(f"\n>>> python {' '.join(comando)}")
    subprocess.run([sys.executable, *comando], check=True, cwd=RAIZ)


if __name__ == "__main__":
    teste = ["--teste"] if "--teste" in sys.argv else []
    rodar("-m", "src.tratamento_base")
    rodar("-m", "src.topologia_propria")
    rodar("-m", "src.busca", "--lr")
    rodar("-m", "src.busca", "--variantes")
    rodar(str(Path("src") / "experimentos" / "todos.py"))
    rodar("-m", "src.avaliacao", *teste)
