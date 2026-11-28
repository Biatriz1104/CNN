'''Um módulo por experimento. Cada um tem NOME, DESCRICAO e rodar().
As redes e sementes de cada experimento ficam em config.EXPERIMENTOS.'''
from . import exp1, exp2, exp3, exp4

# Ordem de execução: experimentos que o main.py treina e que a análise compara
TODOS = [exp1, exp2, exp3, exp4]
