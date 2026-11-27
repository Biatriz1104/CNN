'''Funções auxiliares usadas por vários módulos: sementes e exibição de tabelas.'''
import random

import numpy as np
import pandas as pd
import torch


# ------------------------------------------------------------------
# Sementes (reprodutibilidade)
# ATENÇÃO: estas duas funções não estavam nos arquivos copiados do notebook.
# Foram reescritas no formato padrão; confira com o notebook do professor.
# ------------------------------------------------------------------
def definir_sementes(semente):
    '''Fixa as sementes do Python, do NumPy e do PyTorch (CPU e GPU).'''
    random.seed(semente)
    np.random.seed(semente)
    torch.manual_seed(semente)
    torch.cuda.manual_seed_all(semente)


def semear_worker(worker_id):
    '''Cada processo do DataLoader recebe uma semente derivada da semente do PyTorch,
    para que o aumento de dados feito com random/NumPy também seja reprodutível.'''
    semente = torch.initial_seed() % 2**32
    np.random.seed(semente)
    random.seed(semente)


# ------------------------------------------------------------------
# display / Markdown: no notebook usa o do IPython; no terminal, imprime texto
# ------------------------------------------------------------------
def _em_notebook():
    try:
        from IPython import get_ipython
        return get_ipython() is not None
    except ImportError:
        return False


if _em_notebook():
    from IPython.display import display, Markdown
else:
    class Markdown(str):
        '''No terminal, o Markdown é mostrado como texto simples.'''

    def display(obj):
        '''Imprime DataFrames, tabelas estilizadas (Styler) e textos no terminal.'''
        if type(obj).__name__ == 'Styler':
            obj = obj.to_string()
        with pd.option_context('display.max_columns', None, 'display.width', 250):
            print(obj)
