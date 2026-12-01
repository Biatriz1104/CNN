import random

import numpy as np
import pandas as pd
import torch

def definir_sementes(semente):
    random.seed(semente)
    np.random.seed(semente)
    torch.manual_seed(semente)
    torch.cuda.manual_seed_all(semente)


def semear_worker(worker_id):
    semente = torch.initial_seed() % 2**32
    np.random.seed(semente)
    random.seed(semente)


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
        if type(obj).__name__ == 'Styler':
            obj = obj.to_string()
        with pd.option_context('display.max_columns', None, 'display.width', 250):
            print(obj)
