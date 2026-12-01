
## 🏆 Modelo final: FolhaNet (própria) (EXP3, semente 42)

| | Validação | Val |
|---|---|---|
| Acurácia | 0.9990 | 0.9990 |
| Precisão macro | 0.9978 | 0.9978 |
| **Sensibilidade macro** | 0.9985 | 0.9985 |
| **F1 macro** | **0.9982** | **0.9982** |
| AUC macro | 0.99999 | 0.99999 |

* Escolhido pela **F1 macro de validação** entre 7 execuções; melhor época = 28 de 30 treinadas.
* Tamanho: 1.51 M parâmetros; entrada 224×224.
* Classe mais difícil: **Batata: sadia** (F1 = 0.9787).
* Erros: 8 no total, sendo 3 entre culturas e 0 de doença classificada como sadia na mesma cultura.
