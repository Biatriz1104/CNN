
## 🏆 Modelo final: FolhaNet (própria) (EXP3, semente 42)

| | Validação | Teste |
|---|---|---|
| Acurácia | 0.9990 | 0.9977 |
| Precisão macro | 0.9978 | 0.9972 |
| **Sensibilidade macro** | 0.9985 | 0.9953 |
| **F1 macro** | **0.9982** | **0.9962** |
| AUC macro | 0.99999 | 0.99999 |

* Escolhido pela **F1 macro de validação** entre 16 execuções; melhor época = 28 de 30 treinadas.
* Tamanho: 1.51 M parâmetros; entrada 224×224.
* Classe mais difícil: **Milho: Cercospora leaf spot Gray ** (F1 = 0.9536).
* Erros: 19 no total, sendo 5 entre culturas e 0 de doença classificada como sadia na mesma cultura.
