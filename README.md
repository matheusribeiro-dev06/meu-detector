# Detector de Spam com Machine Learning

Projeto em Python que usa aprendizado de máquina para classificar mensagens como **spam** ou **normal**. O modelo transforma os textos em números com TF-IDF e usa o algoritmo Multinomial Naive Bayes para fazer as classificações.

## Tecnologias

- Python
- scikit-learn
- TF-IDF (´vetorização de texto`)
- Multinomial Naive Bayes (`MultinomialNB`)

## Como funciona

O programa:

1. Usa exemplos de mensagens rotuladas como spam ou normal.
2. Divide os exemplos em conjuntos de treino e teste.
3. Treina o modelo com os exemplos de treino.
4. Mostra métricas de avaliação, incluindo acurácia, relatório de classificação e matriz de confusão.
5. Testa algumas mensagens novas e permite classificar outras pelo modo interativo.

## Requisitos

- Python 3
- scikit-learn

Instale a dependência com:

```bash
pip install scikit-learn
