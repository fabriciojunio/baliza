# 1. Separar treino e teste por câmera e por dia

Situação: aceita.

## Contexto

O PKLot fotografa o mesmo pátio de cinco em cinco minutos. Numa divisão aleatória a foto das
10h05 treina e a das 10h10 testa, com os mesmos carros parados no mesmo lugar.

## Decisão

Nenhum dia aparece nos dois lados. O teste principal é uma câmera inteira que o modelo nunca
viu, a UFPR05.

## Consequências

- O número publicado é menor do que o de uma divisão aleatória, e quer dizer alguma coisa: o
  modelo treinado cai de 100,0% para 25,6% na câmera nova.
- Essa queda é que levou o detector geral a ser o padrão.
