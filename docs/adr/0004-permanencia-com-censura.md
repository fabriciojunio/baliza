# 4. Mediana da permanência pelo estimador de Kaplan e Meier

Situação: aceita.

## Contexto

Quando a gravação acaba, parte dos carros ainda está na vaga. Na PUCPR são 100 de 206. Contar
só quem saiu encurta a permanência, porque os que sobram são os que ficam mais. Contar até o
fim da gravação, como se tivessem saído, também encurta.

## Decisão

Quem ainda está entra como "ficou pelo menos isto". Quem já estava no começo fica fora, e a
quantidade é informada. Se menos da metade saiu, a mediana não existe e o programa diz isso.

## Consequências

- O número pode faltar, como na UFPR05.
- A média não é publicada: com carros que ainda não saíram, ela não tem valor conhecido.
