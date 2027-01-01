# Do "ocupada agora" ao uso do pátio

O detector responde se a vaga está ocupada neste instante. Quem cuida do estacionamento
pergunta outra coisa: a que horas enche, quanto tempo o carro fica, quantos carros passam
por vaga, que vaga ninguém usa. O comando `indicadores` faz essa passagem a partir do
histórico gravado:

```
baliza indicadores demo/historico/ufpr04.db
```

## O que saiu nos três pátios

| | UFPR04 | UFPR05 | PUCPR |
|---|---|---|---|
| Período | 10:40 às 20:50 | 06:25 às 14:45 | 06:17 às 19:38 |
| Ocupação média | 35,8% | 83,9% | 67,8% |
| Pico | 17 de 28, às 11:45 | 40 de 40, às 07:45 | 100 de 100, às 18:53 |
| Veículos por vaga | 1,21 | 1,05 | 2,06 |
| Permanência mediana | 2 h 05 min | não dá para saber | 4 h 35 min |
| Vagas que ninguém usou | 6 | 0 | 0 |

Cada pátio tem um dia só, então a tabela descreve aquele dia, e não o costume do lugar.

Na UFPR05 o pátio lotou às 7h45 e quase ninguém saiu até o fim da gravação. A mediana da
permanência não existe nesse caso, e o programa diz isso em vez de dar um número.

## Detector errado, decisão errada

A PUCPR foi gravada com os dois detectores. Um acerta 98,0% das vagas daquela câmera; o
outro, que nunca viu o pátio, acerta 43,5%.

![Ocupação por hora na PUCPR segundo cada detector](figuras/indicadores-pucpr.svg)

| PUCPR, 29/10/2012 | Treinado | Geral |
|---|---|---|
| Ocupação média | 67,8% | 12,5% |
| Pico | 18:53 | 13:28 |
| Veículos por vaga | 2,06 | 1,53 |
| Permanência mediana | 4 h 35 min | 40 min |
| Vagas que ninguém usou | 0 | 30 |

O erro não aparece só como um número um pouco menor. A curva sai de cabeça para baixo: o
detector geral vê o maior movimento na hora do almoço, que é quando o pátio esvazia. Quem
decidisse por ela fecharia trinta vagas que estavam em uso. É por isso que cada mapa guarda
qual detector foi medido naquela câmera.

## Como cada número é calculado

**Leitura piscando.** Um quadro errado no meio de uma permanência criaria dois carros onde
havia um. Trecho de uma leitura só, entre dois trechos iguais, é absorvido. Com o detector
treinado isso quase não muda nada (2,07 veículos por vaga sem o filtro, 2,06 com ele). Com o
geral, muda (1,64 para 1,53), porque ele pisca mais.

**Quem já estava e quem ainda está.** O carro parado quando a gravação começa tem chegada
desconhecida, e fica fora da mediana. O que continua lá quando ela termina entra como "ficou
pelo menos isto", pelo estimador de Kaplan e Meier. Ignorar esse segundo grupo encurtaria a
mediana, porque nele estão justamente os que ficam muito. Na PUCPR são 100 carros.

**Hora da foto.** O histórico guardava a hora em que o programa rodou. O horário de verdade
está escrito no canto de cada quadro, e `treino/ler_horarios.py` o recupera comparando cada
dígito com a fonte que o desenhou. As 367 fotos foram aceitas porque a primeira e a última
batem com o relatório e todos os intervalos são múltiplos de cinco minutos, que é o ritmo da
câmera. Na UFPR05 faltam algumas fotos, e o tempo dessas falhas entra na conta.

## Limites

- Entre uma foto e a seguinte passam cinco minutos. Carro que chega e sai nesse meio não
  existe para o sistema, e cada permanência tem até cinco minutos de erro em cada ponta.
- Troca de carro entre duas fotos, na mesma vaga, conta como um carro só. O sistema não guarda
  imagem nem placa, e por isso não teria como saber. A rotatividade é um piso.

Os números deste documento saem de `python treino/indicadores_da_demo.py`, e um teste confere
se eles continuam iguais aos do histórico publicado.
