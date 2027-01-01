# 3. O histórico guarda o estado da vaga, e nunca a imagem

Situação: aceita.

## Contexto

Foto de pátio pode mostrar placa, e placa leva a uma pessoa. O sistema não precisa dela para
dizer quantas vagas estão livres.

## Decisão

O banco guarda câmera, vaga, estado, confiança e instante. O vídeo anotado só existe quando
alguém pede. O arquivo enviado ao painel é apagado assim que a leitura termina, com erro ou
sem erro.

## Consequências

- Não dá para saber se dois carros seguidos na mesma vaga, entre duas leituras, são o mesmo. A
  rotatividade medida é um piso.
- Conferir uma decisão antiga exige o vídeo original, que fica com quem opera a câmera.
